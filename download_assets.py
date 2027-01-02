#!/usr/bin/env python3
"""Restore the large files for A Systematic Study into Weight-Space Programming.

Requires Python 3.10+ and its standard library. Run --list to see the archives.
Local archives take priority. A sibling Releases directory enables offline use.
"""

import argparse
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parent
MIB = 1 << 20
DATA = "CIFAR10_Data.zip"
SANDBOXES = "CIFAR10_Sandboxes.zip"
WIKI_DATA = "WikiText_Data.zip"
WIKI_SELECTED = "WikiText_Selected_Weights.zip"
WIKI_HISTORY = "WikiText_Weight_History_and_BP.zip"
FW_WEIGHTS = "FineWeb_Sandbox_and_Weights.zip"
FW_VALIDATION = "FineWeb_Validation_Data.zip"
FW_BP = "FineWeb_BP_Checkpoints.zip"
GROUPS = {
    "label-recovery": [DATA],
    "cnn": [DATA, SANDBOXES],
    "vit": [DATA, SANDBOXES],
    "wikitext": [WIKI_DATA, WIKI_SELECTED, WIKI_HISTORY],
    "fineweb": [FW_WEIGHTS, FW_VALIDATION, FW_BP],
    "fineweb-transfer": [FW_WEIGHTS, FW_VALIDATION],
    "pca": [WIKI_SELECTED],
}


def manifest():
    raw = json.loads((ROOT / "release_assets.json").read_text(encoding="utf-8"))
    archives = raw["archives"]
    if raw["format"] != 1 or set(archives) != {a for group in GROUPS.values() for a in group}:
        raise ValueError(
            "Unexpected release manifest. Use the script and manifest from the same commit."
        )
    seen = set()
    for pack in archives.values():
        for key in pack["files"]:
            path = PurePosixPath(key)
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in key
                or ":" in key
                or path.as_posix() != key
                or len(path.parts) < 2
                or any(s.startswith(".") for s in path.parts)
                or key.casefold() in seen
            ):
                raise ValueError(f"Invalid or repeated release path {key!r}")
            seen.add(key.casefold())
    return archives


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(MIB), b""):
            h.update(block)
    return h.hexdigest()


def verified(path, entry):
    return (
        path.is_file()
        and path.stat().st_size == entry["size"]
        and file_hash(path) == entry["sha256"]
    )


def destination(key):
    path = ROOT
    for part in PurePosixPath(key).parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f"Refusing to follow a symbolic link at {key}")
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError(f"Invalid destination {key}")
    return path


def github_repo(explicit):
    name = explicit or os.getenv("WSP_REPOSITORY")
    if not name:
        try:
            url = (
                subprocess.check_output(
                    ["git", "-C", str(ROOT), "remote", "get-url", "origin"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                )
                .strip()
                .rstrip("/")
            )
        except (OSError, subprocess.CalledProcessError):
            url = ""
        match = re.fullmatch(
            r"(?:https?://github\.com/|git@github\.com:|ssh://git@github\.com/)([^/]+/[^/]+)", url
        )
        if match:
            name = match.group(1).removesuffix(".git")
    if (
        not name
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+", name)
        or name.split("/")[1] in (".", "..")
    ):
        raise ValueError("Specify --repo OWNER/REPO or use --from-dir PATH for local ZIPs.")
    return name


def release_url(repo, tag, name):
    if tag and any(x in ("", ".", "..") for x in tag.split("/")):
        raise ValueError("Invalid release tag")
    part = "download/" + quote(tag, safe="") if tag else "latest/download"
    return f"https://github.com/{repo}/releases/{part}/{quote(name)}"


def download(url, path, entry):
    for attempt in range(3):
        try:
            h = hashlib.sha256()
            total = 0
            request = Request(url, headers={"User-Agent": "WSP-release-download"})
            with urlopen(request, timeout=90) as response, path.open("wb") as target:
                if not response.geturl().startswith("https://"):
                    raise ValueError("Expected an HTTPS download")
                for block in iter(lambda: response.read(MIB), b""):
                    total += len(block)
                    if total > entry["size"]:
                        raise ValueError(
                            f"Unexpected size for {path.name}. Check the release tag."
                        )
                    h.update(block)
                    target.write(block)
                    if total % (64 * MIB) == 0:
                        print(f"  {total / MIB:.0f} / {entry['size'] / MIB:.1f} MiB", flush=True)
            if total == entry["size"] and h.hexdigest() == entry["sha256"]:
                return
            if total == entry["size"]:
                raise ValueError(f"SHA-256 mismatch for {path.name}. Check the release tag.")
        except HTTPError as exc:
            if exc.code < 500 or attempt == 2:
                raise ValueError(
                    f"GitHub returned HTTP {exc.code} for {path.name}. Check --repo and --tag."
                ) from exc
        except (URLError, TimeoutError, ConnectionError, IncompleteRead):
            if attempt == 2:
                raise
        if attempt < 2:
            print(f"Retrying {path.name} ...", flush=True)
            time.sleep(2**attempt)
    raise ValueError(f"Incomplete download of {path.name}")


def restore(archive, pack, missing):
    """Only extract named, verified entries. Never overwrite a local file."""
    with ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(pack["files"]) or set(names) != set(pack["files"]):
            raise ValueError(f"Unexpected file list in {archive.name}")
        for key in missing:
            path = destination(key)
            meta = pack["files"][key]
            info = z.getinfo(key)
            if info.file_size != meta["size"]:
                raise ValueError(f"Unexpected size for {key}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent, prefix=".wsp-") as tmp:
                pending = Path(tmp) / "payload"
                with z.open(info) as src, pending.open("xb") as dst:
                    shutil.copyfileobj(src, dst, MIB)
                if not verified(pending, meta):
                    raise ValueError(f"SHA-256 mismatch for {key}")
                # Publish a complete file without replacing any existing path.
                try:
                    os.link(pending, path)
                except FileExistsError:
                    raise
                except OSError:
                    # Some removable drives do not support hard links.
                    with pending.open("rb") as src, path.open("xb") as dst:
                        try:
                            shutil.copyfileobj(src, dst, MIB)
                            dst.flush()
                        except BaseException:
                            path.unlink(missing_ok=True)
                            raise


def main():
    archives = manifest()
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--list", action="store_true", help="show names and compressed sizes")
    select.add_argument("--all", action="store_true", help="restore every release file")
    select.add_argument(
        "--experiment", choices=GROUPS, help="restore one experiment and its dependencies"
    )
    select.add_argument(
        "--asset", nargs="+", metavar="NAME.zip", help="restore specific archives from --list"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="verify extracted files without downloading or writing",
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="show missing files and archive sizes without writing",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--from-dir", type=Path, help="use ZIPs in this directory, never access the network"
    )
    source.add_argument("--repo", help="public GitHub OWNER/REPO, overrides local auto-detection")
    parser.add_argument(
        "--tag", help="GitHub release tag, defaults to the latest published release"
    )
    args = parser.parse_args()
    if args.tag and args.from_dir:
        parser.error("--tag requires GitHub access. Omit --from-dir to download online.")
    if args.list:
        for name, pack in archives.items():
            print(f"{name:40} {pack['size'] / MIB:8.1f} MiB   {len(pack['files']):2d} files")
        return 0

    requested = args.asset or GROUPS.get(args.experiment, list(archives))
    if not set(requested).issubset(archives):
        parser.error("Unknown archive. Run --list for the available ZIPs.")
    local = args.from_dir
    sibling = ROOT.parent / "Releases"
    if local is None and not args.repo and not args.tag and sibling.is_dir():
        local = sibling

    todo = {}
    conflicts = []
    good = 0
    for name in dict.fromkeys(requested):
        pack = archives[name]
        missing = []
        for key, meta in pack["files"].items():
            if name == SANDBOXES and args.experiment in ("cnn", "vit"):
                prefix = "02_" if args.experiment == "cnn" else "03_"
                if not key.startswith(prefix):
                    continue
            path = destination(key)
            if not path.exists():
                missing.append(key)
            elif verified(path, meta):
                good += 1
            else:
                conflicts.append(key)
        if missing:
            todo[name] = missing
            print(f"{name} ({pack['size'] / MIB:.1f} MiB) - {len(missing)} missing")
            if args.dry_run or args.check:
                for key in missing:
                    print(f"  {key}")

    for key in conflicts:
        print(f"Different local file, left untouched: {key}", file=sys.stderr)
    if conflicts:
        raise ValueError("Move conflicting files aside before restoring the originals.")
    count = sum(map(len, todo.values()))
    if not count or args.dry_run or args.check:
        print(f"Verified {good} files. Missing {count}.")
        return int(args.check and count > 0)

    if local is not None:
        for name in todo:
            if not (local / name).is_file():
                raise ValueError(
                    f"Local archive {name} is missing. Supply --from-dir PATH or --repo OWNER/REPO."
                )
    else:
        remote = github_repo(args.repo)
    for name, missing in todo.items():
        pack = archives[name]
        if local is not None:
            print(f"Checking local {name} ...", flush=True)
            path = local / name
            if not verified(path, pack):
                raise ValueError(f"Size or SHA-256 mismatch for {name}")
            restore(path, pack, missing)
        else:
            with tempfile.TemporaryDirectory(prefix="wsp-release-") as tmp:
                path = Path(tmp) / name
                print(f"Downloading {name} ...", flush=True)
                download(release_url(remote, args.tag, name), path, pack)
                restore(path, pack, missing)
    print(f"Restored and verified {count} files. Skipped {good} matching files.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        sys.exit(f"Asset restoration failed. {exc}")
