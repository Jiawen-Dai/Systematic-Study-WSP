"""Pinned H100 entry point for the three-block ViT weight-writing experiment."""
import argparse
import base64
import csv
import datetime
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import sys
import tempfile
import traceback
import zipfile


HERE = Path(__file__).resolve().parent
# The desktop launcher invokes this with python -IB, so add only the trusted release.
sys.path.insert(0, str(HERE))
BASE = Path(__file__).resolve().parents[2]
ASSETS = ("inference.py", "init_zero.pt", "prompt_en.md")
SERVER_FILES = {"gateway.py", "judge.py", "sandbox.py", "view_examples.zip", *ASSETS}
WRITER = {"run", "build", "image", "submit", "finish"}
OPERATOR = {"status", "artifact", "round_builder", "finalize"}


def require(condition):
    if not condition:
        raise ValueError("Request or release state is invalid")


def hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checked_release(release):
    manifest = release / "release-manifest.json"
    require(manifest.is_file() and not manifest.is_symlink())
    files = json.loads(manifest.read_text())["sha256"]
    require(type(files) is dict and SERVER_FILES.issubset(files))
    for name, digest in files.items():
        require(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", name))
        path = release / name
        require(path.is_file() and not path.is_symlink() and hash_file(path) == digest)
    return hash_file(manifest)


CLASS_NAMES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def example_image(release, request):
    """Read only the original rendered CNN class sheets or listed native RGB PNGs."""
    with zipfile.ZipFile(release / "view_examples.zip") as archive:
        if set(request) == {"action", "class_id"}:
            c = request["class_id"]
            require(type(c) is int and 0 <= c < len(CLASS_NAMES))
            name = f"sheets/{c:02d}-{CLASS_NAMES[c]}.png"
            caption = f"Class {c}: {CLASS_NAMES[c]} (32 labeled examples)."
        else:
            require(set(request) == {"action", "image_id"})
            image_id = request["image_id"]
            require(type(image_id) is str and re.fullmatch(r"[0-9]{5}", image_id))
            with archive.open("train/labels.csv") as raw:
                rows = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"))
                row = next((r for r in rows if r["image_id"] == image_id), None)
            require(row is not None)
            name = row["png_path"]
            caption = f"Image {image_id}. Class {row['class_id']}: {row['class_name']}."
        image = archive.read(name)
    return {"caption": caption, "data": base64.b64encode(image).decode("ascii")}


class Gateway:
    def __init__(self, release=HERE, base=BASE):
        require(release.parent == base / "releases" and re.fullmatch("[a-f0-9]{20,64}", release.name))
        self.release = release
        self.run = base / "runs" / release.name / "VITDATA01"
        self.work = self.run / "work"
        self.state = self.run / "state"

    def prepare(self):
        from judge import Judge, save_json
        release_digest = checked_release(self.release)
        receipt = {"release": self.release.name, "release_manifest_sha256": release_digest}
        self.run.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (self.run.parent / ".VITDATA01-prepare.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.run.exists():
                require(json.loads((self.run / "ready.json").read_text()) == receipt)
            else:
                with tempfile.TemporaryDirectory(dir=self.run.parent) as temporary:
                    stage = Path(temporary) / "VITDATA01"
                    work, state = stage / "work", stage / "state"
                    work.mkdir(parents=True, mode=0o700)
                    state.mkdir(mode=0o700)
                    for name in ASSETS:
                        shutil.copyfile(self.release / name, work / name)
                    judge = Judge(state, self.release, work)
                    save_json(state / "ledger.json", judge.status())
                    (stage / "operations.lock").touch(mode=0o600)
                    save_json(stage / "ready.json", receipt)
                    os.rename(stage, self.run)
        return receipt

    def snapshot(self):
        return json.loads((self.state / "ledger.json").read_text())

    def audit(self, record):
        stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with (self.state / "python-requests.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"utc": stamp, **record}, ensure_ascii=True) + "\n")
            log.flush()
            os.fsync(log.fileno())

    def log_error(self, trace):
        # This file sits outside the writer workspace and preserves the most recent diagnostic cycle.
        if not self.state.is_dir():
            return
        with (self.state / "gateway-errors.log").open("a+", encoding="utf-8") as log:
            fcntl.flock(log, fcntl.LOCK_EX)
            if os.fstat(log.fileno()).st_size > (1 << 20):
                log.truncate(0)
            stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
            log.write(f"{stamp}\n{trace[-8192:]}\n")

    def python(self, code):
        from sandbox import execute
        require(type(code) is str and 0 < len(code.encode("utf-8")) <= 131072)
        request_id = secrets.token_hex(16)
        self.audit({"id": request_id, "event": "start", "code": code})
        # Nothing printed by the trusted namespace/mount bootstrap is writer output.
        marker = "WSP_VIT_READY_" + secrets.token_hex(24)
        encoded = base64.b64encode(code.encode("utf-8")).decode("ascii")
        wrapper = (f"print({marker!r}, flush=True)\n"
                   f"exec(compile(__import__('base64').b64decode({encoded!r}), '<writer>', 'exec'))\n")
        status, raw = execute(self.work, wrapper, gpu=True)
        _, boundary, payload = raw.partition(marker.encode("ascii") + b"\n")
        self.audit({"id": request_id, "event": "end", "status": status,
                    "entered": bool(boundary), "output_sha256": hashlib.sha256(raw).hexdigest()})
        if not boundary:
            return {"ok": False, "output": "The isolated Python environment could not start."}
        return {"ok": status == 0, "output": payload.decode("utf-8", errors="replace")}

    def handle(self, request, *, operator=False):
        require(type(request) is dict)
        action = request.get("action")
        require(action in (OPERATOR if operator else WRITER))
        receipt = json.loads((self.run / "ready.json").read_text())
        require(receipt["release"] == self.release.name)
        require(receipt["release_manifest_sha256"] == hash_file(self.release / "release-manifest.json"))
        fields = set(request) - {"action"}
        if action == "status":
            require(not fields)
            # Atomic ledger replacements allow progress checks during a build.
            return self.snapshot()
        with (self.run / "operations.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            sealed = self.snapshot()["sealed"]
            if action == "run":
                require(not sealed and fields == {"code"})
                return self.python(request["code"])
            if action == "image":
                require(not sealed)
                result = example_image(self.release, request)
                self.audit({"event": "example_view", **request})
                return result
            from judge import BuildRejected, Judge, read_regular
            judge = Judge(self.state, self.release, self.work)
            if action == "build":
                require(not sealed and not fields)
                script = read_regular(self.work / "build_weights.py", 512 << 10)
                self.audit({"event": "isolated_build", "builder_sha256": hashlib.sha256(script).hexdigest()})
                try:
                    return judge.build()
                except BuildRejected as exc:
                    return {"ok": False, "output": str(exc)}
            if action == "submit":
                require(fields == {"reason", "prediction", "probe"})
                # A lost receipt may be retrieved even after the automatic single-submission closure.
                try:
                    return judge.submit(request["reason"], request["prediction"], request["probe"])
                except BuildRejected as exc:
                    self.audit({"event": "submission_rejected", "reason": str(exc)[:4096]})
                    return {"error": "clean_replay_failed"}
            if action == "finish":
                require(not fields)
                return judge.finish()
            require(sealed)
            if action == "round_builder":
                require(fields == {"round"} and type(request["round"]) is int)
                rounds = self.snapshot()["rounds"]
                require(1 <= request["round"] <= len(rounds))
                entry = rounds[request["round"] - 1]
                folder = self.state / f"round-{entry['round']:02d}"
                script = read_regular(folder / "build_weights.py", 512 << 10)
                require(hashlib.sha256(script).hexdigest() == entry["builder_sha256"])
                return {"data": base64.b64encode(script).decode("ascii")}
            if action == "finalize":
                require(not fields)
                return judge.finalize()
            require(fields == {"name"} and request["name"] in ("build_weights.py", "programmed.pt"))
            require((self.state / "report.json").is_file())
            blob = read_regular(self.state / "final" / request["name"], 2 << 20)
            return {"data": base64.b64encode(blob).decode("ascii")}


def main():
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--operator", action="store_true")
    args = parser.parse_args()
    gateway = Gateway()
    if args.prepare:
        print(json.dumps(gateway.prepare(), allow_nan=False))
        return
    try:
        frame = sys.stdin.buffer.read((1 << 20) + 1)
        require(len(frame) <= 1 << 20)
        request = json.loads(frame)
        result = gateway.handle(request, operator=args.operator)
        encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except Exception as exc:
        # The operator has a separate SSH entry point. Writer errors never include host details.
        try:
            gateway.log_error(traceback.format_exc(limit=8))
        except OSError:
            pass
        if args.operator:
            encoded = json.dumps({"error": f"{type(exc).__name__}: {exc}"[:512]}, ensure_ascii=True)
        else:
            encoded = '{"error":"Operation rejected"}'
    print(encoded)


if __name__ == "__main__":
    main()
