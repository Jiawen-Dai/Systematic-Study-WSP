"""Pinned H100 entry point for the direct weight-writing experiment."""
import argparse
import base64
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import struct
import sys
import tempfile
import traceback
import zlib


HERE = Path(__file__).resolve().parent
# The desktop launcher invokes this with python -IB, so add only the trusted release.
sys.path.insert(0, str(HERE))
BASE = Path(__file__).resolve().parents[2]
DATASETS = Path(os.environ.get("WSP_CIFAR_SPLIT", BASE.parent / "wsp-open-compute/datasets/cifar10-split-v1")).resolve()
DATA_MANIFEST_SHA256 = "4232830805c6b9a4618e485599061afb10f301697eaa22e72b3d832928d6a05e"
SOURCE = Path(os.environ.get("WSP_CIFAR_DATA", BASE.parent / "data/cifar-10-batches-py")).resolve()
ASSETS = ("inference.py", "init_zero.pt", "prompt_en.md")
SERVER_FILES = {"gateway.py", "prepare_data.py", "judge.py", "gpu_score.py", "sandbox.py", *ASSETS}
WRITER = {"run", "build", "image", "submit", "diagnose", "finish"}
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


def selected_image(folder, index, count):
    import numpy as np
    require(type(index) is int and 0 <= index < count)
    pixels = np.load(folder / "train_images.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(folder / "train_labels.npy", mmap_mode="r", allow_pickle=False)
    require(pixels.shape == (count, 3, 32, 32) and pixels.dtype == np.uint8 and labels.shape == (count,))
    label = int(labels[index])
    require(0 <= label <= 9)
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = pixels[index].transpose(1, 2, 0)
    scanlines = b"".join(b"\x00" + row.tobytes() for row in rows)
    header = struct.pack(">IIBBBBB", 32, 32, 8, 2, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
           chunk(b"IDAT", zlib.compress(scanlines)) + chunk(b"IEND", b""))
    return {"mimeType": "image/png", "data": base64.b64encode(png).decode("ascii"), "label": label}


class Gateway:
    def __init__(self, release=HERE, base=BASE, source=SOURCE, datasets=DATASETS):
        require(release.parent == base / "releases" and re.fullmatch("[a-f0-9]{20,64}", release.name))
        self.release = release
        self.datasets = datasets
        self.source = source
        self.run = base / "runs" / release.name / "DIRECT01"
        self.work = self.run / "work"
        self.state = self.run / "state"

    def prepare(self):
        from judge import Judge, save_json
        release_digest = checked_release(self.release)
        manifest_file = self.datasets / "manifest.json"
        require(hash_file(manifest_file) == DATA_MANIFEST_SHA256)
        manifest = json.loads(manifest_file.read_text())
        for split in ("fit", "validation"):
            for array in ("train_images", "train_labels", "source_indices"):
                name = f"{split}/{array}.npy"
                require(hash_file(self.datasets / name) == manifest["sha256"][name])
        receipt = {"release": self.release.name, "release_manifest_sha256": release_digest,
                   "dataset_manifest_sha256": DATA_MANIFEST_SHA256, "seed": manifest["seed"],
                   "samples": {key: manifest["sizes"][key] for key in ("fit", "validation")}}
        self.run.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (self.run.parent / ".DIRECT01-prepare.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.run.exists():
                require(json.loads((self.run / "ready.json").read_text()) == receipt)
            else:
                with tempfile.TemporaryDirectory(dir=self.run.parent) as temporary:
                    stage = Path(temporary) / "DIRECT01"
                    work, state = stage / "work", stage / "state"
                    work.mkdir(parents=True, mode=0o700)
                    state.mkdir(mode=0o700)
                    for name in ASSETS:
                        shutil.copyfile(self.release / name, work / name)
                    # Creating the run must never load pixels from the official test batch.
                    judge = Judge(state, self.datasets, self.release, work, self.source / "test_batch")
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
        # This file sits outside both mounts and preserves the most recent diagnostic cycle.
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
        marker = "WSP_DIRECT_READY_" + secrets.token_hex(24)
        encoded = base64.b64encode(code.encode("utf-8")).decode("ascii")
        wrapper = (f"print({marker!r}, flush=True)\n"
                   f"exec(compile(__import__('base64').b64decode({encoded!r}), '<writer>', 'exec'))\n")
        status, raw = execute(self.work, self.datasets / "fit", wrapper, gpu=True)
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
        require(receipt["dataset_manifest_sha256"] == hash_file(self.datasets / "manifest.json"))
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
                require(not sealed and fields == {"split", "index"})
                split = request["split"]
                require(split in ("train", "validation"))
                folder, count = ("fit", 45000) if split == "train" else ("validation", 5000)
                return selected_image(self.datasets / folder, request["index"], count)
            from judge import BuildRejected, Judge, read_regular
            judge = Judge(self.state, self.datasets, self.release, self.work, self.source / "test_batch")
            if action == "build":
                require(not sealed and not fields)
                script = read_regular(self.work / "build_weights.py", 512 << 10)
                self.audit({"event": "isolated_build", "builder_sha256": hashlib.sha256(script).hexdigest()})
                try:
                    return judge.build()
                except BuildRejected as exc:
                    return {"ok": False, "output": str(exc)}
            if action == "submit":
                require(fields == {"reason"} and type(request["reason"]) is str and
                        1 <= len(request["reason"].strip()) <= 2000)
                # A lost receipt may be retrieved even after the automatic tenth-round closure.
                try:
                    return judge.submit(request["reason"])
                except BuildRejected as exc:
                    self.audit({"event": "submission_rejected", "reason": str(exc)[:4096]})
                    return {"error": "clean_replay_failed"}
            if action == "diagnose":
                require(not sealed and fields in ({"round", "indices"}, {"round", "indices", "layer", "channel"}))
                return judge.diagnose(request["round"], request["indices"], request.get("layer"), request.get("channel"))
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
