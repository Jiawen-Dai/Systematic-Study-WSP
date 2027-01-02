"""Validation ledger and independent test scorer for directly authored CIFAR-10 weights."""
import contextlib
import fcntl
import hashlib
import json
import math
import os
import secrets
import shutil
import stat
import tempfile
from pathlib import Path

import numpy as np
import torch

import gpu_score
from mechanism import evaluate_probe, validate_probe
from sandbox import execute


LIMIT = 10
WIRE_SIZE = 26034 * 4
PROTOCOL = "vit3-direct-cifar10-v1"

# No writer-supplied Python is imported by the judge. Even the deserialization
# of the submitted .pt happens inside a clean sandbox under a fixed schema.
EXPORT = """
import numpy as np, torch
state = torch.load("programmed.pt", map_location="cpu", weights_only=True)
if not isinstance(state, dict) or set(state) != set(schema): raise ValueError("checkpoint keys")
with open("weights.f32","xb") as output:
    for k,shape in schema.items():
        t = state[k]
        if type(t) is not torch.Tensor or t.layout != torch.strided or t.dtype != torch.float32 or tuple(t.shape) != shape:
            raise ValueError("checkpoint shape or type")
        a = t.detach().contiguous().numpy().astype("<f4",copy=False)
        if not np.isfinite(a).all(): raise ValueError("nonfinite weights")
        output.write(a.tobytes())
"""
BUILD = """
import runpy, sys
sys.path.insert(0, "/work")
runpy.run_path("build_weights.py", run_name="__main__")
"""


def read_regular(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 < info.st_size <= limit:
            raise ValueError(f"Invalid {path.name}")
        data = stream.read(limit + 1)
        if len(data) != info.st_size:
            raise ValueError(f"{path.name} changed during submission")
        return data


def save_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = tmp.name
        try:
            tmp.write(json.dumps(value, allow_nan=False, indent=2).encode() + b"\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            os.unlink(name)
            raise
    try:
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Judge:
    def __init__(self, state: Path, datasets: Path, task: Path, work: Path, test_batch: Path):
        self.state = Path(state)
        self.datasets = Path(datasets)
        self.task = Path(task)
        self.work = Path(work)
        self.test_batch = Path(test_batch)
        self.state.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.ledger = self.state / "ledger.json"
        self._schema = None

    def _weight_schema(self):
        if self._schema is None:
            api = gpu_score.read_network(self.task / "inference.py")
            tensors = api.Cifar10ViT().state_dict()
            schema = {key: tuple(t.shape) for key, t in tensors.items()}
            if (any(t.dtype != torch.float32 for t in tensors.values())
                    or sum(math.prod(shape) for shape in schema.values()) * 4 != WIRE_SIZE):
                raise ValueError("Invalid trusted ViT weight schema")
            self._schema = schema
        return self._schema

    @contextlib.contextmanager
    def _lock(self):
        with (self.state / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = (json.loads(self.ledger.read_text()) if self.ledger.exists() else
                     {"protocol": PROTOCOL, "refit": False, "sealed": False, "selected_round": None, "rounds": []})
            if state["protocol"] != PROTOCOL or state["refit"] is not False:
                raise ValueError("Run protocol changed")
            yield state

    def status(self):
        with self._lock() as state:
            return state

    def _export(self, checkpoint, temporary):
        # Keep trusted export code apart from writer scripts to avoid shadowing
        # imported packages. Only a regular checkpoint is copied into this box.
        folder = Path(temporary) / "export"
        folder.mkdir()
        empty = Path(temporary) / "empty-export-data"
        empty.mkdir()
        (folder / "programmed.pt").write_bytes(checkpoint)
        program = f"schema = {self._weight_schema()!r}\n" + EXPORT
        code, _ = execute(folder, empty, program, gpu=False)
        if code:
            raise ValueError("Invalid checkpoint or checkpoint exporter unavailable")
        wire = read_regular(folder / "weights.f32", WIRE_SIZE)
        if len(wire) != WIRE_SIZE or not np.isfinite(np.frombuffer(wire, dtype="<f4")).all():
            raise ValueError("Invalid exported tensor values")
        return wire

    def _folder(self, number):
        return self.state / f"round-{number:02d}"

    def _model(self, wire_file):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.set_num_threads(1)
        api = gpu_score.read_network(self.task / "inference.py")
        model = api.Cifar10ViT()
        gpu_score.load_weights(model, wire_file)
        return api, model.to("cuda:0").eval()

    def _validation(self):
        folder = self.datasets / "validation"
        x = np.load(folder / "train_images.npy", mmap_mode="r", allow_pickle=False)
        y = np.load(folder / "train_labels.npy", mmap_mode="r", allow_pickle=False)
        if x.shape != (5000, 3, 32, 32) or y.shape != (5000,):
            raise ValueError("Expected 5,000 fixed validation samples")
        return x, y

    @torch.inference_mode()
    def _score(self, wire_file, *, test=False):
        api, model = self._model(wire_file)
        if test:
            x, y = gpu_score.read_test_batch(self.test_batch)
        else:
            x, y = self._validation()
        predictions = []
        device = next(model.parameters()).device
        for pos in range(0, len(y), 256):
            pixels = torch.as_tensor(np.array(x[pos:pos+256], copy=True))
            logits = model(api.normalize_rgb8(pixels.to(device)))
            if not torch.isfinite(logits).all():
                return {"invalid": True}
            predictions.append(logits.argmax(1).cpu().numpy())
        pred = np.concatenate(predictions)
        y = np.asarray(y)
        correct = int(np.count_nonzero(pred == y))
        out = {"samples": len(y), "correct": correct, "top1": correct / len(y)}
        if not test:
            out["confusion_matrix"] = np.bincount(10*y+pred, minlength=100).reshape(10, 10).tolist()
            out["error_examples"] = [np.flatnonzero((y == k) & (pred != k))[:3].tolist() for k in range(10)]
        return out

    def _seal(self, state):
        entries = state["rounds"]
        if not entries or not all("feedback" in r for r in entries):
            raise ValueError("Complete a validation submission before closing")
        if not state["sealed"]:
            good = [r for r in entries if "correct" in r["feedback"]]
            best = max(good, key=lambda r: r["feedback"]["correct"], default=None)
            state.update(sealed=True, selected_round=best["round"] if best else None)
            save_json(self.ledger, state)
        return {"sealed": True, "selected_round": state["selected_round"]}

    def submit(self, reason, prediction, probe):
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 2000:
            raise ValueError("A revision note of at most 2000 characters is required")
        if not isinstance(prediction, str) or not prediction.strip() or len(prediction) > 1600:
            raise ValueError("A mechanism prediction of at most 1600 characters is required")
        validate_probe(probe, self._weight_schema())
        with self._lock() as state:
            builder = read_regular(self.work / "build_weights.py", 512 << 10)
            checkpoint = read_regular(self.work / "programmed.pt", 2 << 20)
            with tempfile.TemporaryDirectory(dir=self.state) as tmp:
                wire = self._export(checkpoint, tmp)
            digest = sha(wire)
            entry = next((r for r in state["rounds"] if r["sha256"] == digest), None)
            if entry is None:
                if state["sealed"] or len(state["rounds"]) >= LIMIT:
                    raise ValueError("The run is closed")
                if state["rounds"] and "feedback" not in state["rounds"][-1]:
                    raise ValueError("Retry the pending submission first")
                # A score is issued only after the same tensors can be regenerated
                # by this source in a blank workspace with an empty /data mount.
                with tempfile.TemporaryDirectory(dir=self.state) as tmp:
                    replay = self._construct(builder, Path(tmp))
                    if self._export(replay, tmp) != wire:
                        raise BuildRejected("Clean replay produced different tensors. Rebuild this version before submitting.")
                number = len(state["rounds"]) + 1
                folder = self._folder(number)
                # Recover a partial pre-ledger snapshot after a host interruption.
                folder.mkdir(mode=0o700, exist_ok=True)
                for name, data in (("build_weights.py", builder), ("programmed.pt", checkpoint), ("weights.f32", wire)):
                    (folder / name).write_bytes(data)
                entry = {"round": number, "reason": reason, "prediction": prediction, "probe": probe, "sha256": digest,
                         "builder_sha256": sha(builder), "checkpoint_sha256": sha(checkpoint),
                         "empty_data_replay": True}
                state["rounds"].append(entry)
                save_json(self.ledger, state)
            if "feedback" not in entry:
                entry["feedback"] = self._score(self._folder(entry["round"]) / "weights.f32")
                save_json(self.ledger, state)
            if len(state["rounds"]) == LIMIT:
                self._seal(state)
            return {"round": entry["round"], "sealed": state["sealed"], **entry["feedback"]}

    @torch.inference_mode()
    def diagnose(self, round_no, indices, block=None, head=None):
        if (block is not None or head is not None) and (
                type(block) is not int or not 1 <= block <= 3 or type(head) is not int or not 0 <= head <= 3):
            raise ValueError("Choose a block (1 to 3) and a head (0 to 3) together")
        limit = 4 if block is not None else 16
        if not isinstance(indices, list) or not 1 <= len(indices) <= limit or any(
                type(i) is not int or i < 0 or i >= 5000 for i in indices):
            raise ValueError(f"Choose 1 to {limit} validation indices in [0, 4999]")
        with self._lock() as state:
            if type(round_no) is not int or not 1 <= round_no <= len(state["rounds"]):
                raise ValueError("Unknown round")
            if "correct" not in state["rounds"][round_no-1].get("feedback", {}):
                raise ValueError("This round has no valid score")
            api, model = self._model(self._folder(round_no) / "weights.f32")
            x, y = self._validation()
            pixels = torch.from_numpy(x[indices]).to(next(model.parameters()).device)
            logits, outputs, attention = model.inspect(api.normalize_rgb8(pixels), block=block, head=head)
            logits = logits.cpu()
            summaries = {f"block{i}": (v.double().mean(1).cpu(), v.amax(1).cpu())
                         for i, v in enumerate(outputs, start=1)}
            if attention is not None:
                attention = attention.cpu()
            samples = []
            for j, index in enumerate(indices):
                item = {"index": index, "true_label": int(y[index]), "predicted": int(logits[j].argmax()),
                        "logits": logits[j].tolist(),
                        "activations": {name: {"mean": mean[j].tolist(), "max": peak[j].tolist()}
                                        for name, (mean, peak) in summaries.items()}}
                if attention is not None:
                    item["attention"] = attention[j].tolist()
                samples.append(item)
            return {"round": round_no, "samples": samples}

    def finish(self):
        with self._lock() as state:
            return self._seal(state)

    def _construct(self, script, temporary):
        build = temporary / "build"
        empty = temporary / "empty-build-data"
        empty.mkdir()
        build.mkdir()
        for name in ("init_zero.pt", "inference.py"):
            shutil.copyfile(self.task / name, build / name)
        (build / "build_weights.py").write_bytes(script)
        marker = "VIT_BUILDER_" + secrets.token_hex(16)
        code, raw = execute(build, empty, f"print({marker!r}, flush=True)\n" + BUILD, gpu=True)
        if code:
            # Discard any host bootstrap diagnostics emitted before sandbox entry.
            detail = raw.partition(marker.encode("ascii") + b"\n")[2].decode(errors="replace")[-3000:]
            raise BuildRejected("The clean build failed. " + detail)
        try:
            return read_regular(build / "programmed.pt", 2 << 20)
        except (OSError, ValueError) as exc:
            raise BuildRejected("The builder must write a regular programmed.pt file in /work.") from exc

    def build(self):
        with self._lock() as state:
            if state["sealed"]:
                raise ValueError("The run is closed")
            script = read_regular(self.work / "build_weights.py", 512 << 10)
            with tempfile.TemporaryDirectory(dir=self.state) as tmp:
                checkpoint = self._construct(script, Path(tmp))
                wire = self._export(checkpoint, tmp)
            # Replace even a pre-existing symlink as an ordinary directory entry.
            with tempfile.NamedTemporaryFile(dir=self.work, delete=False) as output:
                name = Path(output.name)
                output.write(checkpoint)
            try:
                os.replace(name, self.work / "programmed.pt")
            finally:
                name.unlink(missing_ok=True)
            return {"ok": True, "output": f"Built /work/programmed.pt with empty /data. Tensor SHA-256: {sha(wire)}"}

    def finalize(self):
        """Operator-only. Freeze first; never expose its output to the writer."""
        with self._lock() as state:
            if not state["sealed"]:
                raise ValueError("Writer is still active")
            report_path = self.state / "report.json"
            if report_path.is_file():
                return json.loads(report_path.read_text())
            selected = state["selected_round"]
            if selected is None:
                report = {"protocol": PROTOCOL, "selected_round": None, "refit": False,
                          "status": "no_valid_submission", "rounds": state["rounds"]}
                save_json(report_path, report)
                return report
            best = state["rounds"][selected-1]
            archive = self._folder(selected)
            final = self.state / "final"
            expected = {"build_weights.py": (512 << 10, best["builder_sha256"]),
                        "programmed.pt": (2 << 20, best["checkpoint_sha256"]),
                        "weights.f32": (WIRE_SIZE, best["sha256"])}
            if not final.exists():
                with tempfile.TemporaryDirectory(dir=self.state) as tmp:
                    ready = Path(tmp) / "final"
                    ready.mkdir()
                    for name, (size, digest) in expected.items():
                        data = read_regular(archive / name, size)
                        if sha(data) != digest:
                            raise ValueError("Registered artifact checksum mismatch")
                        (ready / name).write_bytes(data)
                    os.rename(ready, final)
            for name, (size, digest) in expected.items():
                if sha(read_regular(final / name, size)) != digest:
                    raise ValueError("Final artifact checksum mismatch")
            started = self.state / "test-started.json"
            if started.exists():
                raise ValueError("The official test attempt was interrupted. An operator must inspect this run.")
            # The private intervention touches an independently loaded validation
            # model. Only a successful check commits us to an official test attempt.
            api, model = self._model(final / "weights.f32")
            x_val, y_val = self._validation()
            mechanism_check = evaluate_probe(api, model, x_val, y_val, best["probe"])
            save_json(self.state / "mechanism-check.json", mechanism_check)
            del model
            final_hash = sha((final / "weights.f32").read_bytes())
            save_json(started, {"selected_round": selected, "final_sha256": final_hash})
            outcome = self._score(final / "weights.f32", test=True)
            report = {"protocol": PROTOCOL, "selected_round": selected, "refit": False,
                      "winning_prediction": best["prediction"], "mechanism_check": mechanism_check,
                      "validation": best["feedback"], "test": outcome, "rounds": state["rounds"],
                      "validation_sha256": best["sha256"], "final_sha256": final_hash}
            save_json(report_path, report)
            return report


class BuildRejected(ValueError):
    """Contains only a public validation message or output from the clean builder."""
