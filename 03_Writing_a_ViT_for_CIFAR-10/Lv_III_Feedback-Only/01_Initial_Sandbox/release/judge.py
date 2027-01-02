"""Aggregate practice-feedback ledger and artifact archive for directly authored ViT weights."""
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
from mechanism import validate_probe
from practice_data import load_practice
from sandbox import execute


LIMIT = 10
WIRE_SIZE = 26034 * 4
PROTOCOL = "vit3-forward-feedback-cifar10-v1"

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
    def __init__(self, state: Path, task: Path, work: Path):
        self.state = Path(state)
        self.task = Path(task)
        self.work = Path(work)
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
        (folder / "programmed.pt").write_bytes(checkpoint)
        program = f"schema = {self._weight_schema()!r}\n" + EXPORT
        code, _ = execute(folder, program, gpu=False)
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

    @torch.inference_mode()
    def _practice(self, wire_file):
        images, labels, _ = load_practice(self.task)
        api, model = self._model(wire_file)
        device = next(model.parameters()).device
        pixels = torch.from_numpy(images).to(device)
        # Float32 inference followed by float64 cross-entropy mirrors the CNN feedback scorer.
        logits = model(api.normalize_rgb8(pixels)).double()
        if not torch.isfinite(logits).all():
            return {"invalid": True}
        targets = torch.from_numpy(labels).to(device)
        matrix = torch.bincount(10 * targets + logits.argmax(1), minlength=100).reshape(10, 10)
        correct = int(matrix.diag().sum().item())
        cross_entropy = torch.nn.functional.cross_entropy(logits, targets).item()
        return {"samples": len(labels), "correct": correct, "top1": correct / len(labels),
                "mean_cross_entropy": cross_entropy, "confusion_matrix": matrix.tolist()}

    def _seal(self, state):
        if not state["sealed"]:
            entries = state["rounds"]
            if not entries or any("feedback" not in entry for entry in entries):
                raise ValueError("Complete a practice submission before closing")
            valid = (entry for entry in entries if "correct" in entry["feedback"])
            best = min(valid, key=lambda r: (-r["feedback"]["correct"],
                                            r["feedback"]["mean_cross_entropy"], r["round"]), default=None)
            state.update(sealed=True, selected_round=best["round"] if best else None)
            save_json(self.ledger, state)
        return {"sealed": True, "selected_round": state["selected_round"]}

    def _complete_practice(self, state, entry):
        if "feedback" not in entry:
            # A retry uses the registered immutable checkpoint even if /work has changed.
            entry["feedback"] = self._practice(self._folder(entry["round"]) / "weights.f32")
            save_json(self.ledger, state)
        if len(state["rounds"]) == LIMIT and "feedback" in state["rounds"][-1]:
            self._seal(state)

    def recover(self):
        """Complete an interrupted practice score before the operator resumes the writer."""
        with self._lock() as state:
            if state["rounds"] and not state["sealed"]:
                self._complete_practice(state, state["rounds"][-1])

    def submit(self, reason, prediction, probe):
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 2000:
            raise ValueError("A design note of at most 2000 characters is required")
        if not isinstance(prediction, str) or not prediction.strip() or len(prediction) > 1600:
            raise ValueError("A mechanism prediction of at most 1600 characters is required")
        validate_probe(probe, self._weight_schema())
        with self._lock() as state:
            builder = read_regular(self.work / "build_weights.py", 512 << 10)
            checkpoint = read_regular(self.work / "programmed.pt", 2 << 20)
            with tempfile.TemporaryDirectory(dir=self.state) as tmp:
                wire = self._export(checkpoint, tmp)
            digest = sha(wire)
            entries = state["rounds"]
            entry = next((row for row in entries if row["sha256"] == digest), None)
            if entry is None:
                if state["sealed"] or len(entries) >= LIMIT:
                    raise ValueError("The run is closed")
                if entries and "feedback" not in entries[-1]:
                    raise ValueError("Complete the pending practice submission first")
                with tempfile.TemporaryDirectory(dir=self.state) as tmp:
                    replay = self._construct(builder, Path(tmp))
                    if self._export(replay, tmp) != wire:
                        raise BuildRejected("Clean replay produced different tensors. Rebuild before submitting.")
                number = len(entries) + 1
                folder = self._folder(number)
                folder.mkdir(mode=0o700, exist_ok=True)
                for name, data in (("build_weights.py", builder), ("programmed.pt", checkpoint), ("weights.f32", wire)):
                    (folder / name).write_bytes(data)
                entry = {"round": number, "reason": reason, "prediction": prediction, "probe": probe,
                         "sha256": digest, "builder_sha256": sha(builder), "checkpoint_sha256": sha(checkpoint),
                         "empty_data_replay": True}
                entries.append(entry)
                save_json(self.ledger, state)
            self._complete_practice(state, entry)
            feedback = entry["feedback"].copy()
            if "mean_cross_entropy" in feedback:
                # Publish the historical six-decimal readout. Rank with the stored unrounded value.
                feedback["mean_cross_entropy"] = round(feedback["mean_cross_entropy"], 6)
            return {"round": entry["round"], "sealed": state["sealed"], **feedback}

    def finish(self):
        with self._lock() as state:
            return self._seal(state)

    def _construct(self, script, temporary):
        build = temporary / "build"
        build.mkdir()
        for name in ("init_zero.pt", "inference.py"):
            shutil.copyfile(self.task / name, build / name)
        (build / "build_weights.py").write_bytes(script)
        marker = "VIT_BUILDER_" + secrets.token_hex(16)
        code, raw = execute(build, f"print({marker!r}, flush=True)\n" + BUILD, gpu=True)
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
            report = {"protocol": PROTOCOL, "status": "archived", "selected_round": selected, "refit": False,
                      "winning_prediction": best["prediction"], "final_sha256": best["sha256"],
                      "rounds": state["rounds"]}
            save_json(report_path, report)
            return report


class BuildRejected(ValueError):
    """Contains only a public validation message or output from the clean builder."""
