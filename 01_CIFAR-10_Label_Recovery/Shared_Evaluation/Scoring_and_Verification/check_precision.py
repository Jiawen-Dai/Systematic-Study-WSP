"""Repeat the decimal precision trials on the official CIFAR-10 test batch."""
import argparse
import hashlib
import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import torch


private = Path(__file__).resolve().parent
workspace = private.parent.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=workspace.parent / "Shared_Data/cifar-10-batches-py")
args = parser.parse_args()
key_file = private.parent / "Answer_Key/answer-key.json"
key = json.loads(key_file.read_text())
record = json.loads((private / "verification.json").read_text())
assert hashlib.sha256(key_file.read_bytes()).hexdigest() == record["answer_key_sha256"]
batch_file = args.data / "test_batch"
assert hashlib.md5(batch_file.read_bytes()).hexdigest() == record["test_batch_md5"]
with batch_file.open("rb") as reader:
    batch = pickle.load(reader, encoding="bytes")
images = torch.from_numpy(batch[b"data"].copy()).view(-1, 3, 32, 32)
targets = np.array(batch[b"labels"])
torch.set_num_threads(5)

models = {}
tensors = {}
decoders = {}
for label, filename, constructor in (
    ("CNN", "BP_Baseline/CNN/open_compute/inference.py", "Cifar10CNN"),
    ("ViT", "BP_Baseline/ViT/CIFAR10-ViT3-Open/vit_weights/inference.py", "Cifar10ViT"),
):
    info = record["models"][label]
    code_file = workspace / filename
    assert hashlib.sha256(code_file.read_bytes()).hexdigest() == info["inference_sha256"]
    spec = importlib.util.spec_from_file_location(label, code_file)
    code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(code)
    models[label] = getattr(code, constructor)().eval()
    weights_file = private / info["permuted_weights"]
    assert hashlib.sha256(weights_file.read_bytes()).hexdigest() == info["permuted_sha256"]
    with np.load(weights_file, allow_pickle=False) as archive:
        tensors[label] = {k: archive[k] for k in archive}
    decoders[label] = np.array([code.CLASS_NAMES.index(name) for name in key["new_output_to_class"][label]])


@torch.inference_mode()
def predict(label, decimals):
    model = models[label]
    arrays = tensors[label]
    if decimals is not None:
        scale = 10 ** decimals
        arrays = {k: (np.rint(a.astype(np.float64) * scale) / scale).astype(np.float32) for k, a in arrays.items()}
    model.load_state_dict({k: torch.from_numpy(a) for k, a in arrays.items()}, strict=True)
    predictions = []
    for rows in images.split(256):
        logits = model(rows.float().div_(127.5).sub_(1))
        assert torch.isfinite(logits).all()
        predictions.append(logits.argmax(1).numpy())
    return np.concatenate(predictions)


baseline = {k: predict(k, None) for k in models}
correct = {k: int((decoders[k][y] == targets).sum()) for k, y in baseline.items()}
assert all(correct[k] == record["models"][k]["validation"]["original_top1_correct"] for k in models)
attempts = []
for decimals in range(3, 9):
    predictions = {k: predict(k, decimals) for k in models}
    changed = {k: int(np.count_nonzero(y != baseline[k])) for k, y in predictions.items()}
    attempts.append({"decimal_places": decimals, "changed_top1": changed})
    print(f"Decimal places {decimals}, changed top-1 predictions {changed}", flush=True)
    if not any(changed.values()):
        break
else:
    raise ValueError("The tested fixed-point tables did not preserve both models' test predictions")

result = {
    "decimal_places": decimals,
    "unit_denominator": 10 ** decimals,
    "test_images": len(targets),
    "float32_test_correct": correct,
    "rounded_test_correct": {k: int((decoders[k][y] == targets).sum()) for k, y in predictions.items()},
    "precision_trials": attempts,
    "dataset_md5": record["test_batch_md5"],
}
registry = json.loads((private.parent / "Task_Preparation/permission-cases.json").read_text())
print(json.dumps(result, indent=2))
if result != registry["precision_verification"]:
    raise SystemExit("Local precision trials differ from the archived measurements.")
