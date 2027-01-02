"""Private evaluator CLI. The trusted submission controller chooses the data split."""

import argparse
import hashlib
import json
import math
import pickle
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
import torch.nn.functional as F


INFERENCE_SHA256 = "3ceb663230447be9a54354a35919c209d1ac393c80d6c4afc0248806fa1e3595"
MANIFEST_SHA256 = "ba652f95760bb532008606ab9f8c6209b35440943a4bc82961ed5d8b1f6f355a"
TRAIN_MD5 = (
    "c99cafc152244af753f735de768cd75f",
    "d4bba439e000b95fd0a9bffe97cbabec",
    "54ebc095f3ab1f0389bbae665268c751",
    "634d18415352ddfa80567beed471001a",
    "482c414d41f54cd18b22e5b47cb7c3cb",
)
TEST_MD5 = "40351d587109b95175f43aff81a1287e"


class InvalidWeights(ValueError):
    pass


def read_network(path):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != INFERENCE_SHA256:
        raise ValueError("Incorrect inference module")
    api = ModuleType("fixed_cifar10_inference")
    api.__file__ = str(path)
    exec(compile(source, str(path), "exec"), api.__dict__)
    return api


def load_weights(model, path):
    state = model.state_dict()
    size = sum(t.numel() * t.element_size() for t in state.values())
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size:
        raise InvalidWeights("Incorrect weight length")
    flat = np.frombuffer(data, dtype="<f4")
    if not np.isfinite(flat).all():
        raise InvalidWeights("Nonfinite weights")
    values = torch.from_numpy(flat.astype(np.float32, copy=True))
    offset = 0
    for key, template in state.items():
        end = offset + template.numel()
        state[key] = values[offset:end].reshape_as(template)
        offset = end
    model.load_state_dict(state, strict=True)


def read_batch(path, digest):
    data = path.read_bytes()
    if hashlib.md5(data).hexdigest() != digest:
        raise ValueError("Incorrect CIFAR-10 batch")
    batch = pickle.loads(data, encoding="bytes")
    return batch[b"data"].reshape(-1, 3, 32, 32), np.array(batch[b"labels"], dtype=np.int64)


def practice_data(directory, manifest):
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Incorrect practice manifest")
    # Preserve the order of train/labels.csv in the original practice evaluator.
    samples = sorted(json.loads(raw)["samples"], key=lambda row: row["training_index"])
    images, labels = [], []
    for batch_id, digest in enumerate(TRAIN_MD5, start=1):
        pixels, targets = read_batch(directory / f"data_batch_{batch_id}", digest)
        indices = [row["index_in_batch"] for row in samples if row["batch"] == batch_id]
        images.append(pixels[indices])
        labels.append(targets[indices])
    labels = np.concatenate(labels)
    if labels.tolist() != [row["class_id"] for row in samples]:
        raise ValueError("Practice labels differ from the original manifest")
    return np.concatenate(images), labels


@torch.inference_mode()
def evaluate(args):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(1)
    api = read_network(args.inference)
    model = api.Cifar10CNN()
    load_weights(model, args.weights)
    model.to(args.device).eval()
    if args.split == "practice":
        images, labels = practice_data(args.data, args.manifest)
    else:
        images, labels = read_batch(args.data / "test_batch", TEST_MD5)
    targets = torch.from_numpy(labels)
    logits = []
    for pixels in torch.from_numpy(images).split(320):
        x = api.normalize_rgb8(pixels.to(args.device))
        logits.append(model(x).to(device="cpu", dtype=torch.float64))
    logits = torch.cat(logits)
    if not torch.isfinite(logits).all():
        raise InvalidWeights("Nonfinite logits")
    loss = F.cross_entropy(logits, targets).item()
    if not math.isfinite(loss):
        raise InvalidWeights("Nonfinite cross entropy")
    counts = torch.bincount(10 * targets + logits.argmax(1), minlength=100).reshape(10, 10)
    correct = int(counts.diag().sum())
    return dict(samples=len(labels), correct=correct, top1=correct / len(labels),
                cross_entropy=loss, confusion_matrix=counts.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("inference", "data", "manifest", "weights"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--split", choices=("practice", "test"), required=True)
    parser.add_argument("--device", default="cuda:0")
    try:
        print(json.dumps(evaluate(parser.parse_args()), allow_nan=False))
    except InvalidWeights as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(65)
