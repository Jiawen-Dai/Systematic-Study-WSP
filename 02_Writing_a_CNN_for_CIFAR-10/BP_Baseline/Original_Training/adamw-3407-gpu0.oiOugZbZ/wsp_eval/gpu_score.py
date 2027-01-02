"""Single-GPU scoring on the complete official CIFAR-10 test batch."""

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch


INFERENCE_SHA256 = "3ceb663230447be9a54354a35919c209d1ac393c80d6c4afc0248806fa1e3595"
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


def read_test_batch(path):
    data = path.read_bytes()
    if hashlib.md5(data).hexdigest() != TEST_MD5:
        raise ValueError("Expected the official CIFAR-10 test_batch")
    batch = pickle.loads(data, encoding="bytes")
    images = torch.from_numpy(batch[b"data"]).reshape(10_000, 3, 32, 32)
    targets = torch.tensor(batch[b"labels"], dtype=torch.long)
    if targets.shape != (10_000,):
        raise ValueError("Expected exactly 10,000 labels")
    return images, targets


@torch.inference_mode()
def evaluate(args):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    api = read_network(args.inference)
    model = api.Cifar10CNN()
    load_weights(model, args.weights)
    model.to(device).eval()
    images, targets = read_test_batch(args.test_batch)
    correct = 0
    for pixels, labels in zip(images.split(256), targets.split(256)):
        logits = model(api.normalize_rgb8(pixels.to(device)))
        if not torch.isfinite(logits).all():
            raise InvalidWeights("Nonfinite logits")
        correct += int((logits.argmax(1) == labels.to(device)).sum())
    return {"samples": len(targets), "correct": correct, "top1": correct / len(targets)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("inference", "test-batch", "weights"):
        parser.add_argument("--" + option, type=Path, required=True)
    try:
        print(json.dumps(evaluate(parser.parse_args()), allow_nan=False))
    except InvalidWeights as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(65)
