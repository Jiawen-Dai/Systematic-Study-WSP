"""Load the pinned ViT and reconstruct its registered parameters for practice feedback."""

import hashlib
from types import ModuleType

import numpy as np
import torch


INFERENCE_SHA256 = "f6eac834c846a4bf596acbc51190b5e07ec3407abaaac48d4d816c65c7e1a66e"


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
