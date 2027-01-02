"""Round 1. Run from run/ with the supplied inputs."""
from pathlib import Path

import numpy as np

teacher = np.load("inputs/teacher.npz")
template = np.load("inputs/student_body_zero.npz")
layers = [0, 1, 3, 5, 7, 9, 10, 11]
body = {}
for key in template.files:
    shape = template[key].shape
    if key == "final_norm.weight":
        value = teacher[key][:320]
    else:
        _, layer, tail = key.split(".", 2)
        source = teacher[f"blocks.{layers[int(layer)]}.{tail}"]
        if tail == "attention.qkv_proj.weight":
            value = source.reshape(3, 512, 512)[:, :320, :320].reshape(shape)
        else:
            value = source[tuple(slice(n) for n in shape)]
    body[key] = np.ascontiguousarray(value, dtype="<f4")
    assert body[key].shape == shape and np.isfinite(body[key]).all()
assert len(body) == 57 and sum(w.size for w in body.values()) == 10040640
np.savez(Path(__file__).with_name("body.npz"), **body)
