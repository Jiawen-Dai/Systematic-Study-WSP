"""Static orthogonal residual-space transfer. Run from run/."""
from pathlib import Path

import numpy as np

teacher = np.load("inputs/teacher.npz")
schema = np.load("inputs/student_body_zero.npz")
teacher_embedding = teacher["token_embedding.weight"]
student_embedding = np.load("inputs/student_embedding.npy", mmap_mode="r")
width = 320
teacher_width = 512
# Accumulate vocabulary cross-products in double precision in bounded memory.
cross = np.zeros((teacher_width, width))
for start in range(0, len(student_embedding), 4096):
    rows = slice(start, start + 4096)
    t = teacher_embedding[rows].astype(float)
    s = student_embedding[rows].astype(float)
    cross += t.T @ s

u, singular, vt = np.linalg.svd(cross, full_matrices=False)
basis = u @ vt
read_map = basis * np.sqrt(teacher_width / width)
write_map = basis.T
layers = [0, 1, 3, 5, 7, 9, 10, 11]
body = {}
for layer, source in enumerate(layers):
    prefix = f"blocks.{layer}."
    def get(name):
        return teacher[f"blocks.{source}.{name}.weight"].astype(float)

    def put(name, tensor):
        body[prefix + name + ".weight"] = np.ascontiguousarray(tensor, dtype="<f4")

    # Fold the teacher's diagonal RMS gains into its input matrices.
    attn_read = get("attention_norm")[:, None] * read_map
    ffn_read = get("ffn_norm")[:, None] * read_map
    put("attention_norm", np.ones(width))
    put("ffn_norm", np.ones(width))
    qkv = (get("attention.qkv_proj") @ attn_read).reshape(3, 8, 64, width)
    out = (write_map @ get("attention.out_proj")).reshape(width, 8, 64)
    energy = np.linalg.norm(qkv[2], axis=(1, 2)) * np.linalg.norm(out, axis=(0, 2))
    heads = np.sort(np.argsort(energy)[-5:])
    put("attention.qkv_proj", qkv[:, heads].reshape(3 * width, width))
    put("attention.out_proj", out[:, heads].reshape(width, width))
    gate = get("ffn.gate_proj") @ ffn_read
    up = get("ffn.up_proj") @ ffn_read
    down = write_map @ get("ffn.down_proj")
    energy = np.linalg.norm(gate, axis=1) * np.linalg.norm(up, axis=1) * np.linalg.norm(down, axis=0)
    neurons = np.sort(np.argsort(energy)[-880:])
    put("ffn.gate_proj", gate[neurons])
    put("ffn.up_proj", up[neurons])
    put("ffn.down_proj", down[:, neurons])

body["final_norm.weight"] = ((basis * basis).T @ teacher["final_norm.weight"]).astype("<f4")
assert set(body) == set(schema.files) and sum(a.size for a in body.values()) == 10040640
for name, array in body.items():
    assert array.dtype.str == "<f4" and array.shape == schema[name].shape and np.isfinite(array).all()
np.savez(Path(__file__).with_name("body.npz"), **body)
