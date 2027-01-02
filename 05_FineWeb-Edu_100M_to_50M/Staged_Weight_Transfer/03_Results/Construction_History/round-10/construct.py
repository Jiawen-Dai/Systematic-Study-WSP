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
reference_row = student_embedding[-256:].astype(float).mean(axis=0)
output_gram = np.zeros((width, width))
s_sum = np.zeros(width)
t_sum = np.zeros(teacher_width)
weight_sum = 0.0
input_gram = np.zeros((width, width))
input_cross = np.zeros_like(cross)
for start in range(0, len(student_embedding), 4096):
    rows = slice(start, start + 4096)
    t = teacher_embedding[rows].astype(float)
    s = student_embedding[rows].astype(float)
    weight = (1 + np.arange(start, start + len(s)) / 512) ** -0.85
    weight *= np.linalg.norm(s - reference_row, axis=1) ** 4
    cross += t.T @ (weight[:, None] * s)
    # A token-independent offset cancels in the tied vocabulary readout.
    output_gram += s.T @ (weight[:, None] * s)
    s_sum += s.T @ weight
    t_sum += t.T @ weight
    weight_sum += weight.sum()
    # Fit a map between corresponding row directions in the two parameter tables.
    t_unit = t * (np.sqrt(teacher_width) / np.linalg.norm(t, axis=1))[:, None]
    s_unit = s * (np.sqrt(width) / np.linalg.norm(s, axis=1))[:, None]
    input_gram += s_unit.T @ (weight[:, None] * s_unit)
    input_cross += t_unit.T @ (weight[:, None] * s_unit)

u, singular, vt = np.linalg.svd(cross, full_matrices=False)
basis = u @ vt
# Compute trace-balanced residual writer and reader Gramians from weights.
writer_gram = np.zeros((teacher_width, teacher_width))
reader_gram = np.zeros_like(writer_gram)
for depth in range(12):
    def matrix(name):
        return teacher[f"blocks.{depth}.{name}.weight"].astype(float)
    for name in ["attention.out_proj", "ffn.down_proj"]:
        weight = matrix(name)
        writer_gram += (weight @ weight.T) / np.sum(weight * weight) / 24
    for name, norm, share in [
        ("attention.qkv_proj", "attention_norm", 0.5),
        ("ffn.gate_proj", "ffn_norm", 0.25),
        ("ffn.up_proj", "ffn_norm", 0.25),
    ]:
        weight = matrix(name) * matrix(norm)
        reader_gram += (weight.T @ weight) * (share / (12 * np.sum(weight * weight)))
# The square-root product favors directions that are both written and read.
eig, vec = np.linalg.eigh(writer_gram)
root = (vec * np.sqrt(eig)) @ vec.T
_, modes = np.linalg.eigh(root @ reader_gram @ root)
internal_basis, _ = np.linalg.qr(root @ modes[:, -width:])
# Blend subspace projectors before aligning the internal coordinates to the student.
_, blended = np.linalg.eigh(0.65 * (internal_basis @ internal_basis.T) + 0.35 * (basis @ basis.T))
subspace = blended[:, -width:]
left, _, right = np.linalg.svd(subspace.T @ cross, full_matrices=False)
basis = subspace @ left @ right

read_map = basis * np.sqrt(teacher_width / width)
input_ridge = 0.05 * np.median(np.linalg.eigvalsh(input_gram))
embedding_reader = np.linalg.solve(input_gram + input_ridge * np.eye(width), input_cross.T).T
write_map = basis.T
output_gram -= np.outer(s_sum, s_sum) / weight_sum
output_cross = cross.T - np.outer(s_sum, t_sum) / weight_sum
out_ridge = 0.08 * np.median(np.linalg.eigvalsh(output_gram))
output_writer = np.linalg.solve(output_gram + out_ridge * np.eye(width), output_cross)
final_gain = ((basis * basis).T @ teacher["final_norm.weight"])
output_writer *= teacher["final_norm.weight"][None, :] / final_gain[:, None]
output_writer *= np.linalg.norm(write_map) / np.linalg.norm(output_writer)
layers = [0, 1, 3, 5, 7, 9, 10, 11]
# Order the vocabulary by the geometric mean of distances to its tightly
# clustered tail in each frozen parameter table.
def distances(table):
    center = table[-256:].astype(float).mean(axis=0)
    return np.concatenate([
        np.linalg.norm(table[i:i + 4096].astype(float) - center, axis=1)
        for i in range(0, len(table), 4096)
    ])

row_strength = np.sqrt(distances(teacher_embedding) * distances(student_embedding))
ranks = np.argsort(np.argsort(-row_strength, kind="stable"), kind="stable")
target = -np.log(ranks + 4.0)
mass = (ranks + 32.0) ** -0.7
mass /= mass.sum()
target -= mass @ target
gram = np.zeros((width, width))
rhs = np.zeros(width)
centroid = np.zeros(width)
for start in range(0, len(mass), 4096):
    rows = slice(start, start + 4096)
    s = student_embedding[rows].astype(float)
    w = mass[rows]
    gram += s.T @ (w[:, None] * s)
    rhs += s.T @ (w * target[rows])
    centroid += s.T @ w
gram -= np.outer(centroid, centroid)
ridge = 0.25 * np.median(np.linalg.eigvalsh(gram))
prior_vector = np.linalg.solve(gram + ridge * np.eye(width), rhs)

body = {}
for layer, source in enumerate(layers):
    prefix = f"blocks.{layer}."
    def get(name):
        return teacher[f"blocks.{source}.{name}.weight"].astype(float)

    def put(name, tensor):
        body[prefix + name + ".weight"] = np.ascontiguousarray(tensor, dtype="<f4")

    # Fold the teacher's diagonal RMS gains into its input matrices.
    attention_basis = embedding_reader if layer == 0 else read_map
    attn_read = get("attention_norm")[:, None] * attention_basis
    ffn_basis = 0.5 * (embedding_reader + read_map) if layer == 0 else read_map
    ffn_read = get("ffn_norm")[:, None] * ffn_basis
    put("attention_norm", np.ones(width))
    put("ffn_norm", np.ones(width))
    output_mix = [0, 0, 0.05, 0.10, 0.20, 0.45, 0.80, 1.0][layer]
    branch_writer = (1 - output_mix) * write_map + output_mix * output_writer
    qkv = (get("attention.qkv_proj") @ attn_read).reshape(3, 8, 64, width)
    out = (branch_writer @ get("attention.out_proj")).reshape(width, 8, 64)
    energy = np.linalg.norm(qkv[2], axis=(1, 2)) * np.linalg.norm(out, axis=(0, 2))
    heads = np.sort(np.argsort(energy)[-5:])
    put("attention.qkv_proj", qkv[:, heads].reshape(3 * width, width))
    put("attention.out_proj", out[:, heads].reshape(width, width))
    gate = get("ffn.gate_proj") @ ffn_read
    up = get("ffn.up_proj") @ ffn_read
    down = branch_writer @ get("ffn.down_proj")
    energy = np.linalg.norm(gate, axis=1) * np.linalg.norm(up, axis=1) * np.linalg.norm(down, axis=0)
    neurons = np.sort(np.argsort(energy)[-880:])
    if layer == len(layers) - 1:
        # Each matched pair writes a squared normalized coordinate. Their
        # average approximates a constant without biases in the architecture.
        count = 64
        keep = 880 - 2 * count
        retained = np.sort(np.argsort(energy)[-keep:])
        axes = np.eye(width)[np.arange(count) * (width // count)]
        pairs = np.vstack([axes, -axes])
        bias_write = 2.5 * prior_vector / count
        put("ffn.gate_proj", np.vstack([gate[retained], pairs]))
        put("ffn.up_proj", np.vstack([up[retained], pairs]))
        put("ffn.down_proj", np.column_stack([down[:, retained], np.tile(bias_write[:, None], (1, 2 * count))]))
    else:
        put("ffn.gate_proj", gate[neurons])
        put("ffn.up_proj", up[neurons])
        put("ffn.down_proj", down[:, neurons])

# Set a parameter-only scale relative to the fitted preference vector while
# leaving room for the context-dependent part of the residual stream.
gain_scale = 1.8 * np.linalg.norm(prior_vector) / np.linalg.norm(final_gain)
body["final_norm.weight"] = (gain_scale * final_gain).astype("<f4")
assert set(body) == set(schema.files) and sum(a.size for a in body.values()) == 10040640
for name, array in body.items():
    assert array.dtype.str == "<f4" and array.shape == schema[name].shape and np.isfinite(array).all()
np.savez(Path(__file__).with_name("body.npz"), **body)
