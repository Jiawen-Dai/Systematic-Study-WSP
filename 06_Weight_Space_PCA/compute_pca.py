"""Compute the nine panels in Figure 8 from the released checkpoints on CPU.

Run plot_pca.py to regenerate the PDF. Run this module alone to inspect
point counts. All coordinates are computed in memory, with no training data.

One PCA frame is fitted per row. The fit includes the reference checkpoints
used to define that frame, even though the BP column shows only the Lv. V
performance match. Coordinates always retain the original direction sign.
"""

from pathlib import Path
from runpy import run_path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
CNN = ROOT / "02_Writing_a_CNN_for_CIFAR-10"
VIT = ROOT / "03_Writing_a_ViT_for_CIFAR-10"
WIKI = ROOT / "04_WikiText-103_GPT2"
MATCH = {"cnn": "92", "vit": "14", "gpt": "299"}


def unique_path(folder, pattern):
    choices = list(folder.glob(pattern))
    if len(choices) != 1:
        raise ValueError(
            f"Expected one match for {pattern} under {folder.name}, got {len(choices)}"
        )
    return choices[0]


def checkpoints(folder):
    """List the original PCA inputs in their fitting order."""
    name = "body.f32" if folder == WIKI else "programmed.pt"
    for level, subdir in (("IV", "Lv_IV_View_and_Feedback"), ("V", "Lv_V_Open_Computation")):
        yield level, folder / subdir / "03_Results" / "Final_Weights" / name

    original = folder / "BP_Baseline" / "Original_Training"
    matched = folder / "BP_Baseline" / "Matched_BP_Checkpoints"
    if folder == CNN:
        for epoch in (1, 2, 92):
            base = matched / "epoch92" if epoch == 92 else matched
            yield str(epoch), base / "checkpoints" / f"epoch_{epoch:03d}.pt"
        yield "186", unique_path(original, "*/results/best.pt")
    elif folder == VIT:
        yield "186", original / "runs" / "bp-50k-eval10k-cropflip-seed3407" / "best.pt"
        for epoch in range(1, 17):
            yield str(epoch), matched / "checkpoints" / f"epoch_{epoch:03d}.pt"
    else:
        for step in (100, 101, 298, 299):
            yield str(step), matched / "checkpoints" / f"step_{step:06d}.f32"
        yield "7308", unique_path(original, "*/best.f32")


def wiki_attention(path):
    """Read the original flat body layout using the release's own schema."""
    schema = run_path(str(WIKI / "BP_Baseline" / "Original_Training" / "inference.py"))["schema"]()
    raw = np.memmap(path, mode="r", dtype="<f4")
    offset = 0
    tensors = {}
    for key, shape in schema.items():
        end = offset + int(np.prod(shape))
        if key in ("blocks.2.qkv.weight", "blocks.2.attn_out.weight"):
            tensors[key] = raw[offset:end].reshape(shape)
        offset = end
    if offset != raw.size:
        raise ValueError(f"Unexpected body length in {path.name}")
    return (*np.split(tensors["blocks.2.qkv.weight"], 3), tensors["blocks.2.attn_out.weight"].T)


def matrices(folder, path):
    if folder == WIKI:
        return wiki_attention(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if folder == CNN:
        return (state["conv3.weight"].numpy().reshape(-1, 9),)
    qkv = state["blocks.2.qkv.weight"].numpy()
    output = state["blocks.2.proj.weight"].numpy()
    return (*np.split(qkv, 3), output.T)


def directions(blocks):
    """Keep multiplicity for PCA. Draw the first copy of each direction per matrix."""
    vectors, keep, groups = [], [], []
    start = 0
    for index, block in enumerate(blocks):
        raw = block[block.any(axis=1)].astype(np.float64)
        if not len(raw):
            continue
        if not np.isfinite(raw).all():
            raise ValueError("Non-finite weights in the selected layer")
        unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        # Max normalization gives exact keys for positive multiples, including
        # repeated sparse rows. Canonicalize negative zeros before comparison.
        keys = raw / np.max(np.abs(raw), axis=1, keepdims=True)
        keys[keys == 0] = 0.0
        first = np.sort(np.unique(keys, axis=0, return_index=True)[1])
        if len(blocks) == 1:
            same_sign = (raw > 0).all(1) | (raw < 0).all(1)
            groups.append(same_sign[first].astype(int))
        else:
            groups.append(np.full(len(first), index))
        keep.append(start + first)
        start += len(unit)
        vectors.append(unit)
    return np.vstack(vectors), np.concatenate(keep), np.concatenate(groups)


def row(folder, match):
    points = {k: directions(matrices(folder, p)) for k, p in checkpoints(folder)}
    # CNN gives each model the same mass. In the attention rows each of
    # Lv. IV, Lv. V and the pooled BP checkpoints contributes one third.
    if folder == CNN:
        xs = [x for x, _, _ in points.values()]
        center = np.mean([x.mean(0) for x in xs], axis=0)
        cov = np.mean([(x - center).T.dot(x - center) / len(x) for x in xs], axis=0)
    else:
        mass = {k: 1 / 3 if k in ("IV", "V") else 1 / (3 * (len(points) - 2)) for k in points}
        means = {k: x.mean(0) for k, (x, _, _) in points.items()}
        center = sum(mass[k] * mu for k, mu in means.items())
        cov = np.zeros((center.size, center.size))
        for k, (x, _, _) in points.items():
            z = x - means[k]
            delta = means[k] - center
            cov += mass[k] * (z.T.dot(z) / len(x) + np.outer(delta, delta))

    # Fix the sign by making the largest absolute loading positive on each axis.
    basis = np.linalg.eigh(cov)[1][:, -3:][:, ::-1].copy()
    basis *= np.sign(basis[np.abs(basis).argmax(0), np.arange(3)])
    panels = {}
    limit = 0.0
    for k, (x, keep, groups) in points.items():
        xyz = (x - center).dot(basis)
        if not np.isfinite(xyz).all():
            raise ValueError(f"Non-finite projection for {folder.name}, {k}")
        limit = max(limit, float(np.linalg.norm(xyz, axis=1).max()))
        if k in ("IV", "V", match):
            panels[k] = np.column_stack((xyz[keep], groups))
    return limit, panels


def compute():
    """Each panel contains PC1, PC2, PC3 and the color group."""
    return {
        name: row(folder, MATCH[name])
        for name, folder in (("cnn", CNN), ("vit", VIT), ("gpt", WIKI))
    }


if __name__ == "__main__":
    for name, (_, panels) in compute().items():
        for level, points in panels.items():
            print(name, level, len(points), "directions")
