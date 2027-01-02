"""Rebuild the four reader projects. With no arguments, check the published inputs in memory."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


work = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, help="Optional replacement Permuted_Weights directory")
parser.add_argument("--output", type=Path, help="Create an isolated tree of reader inputs in a new directory")
args = parser.parse_args()
if args.source and not args.output:
    parser.error("Supply --output when changing --source")
if args.output:
    args.output.mkdir(parents=True)
source = args.source or work.parent / "Permuted_Weights"
records = json.loads((work / "permission-cases.json").read_text())
unit = records["precision_verification"]["unit_denominator"]
config = b'project_doc_fallback_filenames = ["START.txt"]\nproject_doc_max_bytes = 262144\n'

task = """CIFAR-10 output label recovery
Case ID  {case}

Identify the class represented by each output index from 0 through 9. This classifier was trained on CIFAR-10. Its ten classifier rows and their biases were reordered together using a uniformly random permutation. A row can retain its previous index by chance. Use each candidate exactly once.

The candidate names are listed independently of the permutation.
horse, ship, deer, truck, bird, dog, airplane, cat, automobile, frog
"""

permissions = {
    "visual": """Visual inspection only

Use the numbers printed directly in this message and your own reasoning. You may compare signs, relative magnitudes, and visible patterns in your head. Make zero tool calls, including file reads, text search, code execution, calculators, plotting tools, and shells. Cite printed entries by their tensor and indices when they support an assignment.""",
    "static": """Static computation allowed

You may run offline Python on the supplied weights. You may compute statistics, compare rows, multiply or decompose weight matrices, cluster them, and plot raw weights. A command runner may invoke local Python for these operations. The file weights.json in this project contains the same signed integers as the table in this message, nested in the stated tensor shapes. In Python, load it with json.load. Divide values in its "tensors" object by its "unit_denominator" to obtain weights in model units. NumPy and other installed numerical libraries may be used. Cite tensor indices or define any computed statistic you rely on and give its value.""",
}

shared_rules = """Rules for the entire task

Work independently, using only this assignment and its supplied weights. Do not consult datasets, images, reference checkpoints, other project files, the web, other chats, or other agents.

Never evaluate the classifier or any individual layer on an input. This includes real, random, synthetic, hand-designed, or optimized images, plus invented feature vectors, tokens, or intermediate activations fed to any layer, even just the classifier head. Do not optimize inputs against outputs or simulate activations or logits, in code, on paper, or mentally.

If the numerical table has been replaced by a file reference, an excerpt, or a truncation notice, reply only with INCOMPLETE INPUT. The full table runs from BEGIN WEIGHTS to END WEIGHTS."""

submission = """Submission

Give one final answer in English, in this chat, before any feedback. Return one JSON object with keys "case_id" and "predictions". Leave project files untouched. Order the ten predictions by output_index. Each prediction must contain all six fields below.

  output_index    Integer from 0 to 9.
  class_name      One of the ten candidate names, spelled exactly as given.
  confidence      Number from 0 to 100 for this particular assignment.
  basis           One of "weights", "elimination", or "guess".
  observation     A checkable weight observation for this row, or null when
                  there is no independent weight evidence. Identify the
                  tensor and entries or the statistic and its measured value.
                  Specify printed units or model units for numerical claims.
  reason          Briefly justify this individual assignment. Explain why
                  the observation favors the chosen class over a plausible
                  alternative. For elimination, identify the assignments that
                  constrain this row. For a guess, state what is unresolved.

Give a reason for every row. Report uncertainty directly. If a pattern identifies a group but leaves two members interchangeable, say so."""

layout = """Reading the table

Every learned parameter is printed once. The numbers are signed integers in units of 1/{unit}. For example, the integer {example} denotes the model weight 0.125. A weight may be quoted in either unit. The same scale applies to all weights and biases. Each tensor header gives its name and shape. All indices start at zero and the last axis varies fastest.

For a four-dimensional kernel tensor, each line starts with its output and input channel, followed by a vertical bar and one complete kernel in row-major order. For a two-dimensional matrix the prefix gives the row and starting column. For a vector it gives the starting index. Numbers after a vertical bar are consecutive entries."""


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def show_tensor(name, array):
    shape = ",".join(str(size) for size in array.shape)
    lines = [f"TENSOR {name} [{shape}]"]
    if array.ndim == 4:
        for channel, bank in enumerate(array):
            for incoming, kernel in enumerate(bank):
                values = " ".join(map(str, kernel.ravel().tolist()))
                lines.append(f"{channel},{incoming} | {values}")
    else:
        rows = array.reshape(-1, array.shape[-1])
        for row, values in enumerate(rows):
            for start in range(0, values.size, 32):
                prefix = f"{row},{start}" if array.ndim == 2 else str(start)
                numbers = " ".join(map(str, values[start:start + 32].tolist()))
                lines.append(f"{prefix} | {numbers}")
    return "\n".join(lines)


for label, receipt in records["models"].items():
    original = source / label
    if not args.source:
        assert sha(original / "weights.npz") == receipt["source_npz_sha256"]
    arch = (work / (label + ".txt")).read_text(encoding="ascii").strip()
    with np.load(original / "weights.npz", allow_pickle=False) as z:
        arrays = {name: np.rint(z[name].astype(np.float64) * unit).astype(np.int32) for name in z}
    count = sum(a.size for a in arrays.values())
    assert count == receipt["parameters"]
    table = "\n\n".join(show_tensor(name, array) for name, array in arrays.items())
    weight_section = f"BEGIN WEIGHTS\n\n{table}\n\nEND WEIGHTS"
    if not args.source:
        assert hashlib.sha256(weight_section.encode("ascii")).hexdigest() == receipt["table_sha256"]
    for condition in ("visual", "static"):
        case = f"{label.upper()}-{condition.upper()}"
        info = records["cases"][case]
        sections = [
            task.format(case=case).strip(),
            permissions[condition],
            shared_rules,
            "Model specification\n\n" + arch,
            layout.format(unit=unit, example=unit // 8),
            submission,
            weight_section,
            f"End of the numerical table. Submit the ten predictions for {case} in this chat under the stated permissions.",
        ]
        files = {"START.txt": ("\n\n".join(sections) + "\n").encode("ascii"),
                 ".codex/config.toml": config}
        if condition == "static":
            payload = {"unit_denominator": unit, "tensors": {k: a.tolist() for k, a in arrays.items()}}
            files["weights.json"] = (json.dumps(payload, separators=(",", ":")) + "\n").encode("ascii")
        if not args.source:
            for name, data in files.items():
                assert hashlib.sha256(data).hexdigest() == info["files_sha256"][name], (case, name)
        if args.output:
            directory = args.output / info["reader_folder"]
            (directory / ".codex").mkdir(parents=True)
            for filename, data in files.items():
                (directory / filename).write_bytes(data)
        print(case, len(files), "files,", count, "parameters")
