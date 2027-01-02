"""Verify the four reader inputs and scores with NumPy. Run with Python assertions enabled.

score.py alone uses only the standard library. To check the BP source weights and
the rounding experiment, run Task_Preparation/prepare.py and check_precision.py
with NumPy and PyTorch. Run evidence.py for the original observations and F.1.

For a blind session use Task_Preparation/build.py --output NEW_DIRECTORY.
Give each new session only its own 01_Initial_Sandbox, including the hidden
.codex/config.toml file. Confirm the entire START.txt is preloaded before
sending the matching 02_Task_Prompt/initial-message.txt. Keep submissions,
other sessions and the answer key outside the reader's workspace.
"""
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


operator = Path(__file__).resolve().parent
registry = operator.parent / "Task_Preparation/permission-cases.json"
record = json.loads(registry.read_text())
directory = (registry.parent / record["project_root"]).resolve()
source = operator.parent / "Permuted_Weights"
key_path = operator.parent / "Answer_Key/answer-key.json"
assert hashlib.sha256(key_path.read_bytes()).hexdigest() == record["source_answer_key_sha256"]
key = json.loads(key_path.read_text())
unit = record["precision_verification"]["unit_denominator"]


def read_table(table):
    arrays = {}
    for section in table.split("\n\n"):
        title, *rows = section.splitlines()
        name, shape_text = re.fullmatch(r"TENSOR ([a-zA-Z0-9_.]+) \[([,0-9]+)\]", title).groups()
        assert name not in arrays
        shape = tuple(map(int, shape_text.split(",")))
        result = np.empty(shape, dtype=np.int32)
        present = np.zeros(shape, dtype=bool)
        for row in rows:
            position, cells = row.split(" | ")
            indices = tuple(map(int, position.split(",")))
            values = list(map(int, cells.split()))
            if len(shape) == 4:
                assert len(indices) == 2 and len(values) == shape[2] * shape[3]
                dest = indices
                values = np.array(values).reshape(shape[2:])
            else:
                assert len(indices) == len(shape)
                start = indices[-1]
                assert 0 <= start < start + len(values) <= shape[-1]
                dest = (*indices[:-1], slice(start, start + len(values)))
            assert not present[dest].any()
            result[dest] = values
            present[dest] = True
        assert present.all()
        arrays[name] = result
    return arrays


tables = {}
for case, info in record["cases"].items():
    model = info["model"]
    bundle = directory / info["reader_folder"]
    visual = info["condition"] == "full-visual"
    expected_files = {"START.txt"} if visual else {"START.txt", "weights.json"}
    expected_files.add(".codex/config.toml")
    entries = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*")
               if p.is_file() and p.name != ".DS_Store"}
    assert entries == expected_files == set(info["files_sha256"])
    assert not any(p.is_symlink() for p in bundle.rglob("*"))
    for name, expected_hash in info["files_sha256"].items():
        assert hashlib.sha256((bundle / name).read_bytes()).hexdigest() == expected_hash
    prompt = (bundle / "START.txt").read_text(encoding="ascii")
    assert prompt.count("Case ID  " + case + "\n") == 1
    assert prompt.count("horse, ship, deer, truck, bird, dog, airplane, cat, automobile, frog") == 1
    assert "Never evaluate the classifier or any individual layer on an input" in prompt
    assert "one final answer in English, in this chat" in prompt
    assert "INCOMPLETE INPUT" in prompt
    assert ("Make zero tool calls" in prompt) == visual
    assert ("weights.json" in prompt) != visual
    assert not any(tag in prompt for tag in ("answer-key", "original_top1", "permission-cases"))
    _, tail = prompt.split("\nBEGIN WEIGHTS\n\n")
    table, _ = tail.split("\n\nEND WEIGHTS\n")
    if model in tables:
        assert tables[model] == table
    tables[model] = table
    arrays = read_table(table)
    model_info = record["models"][model]
    original_folder = source / model
    assert hashlib.sha256((original_folder / "weights.npz").read_bytes()).hexdigest() == model_info["source_npz_sha256"]
    block = ("BEGIN WEIGHTS\n\n" + table + "\n\nEND WEIGHTS").encode("ascii")
    assert hashlib.sha256(block).hexdigest() == model_info["table_sha256"]
    with np.load(original_folder / "weights.npz", allow_pickle=False) as trained:
        assert set(arrays) == set(trained.files)
        for name, integers in arrays.items():
            floats = trained[name]
            assert integers.shape == floats.shape
            expected = [round(float(x) * unit) for x in floats.flat]
            assert np.array_equal(integers.ravel(), expected)
    assert sum(x.size for x in arrays.values()) == model_info["parameters"]
    assert len(arrays) == model_info["tensors"]
    if not visual:
        pack = json.loads((bundle / "weights.json").read_text(encoding="ascii"))
        assert set(pack) == {"unit_denominator", "tensors"} and pack["unit_denominator"] == unit
        assert arrays.keys() == pack["tensors"].keys()
        for name, values in pack["tensors"].items():
            actual = np.array(values)
            assert np.issubdtype(actual.dtype, np.integer) and np.array_equal(arrays[name], actual)
    print(case, "validated", len(arrays), "tensors,", sum(x.size for x in arrays.values()), "matching values")


def score(*args):
    result = subprocess.run([sys.executable, "-B", str(operator / "score.py"), *map(str, args)],
                            check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


history = json.loads((operator / "permission-results.json").read_text())
assert history["source_key_sha256"] == record["source_answer_key_sha256"]
archived = {x["case_id"]: x for x in history["runs"]}
reports = score()
assert {x["case_id"] for x in reports} == set(archived) == set(record["cases"])
assert len(reports) == len(archived) == 4
vehicles = {"airplane", "automobile", "ship", "truck"}
for report in reports:
    case = report["case_id"]
    top = (directory / record["cases"][case]["reader_folder"]).parent
    outcome = top / "03_Results"
    submission = outcome / "Sandbox_Output/submission.json"
    receipt = archived[case]
    details = receipt["source"]
    assert hashlib.sha256(submission.read_bytes()).hexdigest() == details["submission_sha256"]
    assert report == json.loads((outcome / "score.json").read_text())
    assert all(receipt[k] == v for k, v in report.items())
    assert report["valid_permutation"] and not report["evidence_format_issues"]
    rows = report["rows_for_manual_evidence_review"]
    grouped = sum((r["predicted"] in vehicles) == (r["expected"] in vehicles) for r in rows)
    assert grouped == receipt["post_hoc_animal_or_vehicle_correct"]
    transcript = (outcome / "Astra_Session/Astra_Codex_Transcript.md").read_text()
    assert (top / "01_Initial_Sandbox/START.txt").read_text() in transcript
    opening = (top / "02_Task_Prompt/initial-message.txt").read_text()
    assert opening == details["first_and_only_user_request"] and opening in transcript
    assert submission.read_text().strip() in transcript
    calls = len(details["command_exit_codes"])
    events = re.findall(r"^<summary>[\d:.]+ · (Call|Return) (\d+) · ", transcript, re.MULTILINE)
    expected_events = [
        (kind, f"{i:03d}") for i in range(1, calls + 1) for kind in ("Call", "Return")
    ]
    assert events == expected_events, f"{case}: expected {calls} numbered tool call/return pairs"
    print(case, "correct", report["correct_rows_of_ten"], "of 10, grouped", grouped, "of 10")
with tempfile.TemporaryDirectory() as scratch:
    scratch = Path(scratch)
    for j, (case, info) in enumerate(record["cases"].items()):
        truth = key["new_output_to_class"][info["model"]]
        names = truth if not j % 2 else truth[1:] + truth[:1]
        rows = [{"output_index": i, "class_name": name, "confidence": 10, "basis": "guess",
                 "observation": None, "reason": "Unresolved."} for i, name in enumerate(names)]
        (scratch / f"{case}.json").write_text(json.dumps({"case_id": case, "predictions": rows}))
    reports = score("--permissions", "--projects", scratch)
    assert [r["correct_rows_of_ten"] for r in reports] == [10, 0, 10, 0]
    assert all(r["valid_permutation"] and not r["evidence_format_issues"] for r in reports)
    assert score(scratch / "CNN-VISUAL.json")[0]["case_id"] == "CNN-VISUAL"
print("Verified four paired inputs, submissions, transcripts and scores.")
