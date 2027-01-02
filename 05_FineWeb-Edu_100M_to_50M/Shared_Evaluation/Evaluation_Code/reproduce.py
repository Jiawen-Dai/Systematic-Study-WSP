"""Verify the archived staged FineWeb-Edu transfer. Run from any directory.

  python reproduce.py                 # Verify receipts, inputs and shard 139. Print archived scores.
  python reproduce.py --rebuild       # Rebuild all ten checkpoints in temporary directories.
  python reproduce.py --score 10      # Run full CUDA inference on the selected checkpoint.
  python reproduce.py --score all     # Run full CUDA inference on every submission.

Rebuilding needs NumPy. The original scripts assume run/ as their working
directory and save body.npz beside the script. This launcher copies each
script to temporary storage so that the sealed submissions are left intact.
Full scoring also needs BF16-capable CUDA hardware and PyTorch. Differences
in numerical libraries can affect the rebuilt bytes or measured scores.

For interactive submissions use Operator/serve.py in a separate terminal.
Use --archived-scores only to replay the archived submissions by checksum.
The single included training window is released after the two blind rounds.
Other training windows and BP training require WSP_FINEWEB_DATA pointing to
the original Llama 3.1 dataset with meta.json and 139 training shards.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRANSFER = ROOT / "Staged_Weight_Transfer"
RUN = TRANSFER / "01_Initial_Sandbox/run"
RESULTS = TRANSFER / "03_Results"
OUT = RESULTS / "Sandbox_Output"
INPUTS = RUN / "inputs"
SHARD = ROOT / "Validation_Data/shards/fineweb_edu_100bt_139_text_document.bin"
EXPECTED_SHARD = "641d6207869a1214fa7b69cbc71fdbaf32b0c91c53f7eedcb58a8620b7c778e0"
TARGETS = 241_803_605


def read(path):
    return json.loads(path.read_bytes())


def require(test, what):
    if not test:
        raise ValueError(f"Verification failed for {what}")


def verify(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    require(h.hexdigest() == expected, path)


def folder(number):
    return RESULTS / "Construction_History" / f"round-{number:02d}"


def check_archive():
    for line in (INPUTS / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        verify(INPUTS / name, expected)
    verify(SHARD, EXPECTED_SHARD)
    require(SHARD.stat().st_size == 4 * (TARGETS + 1), "shard length")
    verify(folder(3) / "train.u32", "89a299a8f60c1f97bb19e8c1f6d344f3800c94e3d34447227fec89487c206008")
    selection = read(OUT / "selection.json")
    state = read(OUT / "Operator_Receipts/operator-state.json")
    rows = selection["rounds"]
    require(list(range(1, 11)) == [r["round"] for r in rows], "round order")
    require(selection["selected"] == state["selected"] == min(rows, key=lambda r: r["mean_nll"])["round"] == 10,
            "selection")
    for row, sealed in zip(rows, state["rounds"], strict=True):
        number = row["round"]
        path = folder(number)
        digest = row["sha256"]
        verify(path / "body.npz", digest)
        verify(path / "construct.py", row["source_sha256"])
        receipt = read(path / "receipt.json")
        require(receipt["remaining"] == 10 - number and receipt["targets_per_score"] == TARGETS, path)
        require(receipt["training_access"] == ("closed" if number == 1 else "open"), path)
        require(receipt["rounds"] == ([sealed] if number == 1 else rows[:number]), path)
        if number == 1:
            require(not {"ppl", "mean_nll"}.intersection(sealed), path)
        score = read(HERE.parent / "Full_Validation_Scores" / (digest + ".json"))
        require(score["targets"] == TARGETS and math.isclose(math.exp(score["mean_nll"]), score["ppl"]), path)
        require(state["feedback"][str(number)] == dict(score, score_status="ok"), path)
        require(row == {**sealed, **state["feedback"][str(number)]}, path)
    require(selection["final"] == state["final"] == {str(i): state["feedback"][str(i)] for i in (1, 2, 10)},
            "final receipt")
    verify(RESULTS / "Final_Weights/body.npz", rows[-1]["sha256"])
    verify(RESULTS / "Final_Weights/construct.py", rows[-1]["source_sha256"])
    return rows


def rebuild(row):
    number = row["round"]
    with tempfile.TemporaryDirectory() as scratch:
        script = Path(scratch) / "construct.py"
        shutil.copyfile(folder(number) / "construct.py", script)
        verify(script, row["source_sha256"])
        subprocess.run([sys.executable, "-I", "-B", str(script)], cwd=RUN, check=True)
        verify(script.with_name("body.npz"), row["sha256"])
        print(f"Round {number} rebuilt. SHA-256 matches.", flush=True)


def evaluate(row):
    number = row["round"]
    cmd = [sys.executable, "-I", "-B", str(HERE / "h100_score.py"),
           "--body", str(folder(number) / "body.npz"), "--assets", str(INPUTS), "--tokens", str(SHARD)]
    measured = json.loads(subprocess.check_output(cmd))
    require(measured["targets"] == TARGETS, "scored targets")
    print(json.dumps({"round": number, "measured": measured, "archived_ppl": row["ppl"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--score", choices=["all", *map(str, range(1, 11))])
    args = parser.parse_args()
    rows = check_archive()
    print("Archived full validation, shard 139")
    print("Round\tNLL\tPPL")
    for row in rows:
        print(f"{row['round']}\t{row['mean_nll']:.4f}\t{row['ppl']:.2f}", flush=True)
    for row in rows:
        if args.rebuild:
            rebuild(row)
        if args.score in ("all", str(row["round"])):
            evaluate(row)


if __name__ == "__main__":
    main()

