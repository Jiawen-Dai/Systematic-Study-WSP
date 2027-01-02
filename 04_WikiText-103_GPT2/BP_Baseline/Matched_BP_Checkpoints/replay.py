"""Prepare, run, or score a short prefix of the archived WikiText BP experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


HERE = Path(__file__).resolve().parent
_ROOT = HERE.parents[2]
WIKI = _ROOT / "04_WikiText-103_GPT2/BP_Baseline/Matched_BP_Checkpoints/wikitext"
WIKI_ROOT = _ROOT
WIKI_ARCHIVE = Path("04_WikiText-103_GPT2/BP_Baseline/Original_Training/wiki-bp-gpu3-4ep-s3407")
WIKI_ASSETS = Path("04_WikiText-103_GPT2/Frozen_Embeddings_and_Data/v2")

WIKI_GROUPS = {
    "Lv-IV-R20": sorted(set(range(85, 131, 5)) | set(range(103, 112))),
    "Lv-V-R8": sorted(set(range(265, 356, 5)) | set(range(304, 313))),
}
WIKI_STEPS = sorted(set().union(*WIKI_GROUPS.values()))
WIKI_BODIES = {
    "Lv-IV-R20": ("04_WikiText-103_GPT2/Lv_IV_View_and_Feedback/03_Results/Final_Weights/body.f32",
                  "9286fd29991c97f222d84b0648182e7d35db5fb512bd5033aab82486fcec1783"),
    "Lv-V-R8": ("04_WikiText-103_GPT2/Lv_V_Open_Computation/03_Results/Final_Weights/body.f32",
                "791f788dd0ffd615c543cbfb4e1851c35f0ff5ab25fd68fe82b5283b9f5a2042"),
}
WIKI_VAL_SHA = "0df34284d53d07797b538755c0124374e94b82ed6a3002a514bbee2f0acb2f4a"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Checksum differs from the archive: {path}")


def wiki_arguments(base, train_dir):
    return ["--output", str(train_dir), "--assets", str(base / WIKI_ASSETS),
            "--validation-tokens", str(WIKI / "validation.tokens.npy"), "--epochs", "4",
            "--batch", "8", "--grad-accum", "8", "--seed", "3407",
            "--replay-steps", *map(str, WIKI_STEPS)]


def check(experiment, base, train_dir):
    if experiment == "wiki":
        argv = wiki_arguments(base, train_dir)
        raw = subprocess.check_output([sys.executable, "-B", str(WIKI / "train_bp.py"), *argv,
                                       "--print-config", "--world-size", "1"], text=True)
        actual = json.loads(raw)
        archived = read(base / WIKI_ARCHIVE / "config.json")
        runtime = {k: {"archive": archived[k], "current": actual[k]}
                   for k in ("torch_version", "numpy_version", "cuda_build")}
        for key in ("assets", "validation_tokens", "torch_version", "numpy_version", "cuda_build"):
            archived.pop(key)
            actual.pop(key)
        if actual != archived:
            raise ValueError(f"WikiText training configuration differs: "
                             f"{[k for k in set(actual) | set(archived) if actual.get(k) != archived.get(k)]}")
        for path, sha in WIKI_BODIES.values():
            verify(base / path, sha)
        return {"save_steps": WIKI_GROUPS, "stop_step": max(WIKI_STEPS), "lr_schedule_updates": 7308,
                "world_size": 1, "validation_targets": 251047, "runtime": runtime}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["wiki"])
    parser.add_argument("action", choices=["check", "train", "match"], default="check", nargs="?")
    parser.add_argument("--name", help="New run name under this copy's runs/ directory")
    parser.add_argument("--archive-root", type=Path, help="Root containing the original data and run")
    args = parser.parse_args()
    base = (args.archive_root or WIKI_ROOT).resolve()
    name = args.name or args.experiment
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        parser.error("--name must be a single directory name")
    code = WIKI
    sys.path.insert(0, str(code))
    run_dir = HERE / "runs" / name
    train_dir = run_dir / "train"
    plan = check(args.experiment, base, train_dir)
    print(json.dumps(plan, indent=2), flush=True)
    if args.action == "check":
        return
    if args.action == "match":
        from match import match_wiki
        match_wiki(base, run_dir)
        return
    env = dict(os.environ, OMP_NUM_THREADS="1")
    if int(env.get("WORLD_SIZE", "1")) != 1 or int(env.get("RANK", "0")) != 0:
        parser.error("Start the WikiText replay as one process")
    cmd = [sys.executable, str(code / "train_bp.py"), *wiki_arguments(base, train_dir)]
    run_dir.mkdir(parents=True, exist_ok=False)
    subprocess.run(cmd, env=env, cwd=code, check=True)


if __name__ == "__main__":
    main()
