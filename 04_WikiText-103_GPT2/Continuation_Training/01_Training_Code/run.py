"""Run the Table 9 continuation settings with an archived writer body.

Examples:
  python run.py full IV --print-config
  python run.py full V --output /path/to/new-run
  python run.py donor IV --output bp101
  python run.py resumed IV --bp-checkpoint bp101/latest.pt --print-config
  python run.py resumed IV --bp-checkpoint bp101/latest.pt --output continued-iv

The donor command reruns a BP prefix with seed 3407 on a single GPU.
It saves latest.pt at the recorded step. Check the new validation PPL before
interpreting it as a match. This is a new run and can differ numerically.

The original AdamW checkpoints at steps 101 (IV) and 298 (V) are missing.
An explicitly supplied replay checkpoint must match the step, training recipe,
and optimizer schema. Its digest can differ from that of the original run.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("full", "resumed", "donor"))
    parser.add_argument("level", choices=("IV", "V"))
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--print-config", action="store_true", help="Validate inputs on CPU without training")
    actions.add_argument("--output", type=Path, help="Train on one CUDA device in a new directory")
    parser.add_argument("--bp-checkpoint", type=Path, help="Full BP state for resumed training")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output directory.")
    group = "03_Full_BP" if args.mode == "full" else "04_Resumed_BP"
    folder = ROOT / group / ("Lv_" + args.level)
    job = json.loads((folder / "run.json").read_bytes())
    config = (folder / job["configuration"]).resolve()
    launch = json.loads(config.read_bytes())
    run = launch["runs"][job["job"]]
    common = launch["verified_common_configuration"]
    body = (folder / job["written_body"]).resolve()
    script = (folder / job["script"]).resolve()
    if body != (config.parent / run["written_body"]).resolve() or digest(body) != run["writer_sha256"]:
        parser.error("Writer weights differ from the launch record.")
    if script != (config.parent / run["training_script"]).resolve():
        parser.error("Training script differs from the launch record.")
    cmd = [sys.executable, "-B", str(script), "--written-body", str(body),
           "--seed", str(common["seed"]), "--batch", str(common["batch_per_rank"]),
           "--grad-accum", str(common["gradient_accumulation"]), "--lr", str(common["peak_lr"]),
           "--context", str(common["context"]), "--epochs", "4"]
    if args.mode == "donor":
        if args.bp_checkpoint:
            parser.error("BP prefix replay starts from the baseline seed.")
        step = str(run["matched_step"])
        cmd[2:5] = [str(ROOT.parent / "BP_Baseline/Matched_BP_Checkpoints/wikitext/train_bp.py"),
                    "--replay-steps", step, "--save-every", step]
    elif args.mode == "resumed":
        step = run["matched_step"]
        donor = args.bp_checkpoint or (folder / job["bp_checkpoint"]).resolve()
        if not donor.is_file() or donor.suffix == ".f32":
            parser.error(f"Step {step} requires a full BP checkpoint including AdamW state. "
                         "The original is unavailable. Supply --bp-checkpoint for a compatible replay.")
        if digest(donor) != run["optimizer_donor"]["checkpoint_sha256"]:
            if not args.bp_checkpoint:
                parser.error("Checkpoint differs from the recorded one. Use --bp-checkpoint for a replay.")
            print("Using a replay checkpoint with a different SHA-256 from the original.", file=sys.stderr)
        cmd += ["--matched-step", str(step), "--bp-checkpoint", str(donor)]
    elif args.bp_checkpoint:
        parser.error("Full BP initializes a fresh optimizer.")
    if args.print_config:
        cmd += ["--print-config", "--world-size", str(common["world_size"]), "--output", os.devnull]
    else:
        if int(os.environ.get("WORLD_SIZE", "1")) != common["world_size"]:
            parser.error("The archived run uses one device.")
        cmd += ["--output", str(args.output.resolve())]
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()

