"""Run a single WikiText training prefix with consecutive post-update exports."""
import json
import os
from pathlib import Path
import subprocess
import sys

out = Path(__file__).resolve().parent
package = out.parents[1]
sys.path.insert(0, str(package))
from match import write_json
from replay import WIKI, WIKI_ARCHIVE, WIKI_BODIES, WIKI_ROOT, WIKI_VAL_SHA, digest, read, verify, wiki_arguments

windows = {"Lv-IV-R20": [90, 115], "Lv-V-R8": [280, 315]}
steps = [s for lo, hi in windows.values() for s in range(lo, hi+1)]
previous = package / "runs/wiki"
audit = read(previous / "reproduction.json")
config = read(previous / "train/config.json")
recipe = audit["recipe"]
assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == 1 and os.environ["CUDA_VISIBLE_DEVICES"].strip()
assert int(os.environ["OMP_NUM_THREADS"]) == recipe["omp_num_threads"]
assert [int(os.environ.get(k, default)) for k, default in (("WORLD_SIZE",1),("RANK",0),("LOCAL_RANK",0))] == [1,0,0]
verify(WIKI / "train_bp.py", recipe["replay_trainer_sha256"])
verify(WIKI_ROOT / WIKI_ARCHIVE / "config.json", recipe["archive_config_sha256"])
verify(previous / "train/config.json", recipe["replay_config_sha256"])
for name, sha in recipe["identical_source_files"].items():
    verify(WIKI / name, sha)
for path, sha in WIKI_BODIES.values():
    verify(WIKI_ROOT / path, sha)
verify(WIKI / "validation.tokens.npy", WIKI_VAL_SHA)

args = wiki_arguments(WIKI_ROOT, out / "train")
args = [*args[:args.index("--replay-steps")], "--replay-steps", *map(str, steps)]
command = [sys.executable, "-B", "-u", str(WIKI / "train_bp.py"), *args]
preview = subprocess.check_output([*command, "--print-config", "--world-size", "1"], cwd=WIKI, text=True)
for field in ("assets", "validation_tokens"):
    config[field] = str((previous / "train" / config[field]).resolve())
if json.loads(preview) != config:
    raise ValueError("The dense replay configuration differs from the audited original recipe.")
if (out / "train").exists():
    raise FileExistsError("This training output already exists.")
plan = dict(windows_inclusive=windows, saved_steps=steps, completed_updates=max(steps), training_command=command,
            trajectory="One fresh process from seed 3407 through both windows; all exports follow optimizer.step().",
            pairing_rule="Among consecutive updates on opposite sides, minimize the larger absolute relative PPL gap, then the sum of the gaps, then the earlier step.",
            checkpoint_nearest_rule="Smallest absolute validation PPL difference within the window, then earlier step.",
            gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"], omp_num_threads=recipe["omp_num_threads"], schedule_updates=config["steps"],
            original_config_sha256=recipe["archive_config_sha256"], config_sha256=digest(previous / "train/config.json"),
            trainer_sha256=digest(WIKI / "train_bp.py"), block_seed=config["seed"],
            validation_protocol=audit["validation_protocol"], historical_bitwise_reproduction_guaranteed=False)
write_json(out / "plan.json", plan)
print(f"Single trajectory, every update in {windows}, schedule {config['steps']}", flush=True)
subprocess.run(command, cwd=WIKI, check=True)
if read(out / "train/config.json") != config:
    raise ValueError("Persisted training configuration differs.")
expected = {f"step_{s:06d}.f32" for s in steps}
files = list((out / "train").glob("step_*.f32"))
assert {p.name for p in files} == expected
assert all(p.stat().st_size == 4 * config["trainable_parameters"] for p in files)
print(f"Saved all {len(files)} independent post-update bodies in one run.", flush=True)
