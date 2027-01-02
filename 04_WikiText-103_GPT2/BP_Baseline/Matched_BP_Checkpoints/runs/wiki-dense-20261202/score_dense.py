"""Measure every consecutive export on full validation and select one-step brackets."""
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

out = Path(__file__).resolve().parent
package = out.parents[1]
sys.path[:0] = [str(package / "wikitext"), str(package)]
from match import candidates, score_once, write_json
from replay import WIKI, WIKI_ARCHIVE, WIKI_ASSETS, WIKI_BODIES, WIKI_ROOT, digest, read, verify
from score import evaluate

plan = read(out / "plan.json")
train = out / "train"
protocol = plan["validation_protocol"]
config = read(train / "config.json")
previous = package / "runs/wiki"
original = WIKI_ROOT / WIKI_ARCHIVE
frozen = WIKI_ROOT / WIKI_ASSETS / "frozen"
tokens = (train / config["validation_tokens"]).resolve()
assert (out / "train.exit").read_text().strip() == "0"
assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == 1 and int(os.environ["OMP_NUM_THREADS"]) == plan["omp_num_threads"]
previous_config = read(previous / "train/config.json")
for field in ("assets", "validation_tokens"):
    previous_config[field] = str((previous / "train" / previous_config[field]).resolve())
    config[field] = str((train / config[field]).resolve())
assert config == previous_config
assert torch.__version__ == config["torch_version"] == protocol["torch_version"]
assert np.__version__ == config["numpy_version"] and torch.version.cuda == config["cuda_build"]
assert config["steps"] == plan["schedule_updates"] and config["seed"] == plan["block_seed"]
assert config["validation_targets"] == protocol["targets"] == 251047
assert config["eval_context"] == protocol["context"] and config["eval_stride"] == protocol["stride"]
verify(tokens, protocol["tokens_sha256"])
verify(WIKI / "score.py", protocol["evaluator_sha256"])
verify(WIKI / "inference.py", protocol["inference_sha256"])
for name in ("wte.npy", "wpe.npy"):
    verify(frozen / name, config["input_sha256"]["frozen/" + name])
window_by_name = plan["windows_inclusive"]
steps = plan["saved_steps"]
assert steps == [s for lo, hi in window_by_name.values() for s in range(lo, hi+1)]
files = candidates(out, steps, "f32")
assert set(files.values()) == set(train.glob("step_*.f32"))
assert all(path.stat().st_size == config["trainable_parameters"] * 4 for path in files.values())


def train_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()
            if line.startswith('{"step":') and '"batch_nll"' in line]


native = {row["step"]: row for row in train_rows(original.with_suffix(".log"))}
observed = train_rows(out/"train.log")
assert [row["step"] for row in observed] == [1, *range(25, max(steps)+1, 25)]
assert observed[0] == native[1]
for row in observed:
    assert all(row[key] == native[row["step"]][key] for key in ("steps", "lr", "targets"))
anchors = {}
for step in (1, 250):
    val = Path("validation") / f"step-{step:06d}.json"
    old, new = read(original/val), read(train/val)
    assert old["token_sha256"] == new["token_sha256"] == protocol["tokens_sha256"]
    assert old["scored_tokens"] == new["scored_tokens"] == protocol["targets"]
    anchors[str(step)] = dict(archive=old, dense=new, identical_body=old["body_sha256"] == new["body_sha256"])


def full_validation(body):
    value = evaluate(body, frozen, tokens, device="cuda:0", batch_size=config["eval_batch"])
    return value["ppl"], math.log(value["ppl"]), value["scored_tokens"]


def row_for(step, written, score):
    model_path = (out / "scores" / score["checkpoint"]).resolve()
    assert model_path == files[step] and score["protocol"] == written["protocol"] == protocol
    assert score["targets"] == written["targets"] == protocol["targets"]
    delta = score["ppl"] - written["ppl"]
    return dict(step=step, checkpoint=str(model_path), checkpoint_in_run=model_path.relative_to(out).as_posix(),
                model_sha256=score["model_sha256"], ppl=score["ppl"], delta_ppl=delta,
                relative_ppl_gap_pct=100 * delta / written["ppl"])


def choose_pair(rows):
    crosses = []
    for first, second in zip(rows, rows[1:]):
        assert first["step"] + 1 == second["step"]
        if first["delta_ppl"] * second["delta_ppl"] < 0:
            crosses.append((first, second))
    if not crosses:
        raise RuntimeError(f"No consecutive strict bracket in steps {rows[0]['step']} to {rows[-1]['step']}; inspect full score receipts.")

    def gap_key(pair):
        first, second = pair
        a, b = abs(first["relative_ppl_gap_pct"]), abs(second["relative_ppl_gap_pct"])
        return max(a,b), a+b, first["step"]

    return min(crosses, key=gap_key), [[a["step"], b["step"]] for a, b in crosses]


written_models = {}
for name, (relative_path, expected_sha) in WIKI_BODIES.items():
    path = WIKI_ROOT / relative_path
    verify(path, expected_sha)
    written_models[name] = score_once(out, name, path, expected_sha, protocol, full_validation)

scores = {}
for index, (step, path) in enumerate(files.items(), 1):
    scores[step] = score_once(out, path.stem, path, digest(path), protocol, full_validation)
    if index % 10 == 0 or index == len(files):
        print(f"Full-validation scores: {index}/{len(files)} post-update checkpoints", flush=True)

pairs = {}
old_matches = read(previous/"matches.json")["matches"]
for name, (lo, hi) in window_by_name.items():
    written = written_models[name]
    old_written = old_matches[name]["written"]
    assert old_written["model_sha256"] == written["model_sha256"] and old_written["protocol"] == protocol
    rows = [row_for(s, written, scores[s]) for s in range(lo, hi+1)]
    (first, second), all_crossings = choose_pair(rows)
    nearest = min(rows, key=lambda r: (abs(r["delta_ppl"]), r["step"]))
    pairs[name] = dict(written=written, prior_written_val_ppl=old_written["ppl"], window_inclusive=[lo, hi],
                       earlier_checkpoint=first, later_checkpoint=second,
                       nearest_single_checkpoint=nearest, adjacent_crossing_steps=all_crossings, candidates=rows)
    print(f"{name}: steps {first['step']}/{second['step']}, PPL {first['ppl']:.6f}/{second['ppl']:.6f}, "
          f"written {written['ppl']:.6f}, nearest single step {nearest['step']}", flush=True)

write_json(out/"selection.json", dict(source_run=str(out), one_continuous_trajectory=True, seed=config["seed"],
           completed_updates=max(steps), original_lr_schedule_updates=config["steps"], scored_post_update_snapshots=len(files),
           score_protocol=protocol, pairing_rule=plan["pairing_rule"], nearest_single_rule=plan["checkpoint_nearest_rule"],
           validation_anchors=anchors, plan_sha256=digest(out/"plan.json"), pairs=pairs))
