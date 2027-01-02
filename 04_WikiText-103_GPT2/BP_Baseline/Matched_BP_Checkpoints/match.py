"""Compare immutable post-update candidates on the written model's validation data."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

from replay import (WIKI, WIKI_ARCHIVE,
                    WIKI_ASSETS, WIKI_BODIES, WIKI_GROUPS, WIKI_STEPS, WIKI_VAL_SHA,
                    digest, read)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def candidates(run_dir, steps, suffix):
    files = {s: run_dir / "train" / f"step_{s:06d}.{suffix}" for s in steps}
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete replay. Missing {len(missing)} candidates, first: {missing[0]}")
    return files


def score_once(run_dir, label, path, model_sha, protocol, run_scorer):
    cache = run_dir / "scores" / f"{label}.json"
    identity = dict(model_sha256=model_sha, protocol=protocol)
    if cache.is_file():
        prior = read(cache)
        if all(prior.get(k) == v for k, v in identity.items()):
            return prior
    ppl, nll, count = run_scorer(path)
    if (ppl is None or nll is None or not math.isfinite(nll) or not math.isfinite(ppl)
            or ppl <= 0 or count != protocol["targets"] or abs(math.log(ppl) - nll) > 1e-8):
        raise ValueError(f"Invalid score for {path} on {protocol}")
    result = dict(**identity, checkpoint=str(path), ppl=ppl, mean_nll=nll, targets=count)
    write_json(cache, result)
    return result


def ranking(scores, target):
    rows = [dict(step=step, checkpoint=s["checkpoint"], model_sha256=s["model_sha256"], ppl=s["ppl"],
                 delta_nll=s["mean_nll"] - target["mean_nll"],
                 relative_ppl_gap_pct=100 * (s["ppl"] / target["ppl"] - 1))
            for step, s in scores.items()]
    rows.sort(key=lambda r: (abs(r["delta_nll"]), r["step"]))
    return dict(written=target, closest=rows[0], ranked=rows,
                bracketed=min(r["delta_nll"] for r in rows) <= 0 <= max(r["delta_nll"] for r in rows))


def finalists(ranked):
    steps = {r["step"] for r in ranked[:2]}
    for sign in (-1, 1):
        nearest = next((r for r in ranked if sign * r["delta_nll"] >= 0), None)
        if nearest:
            steps.add(nearest["step"])
    return sorted(steps)


def publish(run_dir, matches, **details):
    path = run_dir / "matches.json"
    write_json(path, dict(matches=matches, **details))
    for name, item in matches.items():
        best = item["closest"]
        print(f"{name}: step {best['step']}, BP {best['ppl']:.3f}, written {item['written']['ppl']:.3f}, "
              f"gap {best['relative_ppl_gap_pct']:+.2f}%, bracketed={item['bracketed']}")
    print(path)


def match_wiki(base, run_dir):
    import torch
    from score import evaluate
    files = candidates(run_dir, WIKI_STEPS, "f32")
    protocol = dict(split="WikiText-103 validation", tokens_sha256=WIKI_VAL_SHA, targets=251047,
                    evaluator_sha256=digest(WIKI / "score.py"), inference_sha256=digest(WIKI / "inference.py"),
                    torch_version=str(torch.__version__), precision="BF16/FP32/FP64", context=1024, stride=512)

    def score_body(path):
        r = evaluate(path, base / WIKI_ASSETS / "frozen", WIKI / "validation.tokens.npy", device="cuda:0")
        return r["ppl"], math.log(r["ppl"]), r["scored_tokens"]

    refs = {name: score_once(run_dir, name, base / path, sha, protocol, score_body)
            for name, (path, sha) in WIKI_BODIES.items()}
    scores = {s: score_once(run_dir, f"step_{s:06d}", p, digest(p), protocol, score_body) for s, p in files.items()}
    anchors = {}
    for step in (1, 250):
        val = Path("validation") / f"step-{step:06d}.json"
        old, new = read(base / WIKI_ARCHIVE / val), read(run_dir / "train" / val)
        anchors[step] = dict(same_body_sha256=old["body_sha256"] == new["body_sha256"],
                             archived_val_ppl=old["ppl"], replay_val_ppl=new["ppl"])
    publish(run_dir, {name: ranking({s: scores[s] for s in group}, refs[name])
                      for name, group in WIKI_GROUPS.items()}, archived_trajectory=anchors)
