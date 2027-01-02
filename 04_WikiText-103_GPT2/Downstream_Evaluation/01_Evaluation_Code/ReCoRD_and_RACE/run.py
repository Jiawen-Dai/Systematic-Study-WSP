"""Run a deployment smoke check or explicitly start a full six-checkpoint evaluation."""
import argparse
import csv
import fcntl
import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np

from pathlib import Path

CODE = Path(__file__).resolve().parent
PREP = CODE.parents[1] / "02_Data_Preparation/ReCoRD_and_RACE"
sys.path.insert(0, str(PREP))
from fetch import RUN, sha
from stage import MODELS, TASKS, check, read, save, verify_models

PAIRS = [(0,1), (0,2), (3,4), (3,5)]


def summarize(mode):
    proto = read(RUN / "protocol.json")
    dest = RUN / mode
    protocol_sha = sha(RUN / "protocol.json")
    worker_sha = sha(CODE / "score_models.py")
    summary = {}
    rng = np.random.default_rng(20261202)
    for task in TASKS:
        spec = proto["tasks"][task]
        expected = list(spec["smoke_rows"]) if mode=="smoke" else list(range(spec["n"]))
        metrics = ("em", "f1") if task == "record" else ("acc", "acc_norm")
        model_results, model_scores = {}, []
        ids = None
        for model in MODELS:
            folder = dest / model
            done = read(folder / "complete.json")
            assert done["provenance"]["name"] == model and done["provenance"]["mode"] == mode
            assert done["provenance"]["body_sha256"] == proto["models"][model]["sha256"]
            assert done["provenance"]["protocol_sha256"] == protocol_sha and done["provenance"]["worker_sha256"] == worker_sha
            receipt = done["tasks"][task]
            assert receipt["provenance"] == done["provenance"]
            p = folder / f"{task}.jsonl.gz"
            check(p, receipt["predictions_sha256"])
            with gzip.open(p, "rt", encoding="utf8") as src:
                rows = [json.loads(line) for line in src]
            assert len(rows) == receipt["overall"]["n"] and [r["row"] for r in rows] == expected
            assert all(int(np.argmax(r["log_likelihood"])) == r["choice_index"] for r in rows)
            keys = [(r["id"], r["article_id"], r["full_context"]) for r in rows]
            if ids is None:
                ids = keys
            assert keys == ids and len({item[0] for item in keys}) == len(rows)
            scores = np.asarray([[r[m] for m in metrics] for r in rows])
            for j, metric in enumerate(metrics):
                assert np.isclose(scores[:,j].mean(), receipt["overall"]["metrics"][metric], atol=1e-12)
            model_scores.append(scores)
            model_results[model] = dict(overall=receipt["overall"], groups=receipt["groups"])
        paired = {}
        if mode == "full":
            # Bootstrap articles together, with the same resample for all four
            # model pairs and both metrics. Questions, not articles, carry equal weight.
            _, inverse = np.unique([k[1] for k in ids], return_inverse=True)
            counts = np.bincount(inverse)
            delta = np.stack([model_scores[w] - model_scores[b] for w,b in PAIRS], axis=1)
            sums = np.zeros((len(counts), len(PAIRS), len(metrics)))
            np.add.at(sums, inverse, delta)
            draws = []
            for _ in range(80):
                ix = rng.integers(len(counts), size=(25, len(counts)))
                draws.append(sums[ix].sum(axis=1) / counts[ix].sum(axis=1)[:,None,None])
            bounds = np.quantile(np.concatenate(draws), [0.025,0.975], axis=0)*100
            for j,(written,bp) in enumerate(PAIRS):
                paired[f"{MODELS[written]}-{MODELS[bp]}"] = {
                    m:dict(difference_pp=float(100*delta[:,j,k].mean()), ci95_pp=bounds[:,j,k].tolist())
                    for k,m in enumerate(metrics)}
        summary[task] = dict(n=len(expected), models=model_results, paired=paired)
    save(dest / "summary.json", dict(mode=mode, models=MODELS, protocol_sha256=protocol_sha,
         scorer_sha256=worker_sha, tasks=summary, paired_bootstrap_article_resamples=2000 if mode=="full" else 0))


def run(mode, limit):
    if not 1 <= limit <= 6:
        raise ValueError("--max-gpus must be between 1 and 6")
    if mode == "smoke":
        limit = 1
    protocol = read(RUN / "protocol.json")
    assert verify_models()["models"] == protocol["models"]
    check(PREP / "stage.py", protocol["stage_sha256"])
    config = "--query-gpu=index,uuid,name,memory.free,utilization.gpu"
    query = subprocess.check_output(["nvidia-smi", config, "--format=csv,noheader,nounits"], text=True)
    cards = []
    for idx,uid,name,free,util in csv.reader(query.splitlines(), skipinitialspace=True):
        if "H100" in name and int(free) >= 6144:
            cards.append(dict(index=int(idx), uuid=uid, free_mib=int(free), load=int(util)))
    cards.sort(key=lambda c: (c["load"], -c["free_mib"], c["index"]))
    cards = cards[:limit]
    if not cards:
        raise RuntimeError("No H100 has the 6 GiB of free memory required by this 4 GiB worker")
    dest = RUN / mode
    dest.mkdir(exist_ok=True)
    allocation = [(c, MODELS[i::len(cards)]) for i,c in enumerate(cards)]
    save(dest/"allocation.json", dict(mode=mode, utc=datetime.now(timezone.utc).isoformat(),
         assignments=allocation, limit=limit, worker_memory_cap_gib=4))
    def worker(assignment):
        card, names = assignment
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=card["uuid"], CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        exits = {}
        for name in names:
            with (dest/(name+".log")).open("a") as out:
                status = subprocess.run([sys.executable, "-B", "-u", str(CODE / "score_models.py"), mode, name],
                                        cwd=RUN, env=env, stdout=out, stderr=subprocess.STDOUT)
            exits[name] = status.returncode
            print(f"{mode} {name} on GPU {card['index']}: exit {status.returncode}", flush=True)
        return exits
    codes = {}
    with ThreadPoolExecutor(max_workers=len(cards)) as pool:
        for group in pool.map(worker, allocation):
            codes.update(group)
    save(dest/"exits.json", codes)
    if any(codes.values()):
        raise RuntimeError(f"Inspect model logs in {dest}: {codes}")
    summarize(mode)
    print(f"Verified {len(MODELS)*len(TASKS)} {mode} entries; {dest/'summary.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "full"])
    parser.add_argument("--max-gpus", type=int, default=6)
    args = parser.parse_args()
    with (RUN/"stage.lock").open("a") as staging, (RUN/"launch.lock").open("a") as launch:
        fcntl.flock(staging, fcntl.LOCK_SH)
        fcntl.flock(launch, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.mode, args.max_gpus)
