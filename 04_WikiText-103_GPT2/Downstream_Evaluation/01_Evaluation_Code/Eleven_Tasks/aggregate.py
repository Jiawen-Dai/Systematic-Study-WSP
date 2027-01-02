"""Recalculate all predictions and paired comparisons from the stored candidate scores."""
import gzip
import json
from pathlib import Path

import numpy as np

import sys

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE.parents[1] / "02_Data_Preparation/Eleven_Tasks"))
from prepare import MODELS, RUN, checked, digest, read, save

REPLICATES = 20000
SEED = 20261202
GROUPS = {"R20": ["BP100", "BP101"], "R8": ["BP298", "BP299"]}
ORDER = ["lambada_openai", "cbt_ne", "blimp", "hellaswag", "piqa", "winogrande",
         "commonsense_qa", "arc_easy", "arc_challenge", "openbookqa", "sciq"]


def paired(written, bp, blocks, rng):
    delta = written.astype(int) - bp.astype(int)
    counts = np.bincount(delta + 1, minlength=3)
    if blocks is None:
        draws = rng.multinomial(len(delta), counts / len(delta), size=REPLICATES)
        boot = (draws[:, 2] - draws[:, 0]) / len(delta)
    else:
        _, inv, sizes = np.unique(blocks, return_inverse=True, return_counts=True)
        assert len(sizes) == 67 and np.all(sizes == 1000)
        means = np.bincount(inv, weights=delta) / sizes
        draw = rng.integers(len(sizes), size=(REPLICATES, len(sizes)))
        boot = means[draw].mean(axis=1)
    return dict(difference_pp=float(delta.mean()*100),
                percentile_95_ci_pp=(np.quantile(boot, [0.025, 0.975])*100).tolist(),
                written_only_correct=int(counts[2]), bp_only_correct=int(counts[0]),
                both_correct=int((written & bp).sum()), both_incorrect=int((~written & ~bp).sum()))


def verify_preds(task, arr, norm, offsets):
    n = len(arr["gold"])
    assert len(arr["ll"]) == offsets[-1] and np.isfinite(arr["ll"]).all()
    if task == "lambada_openai":
        assert np.all(np.diff(offsets) == 1) and np.all(arr["pred"] == np.where(arr["greedy"], 0, -1))
        assert np.array_equal(arr["pred"], arr["pred_norm"])
        return
    if task == "blimp":
        good_bad = arr["ll"].reshape(n, 2)
        assert np.all(arr["gold"] == 0) and np.all(arr["pred"] == (good_bad[:, 0] <= good_bad[:, 1]))
        assert np.array_equal(arr["pred"], arr["pred_norm"])
        return
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        scores = arr["ll"][start:end]
        assert arr["pred"][i] == np.argmax(scores)
        assert arr["pred_norm"][i] == np.argmax(scores / norm[start:end])


def main():
    protocol = read(RUN / "protocol.json")
    allocation = read(RUN / "allocation.json")
    assert set(protocol["tasks"]) == set(ORDER)
    assert set(read(RUN / "exits.json").items()) == {(m, 0) for m in MODELS}
    assert len({c["uuid"] for c, _ in allocation["assignments"]}) <= 6
    proc_hash = digest(RUN / "protocol.json")
    scorer_hash = digest(CODE / "evaluate.py")
    assert allocation["protocol_sha256"] == proc_hash and allocation["scorer_sha256"] == scorer_hash
    runs = {m: read(RUN / "scores" / m / "complete.json") for m in MODELS}
    for m, run in runs.items():
        assert run["name"] == m and set(run["tasks"]) == set(ORDER)
        assert run["provenance"] == dict(model_sha256=protocol["models"][m]["sha256"],
                                         protocol_sha256=proc_hash, scorer_sha256=scorer_hash)
        assert run["validation_anchor"]["scored_tokens"] == 251047
    task_results, comparisons = {}, {}
    rng = np.random.default_rng(SEED)
    target = RUN / "per_example.jsonl.gz"
    pending = target.with_suffix(".partial.gz")
    with gzip.open(pending, "wt", encoding="utf-8", compresslevel=3) as out:
        for task in ORDER:
            spec = protocol["tasks"][task]
            meta = RUN / "inputs" / f"{task}.jsonl.gz"
            checked(meta, spec["ids_sha256"])
            with gzip.open(meta, "rt", encoding="utf-8") as stream:
                ids = [json.loads(line) for line in stream]
            assert len(set((i[0],i[1]) for i in ids)) == len(ids) == spec["n"]
            p = RUN / "inputs" / f"{task}.npz"
            checked(p, spec["bundle_sha256"])
            with np.load(p, allow_pickle=False) as inp:
                offsets, gold, norm = (inp[x] for x in ("offsets", "gold", "norm"))
            correct, candidates, raw_pred, norm_pred, by_model = {}, {}, {}, {}, {}
            for m in MODELS:
                receipt = runs[m]["tasks"][task]
                assert receipt["provenance"] == runs[m]["provenance"] and receipt["input_sha256"] == spec["bundle_sha256"]
                arr_path = RUN / "scores" / m / f"{task}.npz"
                checked(arr_path, receipt["results_sha256"])
                with np.load(arr_path, allow_pickle=False) as zipped:
                    arr = {k: zipped[k] for k in zipped.files}
                assert np.array_equal(arr["gold"], gold) and np.array_equal(arr["offsets"], offsets)
                verify_preds(task, arr, norm, offsets)
                raw_pred[m], norm_pred[m], candidates[m] = arr["pred"], arr["pred_norm"], arr["ll"]
                metric = spec["primary_metric"]
                correct[m] = (norm_pred[m] if metric == "acc_norm" else raw_pred[m]) == gold
                assert correct[m].mean() == receipt["score"] == receipt["metrics"][metric]
                by_model[m] = dict(correct=int(correct[m].sum()), accuracy_pct=100*receipt["score"],
                                   all_metrics=receipt["metrics"], raw_top_ties=receipt["raw_top_ties"])
            blocks = [i[0] for i in ids] if task == "blimp" else None
            comparisons[task] = {w:{b: paired(correct[w], correct[b], blocks, rng) for b in bps}
                                 for w,bps in GROUPS.items()}
            task_results[task] = dict(split=spec["split"], n=len(gold), primary_metric=metric, models=by_model)
            for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
                file, source_row, doc = ids[i]
                item = dict(task=task, row=i, source_file=file, source_row=source_row, document_id=doc,
                            gold=int(gold[i]), normalization_lengths=norm[start:end].tolist(),
                            pred=[int(raw_pred[m][i]) for m in MODELS], pred_norm=[int(norm_pred[m][i]) for m in MODELS],
                            log_likelihood=[candidates[m][start:end].tolist() for m in MODELS])
                out.write(json.dumps(item, ensure_ascii=False, separators=(",",":"), allow_nan=False)+"\n")
            print("Verified all six models:", task, len(gold), flush=True)
    pending.replace(target)
    assert sum(r["n"] for r in task_results.values()) == 93569
    save(RUN / "paired.json", dict(direction="written minus BP, percentage points",
         interval="95% paired percentile bootstrap, 20,000 replicates. Resample examples, except BLiMP resampled by its 67 1,000-pair paradigms. Intervals are per comparison.",
         seed=SEED, replicates=REPLICATES, tasks=comparisons))
    save(RUN / "results.json", dict(models=MODELS, tasks=task_results, model_task_results=len(MODELS)*len(ORDER),
         examples_per_model=93569, total_example_predictions=93569*len(MODELS), fewshot=0,
         vocabulary_projection_rows=512,
         primary_model_groups=GROUPS, model_sha256={m:protocol["models"][m]["sha256"] for m in MODELS},
         validation_anchors={m:runs[m]["validation_anchor"] for m in MODELS},
         gpu_peak_reserved_bytes={m:runs[m]["peak_reserved_bytes"] for m in MODELS},
         per_example_model_order=MODELS,
         sample_format="Model arrays follow the declared order. Candidate indices are zero-based. LAMBADA pred=0 means exact greedy word match and -1 means incorrect. BLiMP ties score incorrect.",
         per_example_sha256=digest(target), paired_sha256=digest(RUN / "paired.json"), protocol_sha256=proc_hash,
         scorer_sha256=scorer_hash))


if __name__ == "__main__":
    main()
