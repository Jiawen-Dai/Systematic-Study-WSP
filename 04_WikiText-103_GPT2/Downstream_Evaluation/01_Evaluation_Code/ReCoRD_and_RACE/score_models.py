"""Score a locked checkpoint on the staged inputs. Invoked by run.py."""
import argparse
import gzip
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch


CODE = Path(__file__).resolve().parent
PREP = CODE.parents[1] / "02_Data_Preparation/ReCoRD_and_RACE"
sys.path.insert(0, str(PREP))
from fetch import RUN, sha, verify
from stage import ASSETS, MODELS, OLD_EVAL, sourcefile, PINS, TASKS, check, read, save


def record_scorer():
    path = RUN / "source/record_evaluation.py"
    verify(path, path.name)
    spec = importlib.util.spec_from_file_location("official_record_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.exact_match_score("The U.S.", "US")
    assert math.isclose(module.f1_score("The New York Times", "New York City"), 2/3)
    return module


def summary(rows, metrics):
    return dict(n=len(rows), metrics={m: float(np.mean([r[m] for r in rows])) for m in metrics}) if rows else dict(n=0, metrics={})


def score_task(model, kernel, reference, task, spec, dest, provenance):
    receipt = dest / (task + ".json")
    predictions = dest / (task + ".jsonl.gz")
    if receipt.exists():
        cached = read(receipt)
        if cached["provenance"] != provenance:
            raise ValueError(f"Existing {receipt} belongs to a different scoring configuration")
        check(predictions, cached["predictions_sha256"])
        return cached
    inp = RUN / "inputs" / (task + ".npz")
    meta = RUN / "inputs" / (task + ".jsonl.gz")
    check(inp, spec["inputs_sha256"])
    check(meta, spec["examples_sha256"])
    with np.load(inp, allow_pickle=False) as archive:
        ids, ends, starts, offsets = (archive[k] for k in ["tokens", "ends", "starts", "offsets"])
    with gzip.open(meta, "rt", encoding="utf8") as src:
        examples = [json.loads(s) for s in src]
    assert len(examples) == spec["n"] == len(offsets) - 1
    lengths = np.diff(ends) - 1
    assert ends[-1] == len(ids) and len(starts) == offsets[-1] == spec["candidates"]
    assert np.all((starts >= 1) & (starts <= lengths)) and lengths.max() <= 1024
    indices = spec["smoke_rows"] if provenance["mode"] == "smoke" else range(len(examples))
    selected = np.concatenate([np.arange(offsets[i], offsets[i+1], dtype=np.int64) for i in indices])
    ll = np.full(len(starts), np.nan)
    for j, local in enumerate(kernel.batches(lengths[selected])):
        batch = selected[local]
        values, _ = kernel.score_batch(model, ids, ends, starts, batch, False, crosscheck=(j == 0))
        ll[batch] = values
    assert np.isfinite(ll[selected]).all()
    metrics = ("em","f1") if task == "record" else ("acc","acc_norm")
    results, official_queries, official_predictions = [], [], {}
    partial = predictions.with_name(predictions.name + ".tmp")
    with partial.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=3) as out:
        for i in indices:
            ex = examples[i]
            assert ex["source_row"] == i
            options = ex["choices"]
            scores = ll[offsets[i]:offsets[i+1]]
            assert len(scores) == len(options)
            best = int(np.argmax(scores))
            result = dict(id=ex["id"], article_id=ex["article_id"], row=i, prediction=options[best],
                          choice_index=best, full_context=ex["prefix_tokens_dropped"] == 0)
            if task == "record":
                golds = ex["answers"]
                result["em"] = float(reference.metric_max_over_ground_truths(reference.exact_match_score, options[best], golds))
                result["f1"] = float(reference.metric_max_over_ground_truths(reference.f1_score, options[best], golds))
                result["preceding_word_then_gold"] = ex["preceding_word_then_gold"]
                official_queries.append(dict(id=ex["id"], answers=[{"text": a} for a in golds]))
                official_predictions[ex["id"]] = options[best]
            else:
                best_norm = int(np.argmax(scores / np.asarray([len(o) for o in options])))
                result.update(acc=float(best == ex["gold_index"]), acc_norm=float(best_norm == ex["gold_index"]),
                              normalized_choice_index=best_norm)
            out.write((json.dumps(dict(**result, log_likelihood=scores.tolist()), ensure_ascii=False,
                                  allow_nan=False, separators=(",",":")) + "\n").encode())
            results.append(result)
    overall = summary(results, metrics)
    if task == "record":
        ref, _ = reference.evaluate([{"qas":official_queries}], official_predictions)
        assert math.isclose(ref["exact_match"], 100*overall["metrics"]["em"], abs_tol=1e-8)
        assert math.isclose(ref["f1"], 100*overall["metrics"]["f1"], abs_tol=1e-8)
    partial.replace(predictions)
    by_group = {"full_context": summary([r for r in results if r["full_context"]], metrics),
                "left_truncated": summary([r for r in results if not r["full_context"]], metrics)}
    if task == "record":
        for flag, group in [(True, "preceding_word_then_gold_seen"), (False, "preceding_word_then_gold_unseen")]:
            by_group[group] = summary([r for r in results if r["preceding_word_then_gold"] == flag], metrics)
    payload = dict(task=task, primary_metrics=metrics if task=="record" else ["acc"], overall=overall,
                   groups=by_group, predictions_sha256=sha(predictions), provenance=provenance)
    save(receipt, payload)
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "full"])
    parser.add_argument("model", choices=MODELS)
    args = parser.parse_args()
    proto = read(RUN / "protocol.json")
    check(PREP / "stage.py", proto["stage_sha256"])
    for name, expected in PINS.items():
        check(sourcefile(name), expected)
    sys.path.insert(0, str(OLD_EVAL))
    import evaluate as kernel
    assert kernel.PROJECTION_ROWS == proto["projection_rows"] == 512
    assert torch.__version__ == proto["score_protocol"]["torch_version"]
    assert torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name(0)
    torch.set_num_threads(1)
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction((4 * 1024**3) / props.total_memory)
    body = (RUN / proto["models"][args.model]["path"]).resolve()
    check(body, proto["models"][args.model]["sha256"])
    model = kernel.Decoder(body, ASSETS / "frozen", "cuda:0", torch.bfloat16)
    reference = record_scorer()
    provenance = dict(mode=args.mode, name=args.model, body_sha256=proto["models"][args.model]["sha256"],
                      protocol_sha256=sha(RUN / "protocol.json"), worker_sha256=sha(Path(__file__)),
                      kernel_sha256=PINS["evaluate.py"])
    dest = RUN / args.mode / args.model
    dest.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for task in TASKS:
        outputs[task] = score_task(model, kernel, reference, task, proto["tasks"][task], dest, provenance)
        print(f"{args.mode}: {args.model} {task} {outputs[task]['overall']['n']} questions", flush=True)
    save(dest / "complete.json", dict(provenance=provenance, gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"],
         peak_reserved_bytes=torch.cuda.max_memory_reserved(), tasks=outputs))


if __name__ == "__main__":
    main()
