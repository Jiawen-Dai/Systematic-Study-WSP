"""Score one frozen WIKILM decoder against the shared, checked request bundles."""
import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE.parents[1] / "02_Data_Preparation/Eleven_Tasks"))
from prepare import ASSETS, DENSE, PACKAGE, RUN, checked, digest, read, save

sys.path.insert(0, str(PACKAGE / "wikitext"))
from inference import Decoder
from score import evaluate as wiki_validation


PROJECTION_ROWS = 512


def project(features, model):
    n = features.shape[0]
    if n < PROJECTION_ROWS:
        features = F.pad(features, (0, 0, 0, PROJECTION_ROWS - n))
    return F.linear(features, model.wte)[:n].float()


def batches(lengths, rows=96, tokens=8192):
    order = np.argsort(-lengths, kind="stable")
    start = 0
    while start < len(order):
        count = min(rows, max(1, tokens // int(lengths[order[start]])))
        yield order[start:start + count]
        start += count


@torch.inference_mode()
def score_batch(model, ids, ends, starts, batch, need_greedy, crosscheck):
    seqs = [ids[ends[k]:ends[k + 1]] for k in batch]
    lengths = np.array([len(s) - 1 for s in seqs])
    width = int(max(lengths))
    inputs = np.full((len(batch), width), 50256, dtype=np.int64)
    positions, labels = [], []
    for i, (k, seq) in enumerate(zip(batch, seqs)):
        start = int(starts[k])
        inputs[i, :len(seq) - 1] = seq[:-1]
        positions.append(i * width + np.arange(start - 1, len(seq) - 1))
        labels.append(seq[start:])
    cuts = np.cumsum([0] + [len(y) for y in labels])[:-1]
    pos = torch.as_tensor(np.concatenate(positions), device="cuda")
    target = torch.as_tensor(np.concatenate(labels).astype(np.int64), device="cuda")
    h = model.hidden(torch.as_tensor(inputs, device="cuda"))
    vectors = h.reshape(-1, h.shape[-1]).index_select(0, pos)
    ll, top = [], []
    for chunk, gold in zip(vectors.split(PROJECTION_ROWS), target.split(PROJECTION_ROWS)):
        logits = project(chunk, model)
        ll.append(-F.cross_entropy(logits, gold, reduction="none"))
        if need_greedy:
            top.append(logits.argmax(-1) == gold)
    values = np.add.reduceat(torch.cat(ll).cpu().numpy().astype(np.float64), cuts)
    matches = np.logical_and.reduceat(torch.cat(top).cpu().numpy(), cuts) if need_greedy else None
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite option score")
    if crosscheck:
        # Independent causal shift and gather, using the identical BF16 GEMM shape.
        s = int(starts[batch[0]])
        direct_labels = torch.as_tensor(seqs[0][s:].astype(np.int64), device="cuda")
        direct = 0.0
        exact = True
        for offset in range(0, len(direct_labels), PROJECTION_ROWS):
            labels_slice = direct_labels[offset:offset + PROJECTION_ROWS]
            lo = s - 1 + offset
            direct_logits = project(h[0, lo:lo + len(labels_slice)].contiguous(), model)
            direct_lp = direct_logits.log_softmax(-1).gather(1, labels_slice[:, None])
            direct += direct_lp.double().sum().item()
            if need_greedy:
                exact = exact and bool((direct_logits.argmax(-1) == labels_slice).all().item())
        if abs(direct - values[0]) > 1.e-5 * len(labels[0]):
            raise RuntimeError(f"Next-token score check failed: {direct}, {values[0]}")
        if need_greedy and exact != bool(matches[0]):
            raise RuntimeError("Last-word greedy check failed")
    return values, matches


def predict(task, gold, offsets, norm, ll, greedy):
    n = len(gold)
    pred = np.zeros(n, dtype=np.int8)
    pred_norm = np.zeros_like(pred)
    ties = 0
    for i in range(n):
        start, stop = offsets[i:i+2]
        values = ll[start:stop]
        if task == "lambada_openai":
            pred[i] = 0 if greedy[start] else -1
            pred_norm[i] = pred[i]
        elif task == "blimp":
            pred[i] = 0 if values[0] > values[1] else 1
            pred_norm[i] = pred[i]
            ties += int(values[0] == values[1])
        else:
            pred[i] = values.argmax()
            pred_norm[i] = (values / norm[start:stop]).argmax()
            ties += int(np.count_nonzero(values == values.max()) > 1)
    return pred, pred_norm, ties


def task_score(model, task, spec, provenance, dest):
    start_time = time.monotonic()
    source = RUN / "inputs" / f"{task}.npz"
    checked(source, spec["bundle_sha256"])
    receipt = dest / f"{task}.json"
    result = dest / f"{task}.npz"
    if receipt.exists():
        old = read(receipt)
        if old["provenance"] != provenance or old["input_sha256"] != spec["bundle_sha256"]:
            raise ValueError(f"Stale result for {task}")
        checked(result, old["results_sha256"])
        return old
    with np.load(source, allow_pickle=False) as data:
        ids, ends, starts = (data[k] for k in ["tokens", "ends", "starts"])
        gold, offsets, norm = (data[k] for k in ["gold", "offsets", "norm"])
    request_count = len(starts)
    assert request_count == spec["candidates"] and len(gold) == spec["n"]
    lengths = np.diff(ends) - 1
    assert lengths.max() <= 1024 and np.all((starts >= 1) & (starts <= lengths))
    ll = np.full(request_count, np.nan, dtype=np.float64)
    greedy = np.zeros(request_count, dtype=bool)
    for i, batch in enumerate(batches(lengths)):
        values, matches = score_batch(model, ids, ends, starts, batch,
                                      task == "lambada_openai", crosscheck=i == 0)
        ll[batch] = values
        if matches is not None:
            greedy[batch] = matches
    assert np.isfinite(ll).all()
    pred, pred_norm, ties = predict(task, gold, offsets, norm, ll, greedy)
    metrics = {"acc": float(np.mean(pred == gold))}
    if task in {"hellaswag","piqa","arc_easy","arc_challenge","openbookqa","sciq"}:
        metrics["acc_norm"] = float(np.mean(pred_norm == gold))
    if task == "lambada_openai":
        metrics["final_word_ppl"] = math.exp(-ll.mean())
    temp = result.with_suffix(".partial.npz")
    np.savez_compressed(temp, gold=gold, pred=pred, pred_norm=pred_norm, offsets=offsets, ll=ll, greedy=greedy)
    temp.replace(result)
    output = dict(task=task, n=int(len(gold)), primary_metric=spec["primary_metric"],
                  score=metrics[spec["primary_metric"]], metrics=metrics, raw_top_ties=ties,
                  results_sha256=digest(result), input_sha256=spec["bundle_sha256"], provenance=provenance,
                  elapsed_seconds=round(time.monotonic()-start_time, 2))
    save(receipt, output)
    print(f"{task}: {len(gold)} examples, {spec['primary_metric']}={output['score']:.6f}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    name = parser.parse_args().name
    protocol = read(RUN / "protocol.json")
    info = protocol["models"][name]
    body = (RUN / info["path"]).resolve()
    checked(body, info["sha256"])
    device = torch.cuda.get_device_properties(0)
    assert "H100" in device.name and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(min(1, (4 * 1024**3) / device.total_memory))
    torch.set_num_threads(1)
    dest = RUN / "scores" / name
    dest.mkdir(parents=True, exist_ok=True)
    cfg = read(DENSE / "train/config.json")
    assert torch.__version__ == protocol["score_protocol"]["torch_version"]
    provenance = dict(model_sha256=info["sha256"], protocol_sha256=digest(RUN / "protocol.json"),
                      scorer_sha256=digest(Path(__file__)))
    anchor = wiki_validation(body, ASSETS / "frozen", (DENSE / "train" / cfg["validation_tokens"]).resolve(), batch_size=cfg["eval_batch"])
    assert anchor["scored_tokens"] == 251047
    if not math.isclose(anchor["ppl"], info["validation_ppl"], rel_tol=0.0001):
        raise RuntimeError(f"WikiText validation anchor differs: {name}: {anchor} vs {info['validation_ppl']}")
    print(f"{name} full-validation PPL={anchor['ppl']:.10f}, {device.name}", flush=True)
    model = Decoder(body, ASSETS / "frozen", "cuda:0", torch.bfloat16)
    tasks = {}
    for task, spec in protocol["tasks"].items():
        tasks[task] = task_score(model, task, spec, provenance, dest)
    save(dest / "complete.json", dict(name=name, gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"],
         peak_reserved_bytes=torch.cuda.max_memory_reserved(), torch_version=torch.__version__,
         validation_anchor=anchor, provenance=provenance, tasks=tasks))


if __name__ == "__main__":
    main()
