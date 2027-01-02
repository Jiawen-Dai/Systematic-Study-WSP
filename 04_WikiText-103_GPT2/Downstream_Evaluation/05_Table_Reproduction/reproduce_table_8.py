"""Regrade the archived predictions for Table 8. Python 3.10+, standard library only.

Run from any directory. CSV goes to stdout. Use --all-models to include
both checkpoints bracketing each writer, or --context for subgroup checks.
No model inference, dataset downloads or writes to the archive are needed.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean
import string
import sys

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "04_Results"
S = "Eleven_Tasks"
Q = "ReCoRD_and_RACE"
PRED = RESULTS / "Per_Example_Predictions"
AGG = RESULTS / "Aggregate_Results"
CONTEXT = RESULTS / "Contextual_Retrieval"
DATA = ROOT / "02_Data_Preparation"
PROTOCOL = ROOT / "03_Evaluation_Protocol"
GENERAL = ("lambada_openai", "hellaswag", "piqa", "arc_easy", "arc_challenge",
           "winogrande", "openbookqa", "commonsense_qa", "blimp")
READING = ("race_middle", "race_high", "cbt_ne", "sciq", "record")
PAPER = ("R20", "R8", "BP101", "BP299")


def read(path):
    return json.loads(path.read_bytes())


def require(condition, location):
    if not condition:
        raise ValueError(f"Inconsistent archive entry: {location}")


def records(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    require(digest.hexdigest() == expected, path)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def best(scores):
    return max(range(len(scores)), key=scores.__getitem__)


PUNCT = str.maketrans("", "", string.punctuation)


def normalized_answer(text):
    text = re.sub(r"\b(a|an|the)\b", " ", text.lower().translate(PUNCT))
    return " ".join(text.split())


def grade_eleven(models, counts, correct, summary):
    path = PRED / S / "per_example.jsonl.gz"
    for row in records(path, summary["per_example_sha256"]):
        task = row["task"]
        pos = (task, row["row"])
        require(counts[task] == row["row"], pos)
        counts[task] += 1
        for k, model in enumerate(models):
            # LAMBADA records the all-pieces-greedy decision (0 or -1).
            prediction = row["pred"][k]
            if task == "lambada_openai":
                require(prediction in (-1, 0), pos)
            else:
                scores = row["log_likelihood"][k]
                if task == "blimp":
                    raw = adjusted = int(scores[0] <= scores[1])
                else:
                    raw = best(scores)
                    lengths = row["normalization_lengths"]
                    adjusted = best([x / n for x, n in zip(scores, lengths, strict=True)])
                require(raw == prediction and adjusted == row["pred_norm"][k], pos)
                if task in ("hellaswag", "arc_challenge"):
                    prediction = adjusted
            correct[model][task] += int(prediction == row["gold"])
    require(sum(counts.values()) == summary["examples_per_model"], path)
    for task, receipt in summary["tasks"].items():
        for model in models:
            require(correct[model][task] == receipt["models"][model]["correct"], (task, model))


def grade_reading(models, counts, correct):
    protocol = read(PROTOCOL / Q / "protocol.json")
    summary = read(AGG / Q / "summary.json")
    cues = defaultdict(Counter)
    sizes = Counter()
    for task in ("race_middle", "race_high", "record"):
        name = task + ".jsonl.gz"
        metadata = records(DATA / Q / "inputs" / name, protocol["tasks"][task]["examples_sha256"])
        predictions = []
        for model in models:
            receipt = read(AGG / Q / model / (task + ".json"))
            predictions.append(records(PRED / Q / model / name, receipt["predictions_sha256"]))
        for item, *outputs in zip(metadata, *predictions, strict=True):
            row = counts[task]
            require(item["source_row"] == row, (task, row))
            counts[task] += 1
            choices = item["choices"]
            if task == "record":
                seen = item["preceding_word_then_gold"]
                sizes[seen] += 1
                gold = {normalized_answer(x) for x in item["answers"]}
            for model, output in zip(models, outputs, strict=True):
                pos = (task, row, model)
                require(item["id"] == output["id"] and output["row"] == row, pos)
                scores = output["log_likelihood"]
                require(len(scores) == len(choices) and best(scores) == output["choice_index"], pos)
                if task == "record":
                    ok = normalized_answer(choices[best(scores)]) in gold
                    require(ok == output["em"] and seen == output["preceding_word_then_gold"], pos)
                    cues[model][seen] += int(ok)
                else:
                    # Table 8 reports RACE acc_norm. The receipts store both acc and acc_norm.
                    index = best([x / len(c) for x, c in zip(scores, choices, strict=True)])
                    ok = index == item["gold_index"]
                    require(index == output["normalized_choice_index"] and ok == output["acc_norm"], pos)
                correct[model][task] += int(ok)
        metric = "em" if task == "record" else "acc_norm"
        for model in models:
            totals = summary["tasks"][task]["models"][model]["overall"]
            require(counts[task] == totals["n"] and math.isclose(
                correct[model][task] / counts[task], totals["metrics"][metric]), (task, model))
    return sizes, cues


def check_context(models, counts, correct, summary, sizes, cues, report):
    # CBT-NE and SciQ subgroup membership comes from the original breakdown.
    # Check its provenance, totals and attribution arithmetic without the source texts.
    breakdown = read(CONTEXT / "context_breakdown.json")
    require(breakdown["model_order"] == models and
            breakdown["per_example_sha256"] == summary["per_example_sha256"], "context_breakdown")
    datasets = read(DATA / S / "downstream_data_manifest.json")["tasks"]
    for task, pairs in breakdown["net_correct_attribution"].items():
        splits = datasets[task]
        source = splits["splits"][splits["primary_split"]][0]
        require(breakdown["data_sha256"][task] == source["sha256"], task)
        groups = breakdown["tasks"][task]
        total = groups["all"]
        require(total["n"] == counts[task], task)
        for model in models:
            require(total["correct"][model] == correct[model][task], (task, model))
        for pair, entry in pairs.items():
            writer, bp = pair.split("-")
            group = groups[entry["group"]]["correct"]
            gain = group[writer] - group[bp]
            overall = correct[writer][task] - correct[bp][task]
            require(gain == entry["net_correct_in_group"] and overall == entry["net_correct_overall"],
                    (task, pair))
            if report and bp in PAPER:
                print(task, pair, entry["group"], f"{gain}/{overall}", file=sys.stderr)
    groups = read(CONTEXT / "record_context.json")["groups"]
    for seen, key in [(True, "seen"), (False, "unseen")]:
        require(sizes[seen] == groups[key]["n"], key)
        for model in models:
            require(cues[model][seen] == groups[key]["models"][model]["correct"], model)
        if report:
            print("record", key, sizes[seen], "questions", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-models", action="store_true")
    parser.add_argument("--context", action="store_true")
    args = parser.parse_args()
    summary = read(AGG / S / "results.json")
    models = summary["per_example_model_order"]
    counts, correct = Counter(), defaultdict(Counter)
    grade_eleven(models, counts, correct, summary)
    sizes, cues = grade_reading(models, counts, correct)
    check_context(models, counts, correct, summary, sizes, cues, args.context)
    require(set(counts) == set(GENERAL + READING), "task list")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["model", *GENERAL, "mean_9", *READING, "mean_5", "mean_14"])
    for model in models if args.all_models else PAPER:
        first = [100 * correct[model][t] / counts[t] for t in GENERAL]
        second = [100 * correct[model][t] / counts[t] for t in READING]
        scores = [*first, mean(first), *second, mean(second), mean(first + second)]
        writer.writerow([model, *(f"{x:.2f}" for x in scores)])
    print(f"Verified {sum(counts.values()) * len(models):,} predictions.", file=sys.stderr)


if __name__ == "__main__":
    main()

