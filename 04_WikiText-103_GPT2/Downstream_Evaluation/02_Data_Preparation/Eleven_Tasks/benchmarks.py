"""Zero-shot task formats following EleutherAI lm-evaluation-harness v0.4.9.

See README.md for the source task definitions and metric conventions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


TASK_SPLITS = {
    "hellaswag": "validation",
    "piqa": "validation",
    "winogrande": "validation",
    "arc_easy": "test",
    "arc_challenge": "test",
    "openbookqa": "test",
    "lambada_openai": "test",
}


EXPECTED_EXAMPLES = {
    "hellaswag": 10042, "piqa": 1838, "winogrande": 1267,
    "arc_easy": 2376, "arc_challenge": 1172, "openbookqa": 500,
    "lambada_openai": 5153,
}

# Mamba-3 Table 3: only HellaSwag and ARC-Challenge use acc_norm.
PRIMARY_METRICS = {
    "hellaswag": "acc_norm", "piqa": "acc", "winogrande": "acc",
    "arc_easy": "acc", "arc_challenge": "acc_norm", "openbookqa": "acc",
    "lambada_openai": "acc",
}


@dataclass
class Example:
    index: int
    document_id: str
    pairs: list[tuple[str, str]]
    gold: int
    # Character counts of the choices, excluding the added target delimiter.
    normalization_lengths: list[int] | None


def clean_hellaswag(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


def format_example(task: str, doc: dict, index: int) -> Example:
    document_id = str(doc.get("id", index))
    if task == "lambada_openai":
        # Preserve the exact space-based split used by the reference task.
        words = doc["text"].split(" ")
        if len(words) < 2 or not words[-1]:
            raise ValueError(f"{task}[{index}]: missing final word")
        return Example(index, document_id,
                       [(" ".join(words[:-1]), " " + words[-1])], 0, None)

    if task == "winogrande":
        sentence = doc["sentence"]
        if sentence.count("_") != 1 or doc["answer"] not in {"1", "2"}:
            raise ValueError(f"{task}[{index}]: invalid blank or unavailable answer")
        before, after = sentence.split("_")
        suffix = after.strip()
        if not suffix:
            raise ValueError(f"{task}[{index}]: empty suffix")
        # Score the SAME suffix conditioned on each filled-in prefix.
        return Example(index, document_id,
                       [(before + doc[key], " " + suffix)
                        for key in ("option1", "option2")],
                       int(doc["answer"]) - 1, None)

    if task == "hellaswag":
        context = clean_hellaswag(
            doc["activity_label"] + ": " + doc["ctx_a"] + " "
            + doc["ctx_b"].capitalize())
        choices = [clean_hellaswag(x) for x in doc["endings"]]
        gold = int(doc["label"])
    elif task == "piqa":
        context = f"Question: {doc['goal']}\nAnswer:"
        choices = [doc["sol1"], doc["sol2"]]
        gold = int(doc["label"])
    elif task in {"arc_easy", "arc_challenge", "openbookqa"}:
        context = (doc["question_stem"] if task == "openbookqa"
                   else f"Question: {doc['question']}\nAnswer:")
        choices = list(doc["choices"]["text"])
        labels = doc["choices"]["label"]
        if len(labels) != len(choices) or len(set(labels)) != len(labels):
            raise ValueError(f"{task}[{index}]: malformed choice labels")
        gold = labels.index(doc["answerKey"].lstrip()
                            if task == "openbookqa" else doc["answerKey"])
    else:
        raise ValueError(f"Unknown task: {task}")

    if len(choices) < 2 or not 0 <= gold < len(choices):
        raise ValueError(f"{task}[{index}]: unavailable or invalid answer")
    if not context.strip() or any(not choice.strip() for choice in choices):
        raise ValueError(f"{task}[{index}]: empty prompt or choice")
    return Example(index, document_id,
                   [(context, " " + choice) for choice in choices],
                   gold, [len(choice) for choice in choices])
