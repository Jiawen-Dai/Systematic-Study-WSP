"""Freeze the six model identities and compile the eleven zero-shot tasks once."""
import os
import gzip
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from benchmarks import EXPECTED_EXAMPLES, PRIMARY_METRICS, Example, format_example

HERE = Path(__file__).resolve().parent
DOWN = HERE.parents[1]
WIKI = DOWN.parent
PACKAGE = WIKI / "BP_Baseline/Matched_BP_Checkpoints"
DENSE = PACKAGE / "runs/wiki-dense-20261202"
ASSETS = Path(os.environ.get("WSP_WIKI_ASSETS", WIKI / "Frozen_Embeddings_and_Data/v2")).resolve()
MANIFEST = HERE / "downstream_data_manifest.json"
DATA = Path(os.environ.get("WSP_DOWNSTREAM_DATA", WIKI.parent / "external_data/wiki_downstream_11_20261202")).resolve()
RUN = Path(os.environ.get("WSP_EVAL_RUNS", DOWN / "_runs")).resolve() / "Eleven_Tasks"
MODELS = ["R20", "BP100", "BP101", "R8", "BP298", "BP299"]
TASKS = {**PRIMARY_METRICS, "blimp": "acc", "sciq": "acc",
         "cbt_ne": "acc", "commonsense_qa": "acc"}
COUNTS = {**EXPECTED_EXAMPLES, "blimp": 67000, "sciq": 1000,
          "cbt_ne": 2000, "commonsense_qa": 1221}


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checked(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"Checksum mismatch {path}: {actual} != {expected}")
    return actual


def additional(task, doc, i, detok):
    if task == "blimp":
        return Example(i, f"{doc['UID']}:{doc['pairID']}",
                       [("", doc["sentence_good"]), ("", doc["sentence_bad"])], 0, None)
    if task == "sciq":
        context = f"{doc['support'].lstrip()}\nQuestion: {doc['question']}\nAnswer:"
        choices = [doc[k] for k in ("distractor1", "distractor2", "distractor3", "correct_answer")]
        return Example(i, str(i), [(context, " " + choice) for choice in choices], 3,
                       [len(choice) for choice in choices])
    if task == "commonsense_qa":
        letters = list("ABCDE")
        assert doc["choices"]["label"] == letters
        choices = [f"{letter}. {choice}" for letter, choice in zip(letters, doc["choices"]["text"])]
        context = "\n".join(["Question: " + doc["question"].strip(), *choices, "Answer:"])
        return Example(i, doc["id"], [(context, " " + letter) for letter in letters],
                       letters.index(doc["answerKey"]), None)
    assert task == "cbt_ne" and len(doc["sentences"]) == 20 and len(doc["options"]) == 10
    def natural(sentence):
        return detok.detokenize(sentence.split(), convert_parentheses=True)
    story = " ".join(natural(sentence) for sentence in doc["sentences"])
    query = natural(doc["question"])
    assert query.count("XXXXX") == 1
    left, right = query.split("XXXXX")
    return Example(i, str(i), [(story + " " + left, natural(choice) + right)
                               for choice in doc["options"]], doc["options"].index(doc["answer"]), None)


class Encoder:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    @lru_cache(maxsize=128)
    def prefix(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def pair(self, context, target):
        trimmed = context.rstrip()
        target = context[len(trimmed):] + target
        if trimmed:
            prefix = self.prefix(trimmed)
            tokens = self.tokenizer.encode(trimmed + target, add_special_tokens=False).ids
            if tokens[:len(prefix)] != prefix:
                raise ValueError("BPE merges across the target boundary")
        else:
            prefix = [50256]
            tokens = prefix + self.tokenizer.encode(target, add_special_tokens=False).ids
        ntarget = len(tokens) - len(prefix)
        assert 1 <= ntarget <= 1024 and prefix
        dropped = max(0, len(tokens) - 1025)
        return tokens[dropped:], len(prefix) - dropped, dropped


def compile_task(name, task, encoder, detok, dest):
    split = task["primary_split"]
    manifest_files = task["splits"][split]
    ends, starts, requests = [0], [], [0]
    golds, lengths, tokens = [], [], bytearray()
    truncated = set()
    ndropped = 0
    meta_path = dest / f"{name}.jsonl.gz"
    with gzip.open(meta_path, "wt", encoding="utf-8", compresslevel=3) as meta:
        for file in manifest_files:
            path = DATA / file["path"]
            checked(path, file["sha256"])
            with path.open() as lines:
                file_count = 0
                for source_row, line in enumerate(lines):
                    doc = json.loads(line)
                    i = len(golds)
                    ex = (format_example(name, doc, i) if name in PRIMARY_METRICS
                          else additional(name, doc, i, detok))
                    assert 0 <= ex.gold < len(ex.pairs) and ex.pairs
                    norms = ex.normalization_lengths or [1] * len(ex.pairs)
                    assert len(norms) == len(ex.pairs) and min(norms) > 0
                    for context, target in ex.pairs:
                        try:
                            seq, start, drop = encoder.pair(context, target)
                        except Exception as error:
                            raise ValueError(f"{name} file {path.name} row {source_row}") from error
                        tokens.extend(np.asarray(seq, dtype="<u2").tobytes())
                        ends.append(ends[-1] + len(seq))
                        starts.append(start)
                        if drop:
                            truncated.add(i)
                            ndropped += 1
                    requests.append(len(starts))
                    lengths.extend(norms)
                    golds.append(ex.gold)
                    meta.write(json.dumps([file["path"], source_row, ex.document_id]) + "\n")
                    file_count += 1
                assert file_count == file["rows"]
    assert len(golds) == COUNTS[name] == task["counts"][split]
    bundle = dest / f"{name}.npz"
    np.savez(bundle, tokens=np.frombuffer(tokens, dtype="<u2"), ends=np.array(ends, dtype="<i8"),
             starts=np.array(starts, dtype="<i2"), offsets=np.array(requests, dtype="<i4"),
             gold=np.array(golds, dtype="int8"), norm=np.array(lengths, dtype="<i4"))
    return dict(split=split, n=len(golds), primary_metric=TASKS[name], candidates=len(starts),
                left_truncated_examples=len(truncated), left_truncated_candidates=ndropped,
                target_tokens_truncated=0, bundle_sha256=digest(bundle), ids_sha256=digest(meta_path))


def main():
    if not DATA.is_dir():
        raise FileNotFoundError(f"Set WSP_DOWNSTREAM_DATA to the dataset directory described by {MANIFEST}")
    wheel = Path(os.environ.get("WSP_NLTK_WHEEL", HERE / "nltk-3.9.2-py3-none-any.whl")).resolve()
    expected = "1e209d2b3009110635ed9709a67a1a3e33a10f799490fa71cf4bec218c11c88a"
    if wheel.is_file():
        checked(wheel, expected)
        sys.path.insert(0, str(wheel))
    else:
        from importlib.metadata import version
        if version("nltk") != "3.9.2":
            raise RuntimeError("Install nltk==3.9.2 or set WSP_NLTK_WHEEL to the original wheel.")
    from nltk.tokenize.treebank import TreebankWordDetokenizer
    detok = TreebankWordDetokenizer()
    checked(HERE / "benchmarks.py", "ea5f064d89916a6de7d2e744e09c7511cfeefbbde77fe46d5f94a78bf486f76f")
    checked(MANIFEST, "5939a29a6ab3a2c2637f0174ac52ad8b2b2abba93f0873c2a79a4104a145d712")
    checked(DENSE / "selection.json", "712afb6cc62e195d1021c3021e48a248fe95e8c448ef47b92d865ae04ac5986f")
    selection = read(DENSE / "selection.json")
    data = read(MANIFEST)
    cfg = read(DENSE / "train/config.json")
    sys.path.insert(0, str(PACKAGE))
    from replay import WIKI_BODIES, WIKI_ROOT
    bodies = {}
    for name, tag in [("R20", "Lv-IV-R20"), ("R8", "Lv-V-R8")]:
        pair = selection["pairs"][tag]
        rel, sha = WIKI_BODIES[tag]
        assert sha == pair["written"]["model_sha256"]
        bodies[name] = dict(path=str(WIKI_ROOT / rel), sha256=sha, validation_ppl=pair["written"]["ppl"])
        for row in (pair["earlier_checkpoint"], pair["later_checkpoint"]):
            bodies["BP" + str(row["step"])] = dict(path=str((DENSE / row["checkpoint"]).resolve()), sha256=row["model_sha256"],
                                                   validation_ppl=row["ppl"])
    assert set(bodies) == set(MODELS)
    for model in bodies.values():
        checked(Path(model["path"]), model["sha256"])
        model["path"] = os.path.relpath(model["path"], RUN)
    for asset in ("tokenizer.json", "frozen/wpe.npy", "frozen/wte.npy"):
        checked(ASSETS / asset, cfg["input_sha256"][asset])
    checked(PACKAGE / "wikitext/inference.py", selection["score_protocol"]["inference_sha256"])
    checked(PACKAGE / "wikitext/score.py", selection["score_protocol"]["evaluator_sha256"])
    encoder = Encoder(Tokenizer.from_file(str(ASSETS / "tokenizer.json")))
    assert encoder.tokenizer.token_to_id("<|endoftext|>") == 50256
    assert len(data["tasks"]) == len(TASKS) == 11
    dest = RUN / "inputs"
    dest.mkdir(parents=True, exist_ok=True)
    tasks = {}
    for name in TASKS:
        tasks[name] = compile_task(name, data["tasks"][name], encoder, detok, dest)
        print("Prepared", name, tasks[name]["n"], "examples", flush=True)
    assert sum(t["n"] for t in tasks.values()) == data["primary_records"] == 93569
    save(RUN / "protocol.json", dict(
        models={k: bodies[k] for k in MODELS}, tasks=tasks, fewshot=0, context=1024,
        precision="Archived BF16 decoder and vocabulary projection, FP32 CE, FP64 log-likelihood sum",
        normalization="Conditional log likelihood divided by the character count of each choice, before the added delimiter",
        tie_rule="First maximum for multiple choice. BLiMP requires strictly higher good-sentence likelihood.",
        notes={"cbt_ne": "20 PTB-detokenized sentences joined with spaces. Score the candidate plus the rest of the query. NLTK TreebankWordDetokenizer 3.9.2.",
               "blimp": "All 67 paradigms. Score the entire sentence from GPT-2 EOT. No terminal EOT or length normalization.",
               "sciq": "Use provided support with the harness zero-shot prompt on every test row, including its 116 empty supports.",
               "commonsense_qa": "Show all five options. Compare likelihoods of answer letters A-E.",
               "lambada_openai": "Final word correct only when every GPT-2 piece is greedy, with no stopword filter.",
               "winogrande": "Compare likelihood of the same suffix given each filled-in prefix."},
        harness_version_for_templates="EleutherAI lm-evaluation-harness v0.4.9",
        original_seven_templates_sha256=digest(HERE / "benchmarks.py"),
        detokenizer_wheel_sha256=digest(wheel) if wheel.is_file() else None, dataset_manifest=os.path.relpath(MANIFEST, RUN),
        dataset_manifest_sha256=digest(MANIFEST), dense_selection_sha256=digest(DENSE / "selection.json"),
        tokenizer_sha256=cfg["input_sha256"]["tokenizer.json"], input_hashes=cfg["input_sha256"],
        score_protocol=selection["score_protocol"], source_hashes={n:digest(HERE/n) for n in ["prepare.py","benchmarks.py"]}))


if __name__ == "__main__":
    main()
