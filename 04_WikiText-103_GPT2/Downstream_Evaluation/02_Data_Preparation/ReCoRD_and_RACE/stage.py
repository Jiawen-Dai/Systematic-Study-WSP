"""Prepare the labeled ReCoRD validation and both original, per-question RACE tests."""
import os
import fcntl
import gzip
import json
import re
import tarfile
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from fetch import FILES, RUN, sha, verify

HERE = Path(__file__).resolve().parent
DOWN = HERE.parents[1]
WIKI = DOWN.parent
PACKAGE = WIKI / "BP_Baseline/Matched_BP_Checkpoints"
DENSE = PACKAGE / "runs/wiki-dense-20261202"
ASSETS = Path(os.environ.get("WSP_WIKI_ASSETS", WIKI / "Frozen_Embeddings_and_Data/v2")).resolve()
OLD = DOWN / "03_Evaluation_Protocol/Eleven_Tasks"
OLD_EVAL = DOWN / "01_Evaluation_Code/Eleven_Tasks"


def sourcefile(name):
    if name == "protocol.json":
        return OLD / name
    if name == "evaluate.py":
        return OLD_EVAL / name
    return HERE.parent / "Eleven_Tasks" / name


MODELS = ("R20", "BP100", "BP101", "R8", "BP298", "BP299")
TASKS = {"record": (10000, 7481), "race_middle": (1436, 362), "race_high": (3498, 1045)}
PINS = {"protocol.json": "7f056dbecd42216a1c89ecf037a59c66b7ad4f3145f9b4246c74a1f8beb04d94",
        "evaluate.py": "9a0e336eba698199134e4673005488abe3c4e776539d0a09ef9a1cefb2695222",
        "prepare.py": "0199d618819d3e54a72f54bcad8bad7afe7bc47627e0dfce5d524721acb73f22",
        "benchmarks.py": "ea5f064d89916a6de7d2e744e09c7511cfeefbbde77fe46d5f94a78bf486f76f"}


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def verify_models():
    for name, digest in PINS.items():
        check(sourcefile(name), digest)
    old = read(OLD / "protocol.json")
    assert tuple(old["models"]) == MODELS
    for info in old["models"].values():
        body = (OLD / info["path"]).resolve()
        check(body, info["sha256"])
        info["path"] = os.path.relpath(body, RUN)
    for asset in ("tokenizer.json", "frozen/wte.npy", "frozen/wpe.npy"):
        check(ASSETS / asset, old["input_hashes"][asset])
    for filename, key in [("inference.py", "inference_sha256"), ("score.py", "evaluator_sha256")]:
        check(PACKAGE / "wikitext" / filename, old["score_protocol"][key])
    return old


def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def record_questions():
    with zipfile.ZipFile(RUN / "source/ReCoRD.zip") as archive, archive.open("ReCoRD/val.jsonl") as lines:
        for line in lines:
            row = json.loads(line)
            text = row["passage"]["text"]
            spans = sorted((e["start"], e["end"]) for e in row["passage"]["entities"])
            assert all(0 <= start <= end < len(text) for start, end in spans)
            choices = list(dict.fromkeys(text[start:end+1] for start, end in spans))
            assert all(s.strip() for s in choices)
            body = "\n".join(s for s in text.splitlines() if s.strip() != "@highlight").strip()
            assert "@highlight" not in body and body
            lexical_lines = [" " + " ".join(words(s)) + " " for s in body.splitlines()]
            for qa in row["qas"]:
                question = qa["query"]
                assert question.count("@placeholder") == 1
                left, right = question.split("@placeholder")
                for answer in qa["answers"]:
                    assert text[answer["start"]:answer["end"]+1] == answer["text"]
                golds = list(dict.fromkeys(a["text"] for a in qa["answers"]))
                assert golds and set(golds).issubset(choices)
                preceding = words(left)[-1:]
                phrases = [" " + " ".join(preceding + words(g)) + " " for g in golds if words(g)]
                seen = bool(preceding) and any(term in s for term in phrases for s in lexical_lines)
                meta = dict(id=str(qa["idx"]), article_id=str(row["idx"]), question=question,
                            choices=choices, answers=golds, preceding_word_then_gold=seen)
                yield body, body + "\n\n" + left, [s + right for s in choices], meta


def race_questions(level):
    selected = {}
    with tarfile.open(RUN / "source/RACE.tar.gz", "r|gz") as archive:
        for m in archive:
            if not (m.isfile() and m.name.startswith(f"RACE/test/{level}/") and m.name.endswith(".txt")):
                continue
            with archive.extractfile(m) as f:
                selected[m.name] = json.loads(f.read())
    for member, doc in sorted(selected.items()):
        article = doc["article"].strip()
        assert article and len(doc["questions"]) == len(doc["answers"]) == len(doc["options"])
        body = "Article: " + article
        for i, (q, choices, letter) in enumerate(zip(doc["questions"], doc["options"], doc["answers"])):
            choices = [s.strip() for s in choices]
            assert len(choices) == 4 and all(choices) and q.strip() and letter in list("ABCD")
            meta = dict(id=f"{doc['id']}:{i}", article_id=doc["id"], member=member,
                        question=q.strip(), choices=choices, gold_index="ABCD".index(letter))
            yield body, body + "\n\nQuestion: " + q.strip() + "\nAnswer:", [" " + s for s in choices], meta


def encode_question(tok, body, stem, tails):
    prefix = tok.encode(stem.rstrip(), add_special_tokens=False).ids
    seqs = [enc.ids for enc in tok.encode_batch_fast([stem + s for s in tails], add_special_tokens=False)]
    # Joint GPT-2 BPE can merge across the blank. Start all options at the same
    # prefix in that case, including the complete token that straddles the boundary.
    keep = len(prefix)
    for sequence in seqs:
        if sequence[:keep] != prefix[:keep]:
            keep = next((i for i in range(min(keep, len(sequence))) if sequence[i] != prefix[i]),
                        min(keep, len(sequence)))
    assert 0 < keep < min(map(len, seqs))
    longest = max(map(len, seqs)) - 1
    drop = max(0, longest - 1024)
    if drop and (drop >= keep or drop > len(tok.encode(body, add_special_tokens=False).ids)):
        raise ValueError("A question or scoring target would be truncated")
    return seqs, keep, drop, longest, len(prefix) - keep


def build_task(task, questions, tok):
    inputs = RUN / "inputs"
    inputs.mkdir(exist_ok=True)
    blob = bytearray()
    ends, starts, offsets = [0], [], [0]
    ids, articles = set(), set()
    counts = Counter()
    worst = 0
    probe = {}
    meta_path = inputs / f"{task}.jsonl.gz"
    tmp_meta = meta_path.with_suffix(".part")
    with tmp_meta.open("wb") as out, gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0, compresslevel=3) as writer:
        for i, (body, stem, tails, meta) in enumerate(questions):
            assert meta["id"] not in ids and len(tails) == len(meta["choices"])
            ids.add(meta["id"]); articles.add(meta["article_id"])
            seqs, common, drop, length, backed_up = encode_question(tok, body, stem, tails)
            for sequence in seqs:
                blob.extend(np.asarray(sequence[drop:], dtype="<u2").tobytes())
                ends.append(ends[-1] + len(sequence) - drop)
                starts.append(common - drop)
            offsets.append(len(starts))
            meta.update(source_row=i, max_input_tokens=length, prefix_tokens_dropped=drop,
                        bpe_boundary_backup=backed_up)
            counts["uncut_model_input"] += int(drop == 0)
            counts["whole_text_at_most_1024_tokens"] += int(length + 1 <= 1024)
            counts["truncated_questions"] += int(drop > 0)
            counts["bpe_boundary_backups"] += int(backed_up > 0)
            worst = max(worst, length)
            if drop:
                probe.setdefault("truncated", i)
            if backed_up:
                probe.setdefault("bpe_boundary", i)
            if task == "record":
                counts["multiple_gold_surface_forms"] += int(len(meta["answers"]) > 1)
                counts["preceding_word_then_gold"] += int(meta["preceding_word_then_gold"])
                if len(meta["answers"]) > 1:
                    probe.setdefault("multiple_gold_aliases", i)
                if meta["preceding_word_then_gold"]:
                    probe.setdefault("repeated_phrase", i)
            writer.write((json.dumps(meta, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    n = len(ids)
    assert (n, len(articles)) == TASKS[task] and counts["truncated_questions"] + counts["uncut_model_input"] == n
    archive = inputs / f"{task}.npz"
    part = inputs / f"{task}.partial.npz"
    np.savez(part, tokens=np.frombuffer(blob, dtype="<u2"), ends=np.asarray(ends, dtype="<i8"),
             starts=np.asarray(starts, dtype="<i2"), offsets=np.asarray(offsets, dtype="<i4"))
    part.replace(archive)
    tmp_meta.replace(meta_path)
    return dict(n=n, articles=len(articles), split="validation" if task=="record" else "test",
                candidates=len(starts), max_input_tokens_before_truncation=worst,
                **counts, target_tokens_truncated=0, smoke_rows=sorted({0, n-1, *probe.values()}),
                inputs_sha256=sha(archive), examples_sha256=sha(meta_path))


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name in FILES:
            verify(RUN / "source" / name, name)
        old = verify_models()
        tok = Tokenizer.from_file(str(ASSETS / "tokenizer.json"))
        assert tok.token_to_id("<|endoftext|>") == 50256
        tasks = {}
        for name in TASKS:
            rows = record_questions() if name == "record" else race_questions(name.split("_")[1])
            tasks[name] = build_task(name, rows, tok)
            print(f"{name}: {tasks[name]}", flush=True)
        save(RUN / "protocol.json", dict(
            models=old["models"], fewshot=0, context=1024, score_protocol=old["score_protocol"],
            frozen_asset_hashes={k:v for k,v in old["input_hashes"].items() if k!="train/tokens.npy"},
            training_updates=0, projection_rows=512, inherited_code_hashes=PINS, tasks=tasks,
            source_files={n:dict(url=t[0], bytes=t[1], sha256=t[2]) for n,t in FILES.items()},
            stage_sha256=sha(Path(__file__)),
            record="Unique annotated surface entities in first-occurrence order. Score the entity and the complete shared query suffix after the blank. Rank by summed conditional log likelihood. Score against all aliases with the authors' EM and token F1. Highlight text is retained; marker lines are removed.",
            record_overlap="Any gold surface form immediately follows the final word before the blank in a passage line, after NFKC, case folding and Unicode word normalization. The label is used for analysis only.",
            race="One independent request per original question. Article, current question, Answer: and a separately scored option. No previous questions or answers or other demonstrations. Accuracy is primary; secondary acc_norm divides by option characters.",
            coverage="All official examples retained. If any candidate needs more than 1024 model input tokens, truncate the same minimum number of passage-prefix tokens for all candidates; always preserve the question and all target tokens. Report uncut-only scores alongside all-example scores. The final predicted token is not itself a model input.",
            ties="First maximum in source order. RACE grades by the source letter, even with duplicate text." ))


if __name__ == "__main__":
    main()
