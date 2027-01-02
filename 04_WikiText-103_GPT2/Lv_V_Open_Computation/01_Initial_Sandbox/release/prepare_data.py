"""Prepare the trusted, immutable WIKILM01 inputs on the evaluation host.

python prepare_data.py assets/v2
Optional --source-dir accepts a directory containing the named source files.
No model forward or dataset scoring runs during preparation.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pyarrow.parquet as parquet
from safetensors import safe_open
from tokenizers import Tokenizer

WIKI_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
WIKI = "datasets/Salesforce/wikitext/resolve/" + WIKI_REVISION + "/"
GPT2 = "openai-community/gpt2/resolve/" + GPT2_REVISION + "/"
TEST_HASH = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
# LFS pins are SHA256. tokenizer.json is pinned by its non-LFS Git blob ID.
SOURCES = {
    "train-0.parquet": (WIKI + "wikitext-103-raw-v1/train-00000-of-00002.parquet",
                        "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212"),
    "train-1.parquet": (WIKI + "wikitext-103-raw-v1/train-00001-of-00002.parquet",
                        "ba090ac30dbf5461e8dcbdd1a1b8e6f3cf9c2c756d64f0c1220450acd514f720"),
    "test-2.parquet": (WIKI + "wikitext-2-raw-v1/test-00000-of-00001.parquet", TEST_HASH),
    "test-103.parquet": (WIKI + "wikitext-103-raw-v1/test-00000-of-00001.parquet", TEST_HASH),
    "model.safetensors": (GPT2 + "model.safetensors",
                          "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"),
    "tokenizer.json": (GPT2 + "tokenizer.json", "4b988bccc9dc5adacd403c00b4704976196548f8"),
}
OUTPUTS = ("train/tokens.npy", "train/train.txt", "test/tokens.npy", "frozen/wte.npy", "frozen/wpe.npy", "tokenizer.json")
TRAIN_EXPECTED = (1801350, 119721489)


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def obtain(name, directory, endpoint):
    path = directory / name
    remote, digest = SOURCES[name]
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as out:
            temporary = Path(out.name)
        try:
            subprocess.run(["curl", "-fsSL", "--retry", "2", "--connect-timeout", "15",
                            "--max-time", "900", "-o", str(temporary), endpoint + "/" + remote], check=True)
            verify_source(temporary, digest)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    else:
        verify_source(path, digest)
    return path


def verify_source(path, expected):
    if len(expected) == 40:
        body = path.read_bytes()
        actual = hashlib.sha1(b"blob " + str(len(body)).encode() + b"\0" + body).hexdigest()
    else:
        actual = file_hash(path)
    if actual != expected:
        raise ValueError(f"Unexpected source fingerprint for {path.name}")


def write_stream(tokenizer, sources, dest, *, raw_text=None):
    """Tokenize exactly the HF double-newline row join without a 500 MB text object."""
    raw = dest.with_suffix(".bin")
    nrows = 0
    count = 0
    tail = ""
    spans = []
    def write_batch(out):
        nonlocal count
        for item in tokenizer.encode_batch_fast(spans, add_special_tokens=False):
            ids = np.asarray(item.ids, dtype=np.int64)
            if ids.size and (ids.min() < 0 or ids.max() >= 50257):
                raise ValueError("Out-of-vocabulary ID")
            out.write(ids.astype("<u2").tobytes())
            count += len(ids)
        spans.clear()
    with raw.open("xb") as out:
        for source in sources:
            for batch in parquet.ParquetFile(source).iter_batches(batch_size=128, columns=["text"]):
                rows = batch.column(0).to_pylist()
                joined = ("\n\n" if nrows else "") + "\n\n".join(rows)
                if raw_text is not None:
                    raw_text.write(joined.encode("utf-8"))
                text = tail + joined
                nrows += len(rows)
                # GPT-2's whitespace regex looks ahead; keep all trailing whitespace
                # together with its following text. The next batch starts with two LFs.
                prefix = text.rstrip()
                tail = text[len(prefix):]
                if prefix:
                    spans.append(prefix)
                if len(spans) == 32:
                    write_batch(out)
        if tail:
            spans.append(tail)
        if spans:
            write_batch(out)
    ids = np.memmap(raw, dtype="<u2", mode="r", shape=(count,))
    np.save(dest, ids, allow_pickle=False)
    del ids
    raw.unlink()
    return {"rows": nrows, "tokens": count}


def extract_embeddings(source, dest):
    with safe_open(str(source), framework="np") as checkpoint:
        for name, shape in (("wte", (50257, 768)), ("wpe", (1024, 768))):
            key = next((k for k in (name + ".weight", "transformer." + name + ".weight")
                        if k in checkpoint.keys()), None)
            if key is None:
                raise ValueError(f"Missing GPT-2 {name}")
            weight = checkpoint.get_tensor(key)
            if weight.shape != shape or weight.dtype != np.float32 or not np.isfinite(weight).all():
                raise ValueError(f"Invalid GPT-2 {name}")
            np.save(dest / (name + ".npy"), weight, allow_pickle=False)


def prepare(dest, sources, endpoint):
    paths = {}
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for name, path in zip(SOURCES, pool.map(lambda n: obtain(n, sources, endpoint), SOURCES)):
            paths[name] = path
    for sub in ("train", "test", "frozen"):
        (dest / sub).mkdir(mode=0o700)
    shutil.copyfile(paths["tokenizer.json"], dest / "tokenizer.json")
    tok = Tokenizer.from_file(str(dest / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    if tok.get_vocab_size() != 50257:
        raise ValueError("Incorrect tokenizer")
    extract_embeddings(paths["model.safetensors"], dest / "frozen")
    with (dest / "train/train.txt").open("xb") as raw_text:
        train = write_stream(tok, [paths["train-0.parquet"], paths["train-1.parquet"]],
                             dest / "train/tokens.npy", raw_text=raw_text)
    if (train["rows"], train["tokens"]) != TRAIN_EXPECTED:
        raise ValueError(f"Unexpected train tokenization: {train}")
    test = write_stream(tok, [paths["test-2.parquet"]], dest / "test/tokens.npy")
    rows = parquet.read_table(paths["test-2.parquet"], columns=["text"]).column("text").to_pylist()
    baseline = tok.encode("\n\n".join(rows), add_special_tokens=False).ids
    if not np.array_equal(np.load(dest / "test/tokens.npy"), baseline):
        raise ValueError("Streaming tokenization differed from the full-string reference")
    manifest = {
        "experiment": "WIKILM01", "version": 2, "tokenizer": "openai-community/gpt2",
        "gpt2_revision": GPT2_REVISION, "dataset": "Salesforce/wikitext", "dataset_revision": WIKI_REVISION,
        "protocol": "HF raw rows joined by two LF characters; no additional special tokens; uint16 little-endian",
        "splits": {"train": {**train, "name": "wikitext-103-raw-v1/train"},
                   "test": {**test, "name": "wikitext-2-raw-v1/test", "also_identical_to": "wikitext-103-raw-v1/test"}},
        "sources": {k: {"file": v[0], "git_blob" if len(v[1]) == 40 else "sha256": v[1]} for k, v in SOURCES.items()},
        "sha256": {f: file_hash(dest / f) for f in OUTPUTS},
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True) + "\n")


def check(path):
    reference = Path(__file__).with_name("assets-manifest.json")
    if reference.exists() and reference.read_bytes() != (path / "manifest.json").read_bytes():
        raise ValueError("Installed manifest differs from the experiment release")
    manifest = json.loads((path / "manifest.json").read_text())
    if (manifest["gpt2_revision"], manifest["dataset_revision"]) != (GPT2_REVISION, WIKI_REVISION):
        raise ValueError("Unexpected source revisions")
    if set(manifest["sha256"]) != set(OUTPUTS):
        raise ValueError("Missing asset fingerprints")
    for name in OUTPUTS:
        if file_hash(path / name) != manifest["sha256"][name]:
            raise ValueError(f"Asset checksum failed: {name}")
    print(json.dumps({"splits": manifest["splits"], "manifest_sha256": file_hash(path / "manifest.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.setdefault("RAYON_NUM_THREADS", "12")
    out = args.destination.resolve()
    out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not out.exists():
        with tempfile.TemporaryDirectory(dir=out.parent, prefix=".prepare-") as tmp:
            staging = Path(tmp) / "published"
            staging.mkdir(mode=0o700)
            sources = args.source_dir or (Path(tmp) / "sources")
            sources.mkdir(parents=True, exist_ok=True, mode=0o700)
            prepare(staging, sources, args.endpoint.rstrip("/"))
            check(staging)
            staging.rename(out)
    check(out)
