"""Read the released WikiText stream or the separate GPT-2 FineWeb-Edu shards."""
from bisect import bisect_right
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path
import re

import numpy as np

from inference import CONTEXT, VOCAB, WIDTH


def _verify_file(path, expected):
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Release checksum mismatch for {path}")


class TokenStream:
    """Flat read-only stream of adjacent shards. Offsets and lengths count tokens."""

    def __init__(self, shards):
        self.shards = tuple(shards)
        if not self.shards or any(len(shard) == 0 for shard in self.shards):
            raise ValueError("Empty training stream or shard")
        self.ends = tuple(accumulate(map(len, self.shards)))

    def __len__(self):
        return self.ends[-1]

    def read(self, start, count):
        if start < 0 or count < 0 or start + count > len(self):
            raise ValueError(f"Token range [{start}, {start + count}) is out of bounds")
        if count == 0:
            return np.empty(0, dtype="<u2")
        pieces = []
        index = bisect_right(self.ends, start)
        stop = start + count
        while start < stop:
            origin = self.ends[index - 1] if index else 0
            end = min(stop, self.ends[index])
            pieces.append(self.shards[index][start - origin:end - origin])
            start = end
            index += 1
        values = pieces[0] if len(pieces) == 1 else np.concatenate(pieces)
        if values.max() >= VOCAB:
            raise ValueError("Training stream contains out-of-vocabulary GPT-2 IDs")
        return values


def _fineweb_shards(root):
    meta = json.loads((root / "meta.json").read_text())
    expected = {
        "dataset_name": "HuggingFaceFW/fineweb-edu", "dataset_config": "sample-10BT",
        "tokenizer_name": "gpt2", "vocab_size": VOCAB, "eos_token_id": 50256,
        "dtype": "uint16", "train_tokens": 2_000_000_000, "val_tokens": 10_000_000,
        "shard_tokens": 50_000_000,
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Unexpected {key} in {root / 'meta.json'}")
    paths = {}
    for path in root.glob("train_*.bin"):
        match = re.fullmatch(r"train_(\d+)\.bin", path.name)
        if match is None or int(match[1]) in paths:
            raise ValueError(f"Invalid or duplicate shard index in {path}")
        paths[int(match[1])] = path
    size = meta["shard_tokens"]
    count = (meta["train_tokens"] + size - 1) // size
    if set(paths) != set(range(count)):
        raise ValueError(f"Expected training shards numbered 0 through {count - 1}")
    shards = []
    for index in range(count):
        path = paths[index]
        tokens = min(size, meta["train_tokens"] - size * index)
        if path.stat().st_size != tokens * 2:
            raise ValueError(f"Expected {tokens} uint16 tokens in {path}")
        shards.append(np.memmap(path, mode="r", dtype="<u2", shape=(tokens,)))
    return shards


def open_train_stream(assets, fineweb=None, *, verify_hashes=True):
    """Verify shared inputs and open the selected training data without accessing test."""
    assets = Path(assets)
    manifest = json.loads(Path(__file__).with_name("assets-manifest.json").read_text())
    if json.loads((assets / "manifest.json").read_text()) != manifest:
        raise ValueError("Installed WikiText asset manifest differs from the release")
    input_names = ["frozen/wte.npy", "frozen/wpe.npy", "tokenizer.json"]
    if fineweb is None:
        input_names.append("train/tokens.npy")
    if verify_hashes:
        for name in input_names:
            _verify_file(assets / name, manifest["sha256"][name])
    for name, rows in (("frozen/wte.npy", VOCAB), ("frozen/wpe.npy", CONTEXT)):
        array = np.load(assets / name, mmap_mode="r", allow_pickle=False)
        if array.shape != (rows, WIDTH) or array.dtype != np.dtype("<f4"):
            raise ValueError(f"Invalid frozen embedding array {name}")
    if fineweb is not None:
        return TokenStream(_fineweb_shards(Path(fineweb)))
    tokens = np.load(assets / "train/tokens.npy", mmap_mode="r", allow_pickle=False)
    if tokens.shape != (manifest["splits"]["train"]["tokens"],) or tokens.dtype != np.dtype("<u2"):
        raise ValueError("WikiText training array shape or dtype differs from the release")
    return TokenStream([tokens])
