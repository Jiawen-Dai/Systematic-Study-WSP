"""Serve windows consumed by the two completed training runs in global index order."""
import hashlib
import os
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "BP_Baseline/Teacher_100M/code"
META = Path(os.environ.get("WSP_FINEWEB_DATA", ROOT.parent / "external_data/fineweb_edu_llama31")).resolve() / "meta.json"
SOURCE_HASH = "088de89084a55ff2e92d871d681fc5a45bb3d18b7ba339fd81c9407287bce014"
META_HASH = "19663ebf6a7de8c6d77658bcf5e65b0beac19c75e789dbead17ca1495cd693f4"
WINDOW_SIZE = 2048
WINDOW_COUNT = 38_166 * 128
MAX_BATCH = 128
REQUEST = re.compile(rb"([0-9]{1,7}) ([0-9]{1,3})\r?\n")


def make_dataset():
    if hashlib.sha256((CODE / "data.py").read_bytes()).hexdigest() != SOURCE_HASH:
        raise RuntimeError("Training loader integrity failure")
    if not META.is_file():
        raise FileNotFoundError("Set WSP_FINEWEB_DATA to the original directory containing meta.json and the training shards.")
    meta_bytes = META.read_bytes()
    if hashlib.sha256(meta_bytes).hexdigest() != META_HASH:
        raise RuntimeError("Training metadata integrity failure")
    train_shards = []
    for entry in json.loads(meta_bytes)["train_shards"]:
        source = Path(entry)
        candidates = (META.parent / entry, META.parent / "shards" / source.name, META.parent / source.name)
        train_shards.append(str(next((p for p in candidates if p.is_file()), candidates[0])))
    if len(train_shards) != 139:
        raise RuntimeError("Unexpected training split")
    sys.path.insert(0, str(CODE))
    from data import StatelessRandomBlockDataset

    # rank=0, world_size=1 indexes the same permutation in global stream order.
    return StatelessRandomBlockDataset(
        train_shards, sequence_length=WINDOW_SIZE, dtype="uint32",
        samples=WINDOW_COUNT, seed=137, rank=0, start_sample=0, world_size=1,
    )


def main():
    dataset = make_dataset()
    stream = sys.stdin.buffer
    output = sys.stdout.buffer
    while True:
        line = stream.readline(64)
        if not line:
            return
        match = REQUEST.fullmatch(line)
        if not match:
            output.write(b"ERR expected START COUNT\n")
            output.flush()
            if not line.endswith(b"\n"):
                return
            continue
        start, count = map(int, match.groups())
        if not (1 <= count <= MAX_BATCH and start + count <= WINDOW_COUNT):
            output.write(b"ERR range outside permitted training windows\n")
            output.flush()
            continue
        try:
            windows = np.empty((count, WINDOW_SIZE), dtype="<u4")
            for row, index in enumerate(range(start, start + count)):
                windows[row] = dataset[index]["input_ids"].numpy()
        except Exception:
            output.write(b"ERR training window unavailable\n")
            output.flush()
            return
        output.write(f"OK {windows.nbytes}\n".encode("ascii"))
        output.write(windows.tobytes())
        output.flush()


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        pass
