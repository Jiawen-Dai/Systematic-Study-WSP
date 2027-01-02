"""Materialize reproducible CIFAR-10 fit/validation splits from only the five training batches."""
import argparse
import fcntl
import hashlib
import json
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np

SEED = 20261118
TRAIN_MD5 = (
    "c99cafc152244af753f735de768cd75f",
    "d4bba439e000b95fd0a9bffe97cbabec",
    "54ebc095f3ab1f0389bbae665268c751",
    "634d18415352ddfa80567beed471001a",
    "482c414d41f54cd18b22e5b47cb7c3cb",
)
SIZES = {"fit": 45000, "validation": 5000, "full": 50000}
NAMES = ("train_images", "train_labels", "source_indices")
PROTOCOL = "cifar10-open-fit45k-val5k-v1"


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def official_train(source):
    images = np.empty((50000, 3, 32, 32), dtype=np.uint8)
    labels = np.empty(50000, dtype=np.int64)
    for i, checksum in enumerate(TRAIN_MD5):
        data = (source / f"data_batch_{i+1}").read_bytes()
        if hashlib.md5(data).hexdigest() != checksum:
            raise ValueError(f"Official training batch {i+1} checksum mismatch")
        batch = pickle.loads(data, encoding="bytes")
        interval = slice(i * 10000, (i + 1) * 10000)
        images[interval] = batch[b"data"].reshape(10000, 3, 32, 32)
        labels[interval] = batch[b"labels"]
    if not np.array_equal(np.bincount(labels), [5000] * 10):
        raise ValueError("Unexpected training class counts")
    return images, labels


def split_indices(labels):
    rng = np.random.Generator(np.random.PCG64(SEED))
    held = np.zeros(len(labels), dtype=bool)
    for label in range(10):
        selected = rng.choice(np.flatnonzero(labels == label), 500, replace=False)
        held[selected] = True
    return {"fit": np.flatnonzero(~held), "validation": np.flatnonzero(held),
            "full": np.arange(len(labels), dtype=np.int64)}


def prepare(source: Path, dest: Path):
    source, dest = Path(source), Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (dest.parent / (dest.name + ".prepare.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists():
            manifest = json.loads((dest / "manifest.json").read_text())
            expected = {f"{group}/{key}.npy" for group in SIZES for key in NAMES}
            if (manifest.get("protocol") != PROTOCOL or manifest.get("seed") != SEED
                    or manifest.get("sizes") != SIZES or manifest.get("source_md5") != list(TRAIN_MD5)
                    or set(manifest["sha256"]) != expected):
                raise ValueError("Existing split metadata mismatch")
            for name in sorted(expected):
                if digest(dest / name) != manifest["sha256"][name]:
                    raise ValueError(f"Stored split checksum mismatch: {name}")
            return manifest
        images, labels = official_train(source)
        manifest = {"protocol": PROTOCOL, "seed": SEED, "sizes": SIZES,
                    "source_md5": list(TRAIN_MD5), "sha256": {}}
        with tempfile.TemporaryDirectory(dir=dest.parent) as stage:
            payload = Path(stage) / "data"
            for group, idx in split_indices(labels).items():
                folder = payload / group
                folder.mkdir(parents=True)
                arrays = (images[idx], labels[idx], idx)
                for name, array in zip(NAMES, arrays):
                    path = folder / (name + ".npy")
                    np.save(path, array, allow_pickle=False)
                    manifest["sha256"][str(path.relative_to(payload))] = digest(path)
                    path.chmod(0o444)
            (payload / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            os.rename(payload, dest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.dest)))
