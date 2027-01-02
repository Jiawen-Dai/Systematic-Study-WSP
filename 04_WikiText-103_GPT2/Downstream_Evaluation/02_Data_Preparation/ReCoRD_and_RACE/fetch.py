"""Fetch the two upstream dataset archives and verify their published TFDS hashes."""
import hashlib
import os
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DOWN = Path(__file__).resolve().parents[2]
RUN = Path(os.environ.get("WSP_EVAL_RUNS", DOWN / "_runs")).resolve() / "ReCoRD_and_RACE"
FILES = {
    "ReCoRD.zip": ("https://dl.fbaipublicfiles.com/glue/superglue/data/v2/ReCoRD.zip",
                   51757880, "30c7b651ab21b8bf8fab986495cd1084333010e040548f861b839eec0044ac18"),
    "RACE.tar.gz": ("https://www.cs.cmu.edu/~glai1/data/race/RACE.tar.gz",
                    25443609, "b2769cc9fdc5c546a693300eb9a966cec6870bd349fbc44ed5225f8ad33006e5"),
    "record_evaluation.py": ("https://sheng-z.github.io/ReCoRD-explorer/evaluation.py",
                             3861, "5d31b5fede61b382ef827c29fbf2d8e7463463a54b283f259369a69c9776ab5b"),
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def verify(path, name):
    _, size, expected = FILES[name]
    if path.stat().st_size != size or sha(path) != expected:
        raise ValueError(f"Source archive failed its size or SHA-256 check: {name}")


def fetch(name):
    folder = RUN / "source"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if path.exists():
        verify(path, name)
        return
    temp = path.with_name(f".{name}.{os.getpid()}.part")
    url = FILES[name][0]
    try:
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Research dataset preparation/1.0"})
                with urllib.request.urlopen(req, timeout=35) as src, temp.open("wb") as out:
                    shutil.copyfileobj(src, out, length=2**20)
                verify(temp, name)
                temp.replace(path)
                print(f"Verified {name}", flush=True)
                return
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch, FILES))
