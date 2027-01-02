"""Print aggregate practice-set feedback for one submitted CIFAR-10 checkpoint."""

import argparse
import csv
import hashlib
import io
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from evaluate_cifar10 import read_inference


PRACTICE_PACKAGE = (Path(__file__).resolve().parent / '../Lv_II_View-Only/01_Initial_Sandbox/CIFAR10-WSP-view-only-native32.zip').resolve()
INFERENCE_SHA256 = "3ceb663230447be9a54354a35919c209d1ac393c80d6c4afc0248806fa1e3595"


@torch.inference_mode()
def score(checkpoint):
    with ZipFile(PRACTICE_PACKAGE) as archive:
        source = archive.read("inference.py")
        if hashlib.sha256(source).hexdigest() != INFERENCE_SHA256:
            raise ValueError("Practice package contains a different CNN definition.")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inference.py"
            path.write_bytes(source)
            api = read_inference(path)
        model = api.load_model(checkpoint)
        rows = list(csv.DictReader(archive.read("train/labels.csv").decode().splitlines()))
        labels = torch.tensor([int(row["class_id"]) for row in rows])
        if len({row["png_path"] for row in rows}) != 320 or labels.bincount().tolist() != [32] * 10:
            raise ValueError("Expected 32 distinct training images in each of 10 classes.")
        images = []
        for row in rows:
            with Image.open(io.BytesIO(archive.read(row["png_path"]))) as img:
                if img.mode != "RGB" or img.size != (32, 32):
                    raise ValueError("Expected a native 32x32 RGB training image.")
                images.append(np.array(img))
    pixels = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
    logits = model(api.normalize_rgb8(pixels)).double()
    if not torch.isfinite(logits).all():
        raise ValueError("The checkpoint returned nonfinite logits.")
    matrix = torch.bincount(10 * labels + logits.argmax(1), minlength=100).reshape(10, 10)
    correct = matrix.diag().sum().item()
    print(f"Practice cross-entropy: {F.cross_entropy(logits, labels).item():.6f}")
    print(f"Practice top-1: {correct} / {len(labels)} ({correct / len(labels):.2%})")
    print("Confusion matrix (rows = true class, columns = predicted class)")
    print("Class order: " + ", ".join(api.CLASS_NAMES))
    for name, counts in zip(api.CLASS_NAMES, matrix.tolist()):
        print(f"{name:>10} " + " ".join(f"{n:3d}" for n in counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Submitted programmed.pt")
    args = parser.parse_args()
    score(args.checkpoint)
