"""Measure frozen CIFAR-10 CNN checkpoints on the complete official training set."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

import sys
_TRAINING = (Path(__file__).resolve().parent / '../BP_Baseline/Original_Training/adamw-3407-test-best.v48b9EbJ').resolve()
sys.path.insert(0, str(_TRAINING))
from open_compute.prepare_data import TRAIN_MD5, official_train
from wsp_eval.gpu_score import INFERENCE_SHA256, read_network


@torch.inference_mode()
def score(api, checkpoint, images, labels):
    model = api.load_model(checkpoint)
    loss_sum = 0.0
    correct = 0
    for pixels, targets in zip(images.split(256), labels.split(256)):
        logits = model(api.normalize_rgb8(pixels))
        if not torch.isfinite(logits).all():
            raise ValueError(f"Nonfinite logits from {checkpoint}")
        loss_sum += F.cross_entropy(logits.double(), targets, reduction="sum").item()
        correct += (logits.argmax(1) == targets).sum().item()
    wire = b"".join(t.contiguous().numpy().astype("<f4", copy=False).tobytes()
                    for t in model.state_dict().values())
    return {
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "tensor_sha256": hashlib.sha256(wire).hexdigest(),
        "samples": len(labels),
        "mean_cross_entropy": loss_sum / len(labels),
        "correct": correct,
        "top1": correct / len(labels),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="cifar-10-batches-py directory")
    parser.add_argument("--model", action="append", nargs=2, required=True,
                        metavar=("NAME", "CHECKPOINT"), help="repeat for each frozen checkpoint")
    args = parser.parse_args()
    if len({name for name, _ in args.model}) != len(args.model):
        parser.error("Each model must have a unique name")
    torch.set_num_threads(1)
    api = read_network(_TRAINING / "open_compute" / "inference.py")
    images, labels = map(torch.from_numpy, official_train(args.data))
    results = {name: score(api, Path(path), images, labels) for name, path in args.model}
    print(json.dumps({
        "dataset": "CIFAR-10 official training set",
        "data_batch_md5": list(TRAIN_MD5),
        "samples": len(labels),
        "inference_sha256": INFERENCE_SHA256,
        "device": "cpu",
        "torch_version": str(torch.__version__),
        "metric": "Unweighted mean hard-label cross-entropy in nats per image. "
                  "Eval mode, native images, standard input normalization, no augmentation, "
                  "label smoothing or regularization. Float32 logits, float64 loss.",
        "models": results,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
