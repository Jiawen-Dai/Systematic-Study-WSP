"""Score the five archived CIFAR-10 ViT submissions on both official splits."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from torch.nn import functional as F



ROOT = Path(__file__).resolve().parent
LEVELS = {
    "I": ROOT.parent / "Lv_I_Strictly_Restricted",
    "II": ROOT.parent / "Lv_II_View-Only",
    "III": ROOT.parent / "Lv_III_Feedback-Only",
    "IV": ROOT.parent / "Lv_IV_View_and_Feedback",
    "V": ROOT.parent / "Lv_V_Open_Computation",
}
sys.path.insert(0, str(LEVELS["IV"] / "01_Initial_Sandbox/release"))
from prepare_data import TRAIN_MD5, official_train
from gpu_score import INFERENCE_SHA256, TEST_MD5, read_network, read_test_batch


RUNS = {
    "Strict-Blind": "VITBLIND01",
    "Data-Only": "VITDATA01",
    "Forward-Feedback": "VITFWD01",
    "Direct": "VIT01",
    "Open": "VITOPEN01",
}


@torch.inference_mode()
def measure(api, model, images, labels):
    correct = 0
    loss = 0.0
    for pixels, targets in zip(images.split(128), labels.split(128)):
        logits = model(api.normalize_rgb8(pixels))
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite logits")
        correct += (logits.argmax(1) == targets).sum().item()
        loss += F.cross_entropy(logits.double(), targets, reduction="sum").item()
    return {"samples": len(labels), "correct": correct, "top1": correct / len(labels),
            "mean_cross_entropy": loss / len(labels)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--archives", type=Path, default=None, help="Optional original operator export directory")
    args = parser.parse_args()
    splits = {"train": tuple(map(torch.from_numpy, official_train(args.data))),
              "test": read_test_batch(args.data / "test_batch")}
    models = {}
    for level, (group, run_id) in zip(("I", "II", "III", "IV", "V"), RUNS.items()):
        api = read_network(LEVELS[level] / "01_Initial_Sandbox/release" / "inference.py")
        if args.archives is None:
            archive = LEVELS[level] / "03_Results"
            checkpoint = archive / "Final_Weights/programmed.pt"
        else:
            archive = args.archives / f"WSP-ViT3-{group}" / run_id / "results"
            checkpoint = archive / "programmed.pt"
        report_path = archive / "report.json"
        report = json.loads(report_path.read_bytes())
        selected = next(r for r in report["rounds"] if r["round"] == report["selected_round"])
        model = api.load_model(checkpoint)
        checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        wire = b"".join(t.contiguous().numpy().astype("<f4", copy=False).tobytes()
                        for t in model.state_dict().values())
        tensor_hash = hashlib.sha256(wire).hexdigest()
        if checkpoint_hash != selected["checkpoint_sha256"] or tensor_hash != report["final_sha256"]:
            raise ValueError(f"Archive hash mismatch for {group}")
        scores = {name: measure(api, model, *data) for name, data in splits.items()}
        models[group] = {"run_id": run_id, "selected_round": selected["round"],
                         "refit": report["refit"], "checkpoint": os.path.relpath(checkpoint, ROOT),
                         "checkpoint_sha256": checkpoint_hash, "tensor_sha256": tensor_hash,
                         "archive_report": os.path.relpath(report_path, ROOT), "archived_test": report.get("test"),
                         **scores}
        print(group, scores, file=sys.stderr, flush=True)
    print(json.dumps({
        "dataset": "CIFAR-10", "train_samples": 50000, "test_samples": 10000,
        "train_batches_md5": TRAIN_MD5, "test_batch_md5": TEST_MD5,
        "inference_sha256": INFERENCE_SHA256, "torch_version": str(torch.__version__),
        "device": "CPU", "metric": "Frozen archived weights in eval mode. Native RGB images, "
        "official normalization, no augmentation. Float32 logits, float64 hard-label "
        "cross-entropy averaged per image in nats. Top-1 accuracy by argmax.",
        "models": models,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
