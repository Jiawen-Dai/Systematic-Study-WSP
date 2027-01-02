"""Refit frozen CNN classifiers on official CIFAR-10 train and score on official test."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

import torch.nn.functional as F
import sys
_TRAINING = (Path(__file__).resolve().parent / '../BP_Baseline/Original_Training/adamw-3407-test-best.v48b9EbJ').resolve()
sys.path.insert(0, str(_TRAINING))
from open_compute.prepare_data import TRAIN_MD5, official_train
from wsp_eval.gpu_score import INFERENCE_SHA256, TEST_MD5, read_network, read_test_batch


ROOT = Path(__file__).resolve().parent
LEVELS = {
    "I": "strict_blind",
    "II": "data_only",
    "III": "forward_only_round09",
    "IV": "DIRECT01_round10",
    "V": "OPEN01_round06_fit45k",
}


@torch.no_grad()
def extract(api, network, images):
    features, logits = [], []

    def save_inputs(module, inputs):
        features.append(inputs[0])

    hook = network.fc.register_forward_pre_hook(save_inputs)
    try:
        for batch in images.split(128):
            logits.append(network(api.normalize_rgb8(batch)))
    finally:
        hook.remove()
    return torch.cat(features).double(), torch.cat(logits).double()


def ridge_predict(x_fit, y_fit, x_eval):
    # Fixed penalty on standardized features. Scale and intercept use fit data only.
    mean = x_fit.mean(0)
    scale = x_fit.std(0, unbiased=False).clamp_min(1e-10)
    x = (x_fit - mean) / scale
    y = F.one_hot(y_fit, 10).double()
    regularizer = 0.01 * len(x) * torch.eye(x.shape[1], dtype=x.dtype)
    coef = torch.linalg.solve(x.T @ x + regularizer, x.T @ (y - y.mean(0)))
    return ((x_eval - mean) / scale) @ coef + y.mean(0)


def accuracy(logits, targets):
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite prediction")
    correct = int((logits.argmax(1) == targets).sum())
    return {"correct": correct, "samples": len(targets), "top1": correct / len(targets)}


def compare_heads(api, model, train, test):
    model.eval()
    x_train, _ = extract(api, model, train[0])
    x_test, original_logits = extract(api, model, test[0])
    ridge_logits = ridge_predict(x_train, train[1], x_test)
    return {
        "original": accuracy(original_logits, test[1]),
        "refitted": accuracy(ridge_logits, test[1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path,
                        help="Directory with the six official CIFAR-10 Python batches")
    parser.add_argument("--output", type=Path, default=ROOT / "cifar10_cnn_readout_official_test.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    train = tuple(map(torch.from_numpy, official_train(args.data)))
    test = read_test_batch(args.data / "test_batch")
    api = read_network(_TRAINING / "open_compute/inference.py")
    manifest = json.loads((ROOT / "cifar10_five_cnn_results.json").read_text())
    baseline_dir = _TRAINING / "results"
    baseline = json.loads((baseline_dir / "results.json").read_text())
    checkpoints = {level: manifest["models"][key] for level, key in LEVELS.items()}
    checkpoints["BP"] = dict(checkpoint=str(baseline_dir / baseline["checkpoint"]),
                             checkpoint_sha256=baseline["checkpoint_sha256"])
    results = {
        "dataset": "CIFAR-10",
        "fit": {"split": "official training", "samples": len(train[1]), "batch_md5": TRAIN_MD5},
        "evaluate": {"split": "official test", "samples": len(test[1]), "batch_md5": TEST_MD5},
        "method": "Frozen 256-dimensional inputs to fc. Center and scale on train only. "
                  "Closed-form ridge regression to one-hot labels, unpenalized intercept, "
                  "fixed penalty 0.01 on the mean squared-error objective. No augmentation.",
        "torch_version": str(torch.__version__), "inference_sha256": INFERENCE_SHA256,
        "device": "cpu", "checkpoints": {}, "random_controls": {},
    }
    for level, info in checkpoints.items():
        path = (ROOT / info["checkpoint"]).resolve()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != info["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint mismatch for {level}")
        row = compare_heads(api, api.load_model(path), train, test)
        row.update(checkpoint=os.path.relpath(path, args.output.resolve().parent), checkpoint_sha256=digest,
                   model=LEVELS.get(level, f"BP_epoch_{baseline['epoch']}"))
        results["checkpoints"][level] = row
        print(level, row["original"]["correct"], row["refitted"]["correct"], flush=True)
    # Same untrained feature-extractor seeds as the original readout diagnostic.
    for seed in (11, 12, 13):
        torch.manual_seed(seed)
        row = compare_heads(api, api.Cifar10CNN(), train, test)
        results["random_controls"][str(seed)] = row
        print("random", seed, row["refitted"]["correct"], flush=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
