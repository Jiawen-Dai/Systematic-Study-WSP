"""Reconstruct the seed-matched CNN initialization and evaluate it on CIFAR-10."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import sys
_TRAINING = (Path(__file__).resolve().parent / '../Original_Training/adamw-3407-test-best.v48b9EbJ').resolve()
sys.path.insert(0, str(_TRAINING))
from open_compute.prepare_data import TRAIN_MD5, official_train
from train_cifar10_bp import INFERENCE, measure
from wsp_eval.gpu_score import read_network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path,
                        help="Directory containing the five official CIFAR-10 training batches.")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("epoch_zero.json"))
    args = parser.parse_args()
    config = json.loads((_TRAINING / "results/config.json").read_text())
    if config["training_batch_md5"] != list(TRAIN_MD5):
        raise ValueError("Configured training batches differ from the official batches.")
    api = read_network(INFERENCE)
    images, labels = official_train(args.data)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    # The original training code constructs Cifar10CNN on CPU before transferring it to CUDA.
    torch.manual_seed(config["seed"])
    model = api.Cifar10CNN()
    weights = b"".join(t.contiguous().numpy().astype("<f4", copy=False).tobytes()
                       for t in model.state_dict().values())
    metrics = measure(model, api.normalize_rgb8(torch.from_numpy(images)), torch.from_numpy(labels))
    result = {
        "epoch": 0,
        **metrics,
        "source": "Seed-matched CPU reconstruction of the initialization. Epoch 0 was not logged.",
        "seed": config["seed"],
        "device": "cpu",
        "torch_version": str(torch.__version__),
        "original_run_torch_version": config["torch_version"],
        "original_run_evaluation_device": config["gpu_name"],
        "reconstructed_tensor_sha256": hashlib.sha256(weights).hexdigest(),
        "inference_sha256": config["inference_sha256"],
        "verified_train_batch_md5": list(TRAIN_MD5),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
