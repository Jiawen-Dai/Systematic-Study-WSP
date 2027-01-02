"""Replay through epoch 92, requiring the previous A100 prefix to match."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from open_compute.prepare_data import TRAIN_MD5, official_train
from wsp_eval.gpu_score import INFERENCE_SHA256, TEST_MD5, read_network, read_test_batch


EPOCHS = 92
BATCH_SIZE = 128
LEARNING_RATE = 3e-4
BETAS = (0.9, 0.999)
EPS = 1e-8
WEIGHT_DECAY = 0.01
SEED = 3407
INFERENCE = Path(__file__).resolve().parent / "open_compute" / "inference.py"


def hard_label_ce(logits, targets):
    return -logits.log_softmax(dim=1).gather(1, targets[:, None]).squeeze(1)


def augment_train_batch(images, rng):
    # Black RGB padding is -1 after the frozen input normalization.
    padded = F.pad(images, (4, 4, 4, 4), value=-1.0)
    n, _, height, width = images.shape
    top, left = torch.randint(9, (2, n), device=images.device, generator=rng)
    windows = padded.unfold(2, height, 1).unfold(3, width, 1).permute(0, 2, 3, 1, 4, 5)
    crops = windows[torch.arange(n, device=images.device), top, left]
    flip = torch.rand(n, device=images.device, generator=rng) < 0.5
    return torch.where(flip[:, None, None, None], crops.flip((-1,)), crops)


@torch.inference_mode()
def measure(model, images, labels):
    """Evaluate one fixed set of weights. Images are already normalized."""
    model.eval()
    loss_sum = torch.zeros((), dtype=torch.float64, device=images.device)
    correct = torch.zeros((), dtype=torch.int64, device=images.device)
    for pixels, targets in zip(images.split(BATCH_SIZE), labels.split(BATCH_SIZE)):
        logits = model(pixels)
        loss_sum += hard_label_ce(logits.double(), targets).sum()
        correct += (logits.argmax(1) == targets).sum()
    if not torch.isfinite(loss_sum).item():
        raise FloatingPointError("Nonfinite cross-entropy")
    n = len(labels)
    n_correct = correct.item()
    return {"samples": n, "correct": n_correct, "top1": n_correct / n,
            "mean_cross_entropy": loss_sum.item() / n}


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save_weights(model, path):
    temp = path.with_suffix(".tmp")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, temp)
    temp.replace(path)


def tensor_hash(model):
    digest = hashlib.sha256()
    for tensor in model.state_dict().values():
        digest.update(tensor.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes())
    return digest.hexdigest()


def train(data_dir, output, gpu):
    reference = (Path(__file__).resolve().parents[1] / "reference_a100_epochs.jsonl")
    prefix = [json.loads(line) for line in reference.read_text().splitlines()]
    if [r["epoch"] for r in prefix] != [1, 2]:
        raise ValueError("Expected reference A100 epochs 1 and 2")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    device = torch.device("cuda", gpu)
    torch.cuda.set_device(device)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)

    api = read_network(INFERENCE)
    raw_images, raw_labels = official_train(data_dir)
    images = api.normalize_rgb8(torch.from_numpy(raw_images).to(device))
    labels = torch.from_numpy(raw_labels).to(device)
    del raw_images, raw_labels
    model = api.Cifar10CNN().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY
    )
    data_rng = torch.Generator(device=device).manual_seed(SEED)
    output.mkdir(parents=True, exist_ok=False)
    config = {
        "architecture": "Cifar10CNN", "inference_sha256": INFERENCE_SHA256,
        "parameters": sum(p.numel() for p in model.parameters()),
        "initialization": "PyTorch Conv2d and Linear defaults", "seed": SEED,
        "optimizer": type(optimizer).__name__, "learning_rate": LEARNING_RATE, "schedule": "constant",
        "betas": BETAS, "eps": EPS, "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "train_samples": len(labels),
        "updates_per_epoch": (len(labels) + BATCH_SIZE - 1) // BATCH_SIZE,
        "train_order": "shuffle without replacement each epoch, keep last batch",
        "objective": "hard-label cross-entropy",
        "augmentation": "Training only: per-image random 32x32 crop with 4-pixel black padding, then horizontal flip with p=0.5",
        "normalization": "RGB / 127.5 - 1", "label_smoothing": 0,
        "training_precision": "float32", "tf32": False, "deterministic_algorithms": True,
        "reported_ce": "mean negative log probability, natural log, float64 reduction, no penalty",
        "checkpoint_selection": "Every completed epoch, no selection by score",
        "initial_tensor_sha256": tensor_hash(model),
        "cudnn_version": torch.backends.cudnn.version(),
        "training_batch_md5": list(TRAIN_MD5),
        "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
        "device": str(device), "gpu_name": torch.cuda.get_device_name(device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    write_json(output / "config.json", config)
    test_images, test_labels = read_test_batch(data_dir / "test_batch")
    test_images = api.normalize_rgb8(test_images.to(device))
    test_labels = test_labels.to(device)
    saved = []
    with (output / "epochs.jsonl").open("x", buffering=1) as history:
        for epoch in range(1, EPOCHS + 1):
            model.train()
            order = torch.randperm(len(labels), device=device, generator=data_rng)
            for indices in order.split(BATCH_SIZE):
                optimizer.zero_grad(set_to_none=True)
                pixels = augment_train_batch(images.index_select(0, indices), data_rng)
                logits = model(pixels)
                loss = hard_label_ce(logits, labels.index_select(0, indices)).mean()
                loss.backward()
                optimizer.step()
            record = {"epoch": epoch, "train": measure(model, images, labels),
                      "test": measure(model, test_images, test_labels)}
            path = output / f"epoch_{epoch:03d}.pt"
            save_weights(model, path)
            record.update(step=epoch * config["updates_per_epoch"], checkpoint=path.name,
                          checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          tensor_sha256=tensor_hash(model))
            saved.append(record)
            row = json.dumps(record, allow_nan=False)
            history.write(row + "\n")
            print(row, flush=True)
            if epoch <= len(prefix):
                for key in ("tensor_sha256", "train", "test", "step"):
                    if record[key] != prefix[epoch - 1][key]:
                        raise RuntimeError(f"A100 prefix mismatch at epoch {epoch} for {key}")
                print(f"PREFIX_VERIFIED {epoch}", flush=True)

    # Store the optimizer and RNG states separately from the inference weights.
    resume = output / f"resume_{EPOCHS:03d}.pt"
    temp = resume.with_suffix(".tmp")
    torch.save({"epoch": EPOCHS, "step": saved[-1]["step"],
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(), "data_rng": data_rng.get_state(),
                "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device)}, temp)
    temp.replace(resume)
    for record in saved:
        path = output / record["checkpoint"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint hash mismatch for {path}")
    # Check the fixed target after the last optimizer step.
    for record in saved[-1:]:
        restored = api.load_model(output / record["checkpoint"]).to(device)
        if (tensor_hash(restored) != record["tensor_sha256"]
                or measure(restored, images, labels) != record["train"]
                or measure(restored, test_images, test_labels) != record["test"]):
            raise RuntimeError(f"Failed reload verification: {record['checkpoint']}")
    write_json(output / "results.json", {
        "epoch": EPOCHS, "final": saved[-1], "reload_verified": True, "prefix_verified": [1, 2],
        "all_file_hashes_verified": True, "resume": resume.name,
        "resume_sha256": hashlib.sha256(resume.read_bytes()).hexdigest(),
        "inference_sha256": INFERENCE_SHA256, "test_batch_md5": TEST_MD5,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Official cifar-10-batches-py directory")
    parser.add_argument("--output", required=True, type=Path, help="New directory for this run")
    parser.add_argument("--gpu", default=0, type=int, help="Index within CUDA-visible devices")
    args = parser.parse_args()
    train(args.data, args.output, args.gpu)


if __name__ == "__main__":
    main()
