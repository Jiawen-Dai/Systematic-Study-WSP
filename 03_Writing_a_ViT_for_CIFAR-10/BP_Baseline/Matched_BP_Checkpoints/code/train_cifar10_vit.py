"""Backpropagation baseline for the fixed three-block CIFAR-10 ViT.

Train all parameters from scratch on all 50,000 official CIFAR-10 training images. The AdamW
defaults adapt the SHI-Labs CIFAR ViT-Lite example (200 epochs, 5 warmup,
batch 128, peak LR 5e-4, weight decay 0.03). Optionally apply --crop-flip during training. Evaluate
the official 10,000 test images as validation each epoch to select best.pt.
https://github.com/SHI-Labs/Compact-Transformers/blob/main/examples/main.py
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

RELEASE = Path(__file__).resolve().parent / "CIFAR10-ViT3-Open"
sys.path.insert(0, str(RELEASE))
from vit_weights.gpu_score import INFERENCE_SHA256, read_network, read_test_batch
from vit_weights.prepare_data import TRAIN_MD5, digest, official_train


def make_model(api):
    """Initialize the released network for BP before creating the optimizer."""
    model = api.Cifar10ViT()
    nn.init.xavier_uniform_(model.patch.weight.flatten(1))
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
        elif isinstance(layer, nn.LayerNorm):
            nn.init.ones_(layer.weight)
    # The released constructor already sets every bias to zero.
    return model


def crop_flip(pixels, generator):
    """Apply an independent CIFAR crop and horizontal flip to each uint8 image."""
    padded = F.pad(pixels, (4, 4, 4, 4), value=0)
    n = len(pixels)
    device = pixels.device
    top, left = torch.randint(9, (2, n), device=device, generator=generator)
    windows = padded.unfold(2, 32, 1).unfold(3, 32, 1).permute(0, 2, 3, 1, 4, 5)
    crops = windows[torch.arange(n, device=device), top, left]
    flip = torch.rand(n, device=device, generator=generator) < 0.5
    return torch.where(flip[:, None, None, None], crops.flip((-1,)), crops)


def learning_rate(step, steps, peak):
    warmup = max(1, round(0.025 * steps))
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step + 1 - warmup) / (steps - warmup)
    return peak * (0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2)


@torch.inference_mode()
def measure(model, split, normalize, batch_size):
    model.eval()
    images, labels = split
    correct = torch.zeros((), dtype=torch.long, device=labels.device)
    loss_sum = torch.zeros((), dtype=torch.float64, device=labels.device)
    for pixels, targets in zip(images.split(batch_size), labels.split(batch_size)):
        logits = model(normalize(pixels))
        loss_sum += F.cross_entropy(logits.double(), targets, reduction="sum")
        correct += (logits.argmax(1) == targets).sum()
    if not torch.isfinite(loss_sum).item():
        raise FloatingPointError("Nonfinite evaluation loss")
    count = correct.item()
    return dict(samples=len(labels), correct=count, top1=count / len(labels),
                mean_cross_entropy=loss_sum.item() / len(labels))


def save_weights(model, path):
    temp = path.with_suffix(".tmp")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, temp)
    temp.replace(path)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def train(args):
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    api = read_network(RELEASE / "vit_weights/inference.py")
    images, labels = (torch.from_numpy(a).to(device) for a in official_train(args.data))
    validation = tuple(t.to(device) for t in read_test_batch(args.data / "test_batch"))
    model = make_model(api)
    raw_state = b"".join(v.numpy().astype("<f4", copy=False).tobytes() for v in model.state_dict().values())
    initial_state_sha256 = hashlib.sha256(raw_state).hexdigest()
    model.to(device)
    # Seed the data stream independently of the draws used to initialize the model.
    torch.manual_seed(args.seed)
    decay = [p for p in model.parameters() if p.ndim > 1]
    augment_rng = torch.Generator(device=device).manual_seed(args.seed + 1) if args.crop_flip else None
    no_decay = [p for p in model.parameters() if p.ndim == 1]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    batches = math.ceil(len(labels) / args.batch_size)
    args.output.mkdir(parents=True, exist_ok=False)
    weights = args.output / "programmed.pt"
    best_path = args.output / "best.pt"
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(architecture="Cifar10ViT", parameters=sum(p.numel() for p in model.parameters()),
                  inference_sha256=INFERENCE_SHA256, training_batch_md5=list(TRAIN_MD5),
                  initial_state_sha256=initial_state_sha256,
                  initialization="Xavier uniform, unit LayerNorm, zero bias",
                  optimizer="AdamW", betas=[0.9, 0.999], eps=1e-8,
                  schedule="2.5% linear warmup, cosine to 1% of peak",
                  augmentation="4-pixel black pad, random 32x32 crop, horizontal flip p=0.5" if args.crop_flip else None,
                  smoothing=0.0, objective="hard-label cross-entropy",
                  normalization="RGB / 127.5 - 1",
                  precision="float32", train_samples=len(labels), updates_per_epoch=batches,
                  selection="highest validation top1 after each epoch, earliest tie",
                  validation_source="official CIFAR-10 test_batch", validation_samples=len(validation[1]),
                  best_checkpoint=best_path.name, final_checkpoint=weights.name,
                  torch_version=str(torch.__version__),
                  hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else device.type)
    write_json(args.output / "config.json", config)

    best_epoch, best_correct = 0, -1
    with (args.output / "epochs.jsonl").open("x", buffering=1) as history:
        for epoch in range(1, args.epochs + 1):
            model.train()
            loss_sum = torch.zeros((), dtype=torch.float64, device=device)
            order = torch.randperm(len(labels), device=device)
            for i, idx in enumerate(order.split(args.batch_size)):
                step = (epoch - 1) * batches + i
                lr = learning_rate(step, args.epochs * batches, args.lr)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                pixels = images[idx]
                if args.crop_flip:
                    pixels = crop_flip(pixels, augment_rng)
                logits = model(api.normalize_rgb8(pixels))
                loss = F.cross_entropy(logits, labels[idx])
                loss.backward()
                optimizer.step()
                loss_sum += loss.detach().double() * len(idx)
            metrics = measure(model, validation, api.normalize_rgb8, args.batch_size)
            if metrics["correct"] > best_correct:
                save_weights(model, best_path)
                best_epoch, best_correct = epoch, metrics["correct"]
            row = {"epoch": epoch, "train_objective": loss_sum.item() / len(labels), "lr": lr,
                   "validation": metrics, "best_epoch": best_epoch}
            line = json.dumps(row, allow_nan=False)
            history.write(line + "\n")
            print(line, flush=True)

    save_weights(model, weights)
    best_model = api.load_model(best_path).to(device)
    best_validation = measure(best_model, validation, api.normalize_rgb8, args.batch_size)
    if best_validation["correct"] != best_correct:
        raise RuntimeError("Reloaded best checkpoint did not reproduce the validation accuracy")
    result = {"selected_epoch": best_epoch, "checkpoint": best_path.name, "checkpoint_sha256": digest(best_path),
              "train": measure(best_model, (images, labels), api.normalize_rgb8, args.batch_size),
              "validation": best_validation, "validation_source": config["validation_source"],
              "final": {"epoch": args.epochs, "checkpoint": weights.name,
                        "checkpoint_sha256": digest(weights), "validation": metrics}}
    write_json(args.output / "results.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Official cifar-10-batches-py directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4, help="Peak learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--crop-flip", action="store_true", help="Random crop and horizontal flip on training images")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not (0 < args.lr < math.inf):
        parser.error("epochs, batch size and peak learning rate must be positive and finite")
    if not 0 <= args.weight_decay < math.inf:
        parser.error("expected finite weight decay >= 0")
    train(args)


if __name__ == "__main__":
    main()
