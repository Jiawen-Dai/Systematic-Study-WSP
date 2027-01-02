"""Fixed CIFAR-10 network for weight-space programming (PyTorch + Pillow).

Weight-writing interface (run from this folder):
    state = torch.load("init_zero.pt", map_location="cpu", weights_only=True)
    # Fill the eight float32 tensors in state, then save a new file:
    torch.save(state, "programmed.pt")

Inference:
    python inference.py image.png --weights programmed.pt

Input files must be 32x32. Tensor callers can use normalize_rgb8() on a
uint8 batch in NCHW order, then call model(batch) for ten raw class logits.
"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn


CLASS_NAMES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
INIT_CHECKPOINT = Path(__file__).with_name("init_zero.pt")


class Cifar10CNN(nn.Module):
    """Input: normalized RGB, (N, 3, 32, 32). Output: logits, (N, 10)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.quadrants = nn.AvgPool2d(kernel_size=4, stride=4)
        self.fc = nn.Linear(64 * 2 * 2, len(CLASS_NAMES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1:] != (3, 32, 32):
            raise ValueError(f"Expected input (N, 3, 32, 32), got {tuple(x.shape)}")
        x = self.pool(self.conv1(x).relu())     # (N, 16, 16, 16)
        x = self.pool(self.conv2(x).relu())     # (N, 32, 8, 8)
        x = self.conv3(x).relu()                # (N, 64, 8, 8)
        x = self.quadrants(x)                   # (N, 64, 2, 2)
        # fc column 4*c + 2*r + s reads channel c, quadrant (row r, col s).
        return self.fc(x.flatten(start_dim=1))


def normalize_rgb8(pixels: torch.Tensor) -> torch.Tensor:
    """Convert RGB bytes to float32 in [-1, 1], preserving layout and device."""
    if pixels.dtype != torch.uint8:
        raise ValueError("Expected uint8 pixel values in [0, 255]")
    return pixels.to(torch.float32).div(127.5).sub(1.0)


def load_image(path: Path) -> torch.Tensor:
    from PIL import Image

    with Image.open(path) as image:
        if image.size != (32, 32):
            raise ValueError(f"Expected a 32x32 image, got {image.size} at {path}")
        data = bytearray(image.convert("RGB").tobytes())
    pixels = torch.frombuffer(data, dtype=torch.uint8).reshape(32, 32, 3)
    return normalize_rgb8(pixels.permute(2, 0, 1).unsqueeze(0))


def load_model(path: Path) -> Cifar10CNN:
    """Load a plain state_dict. All eight tensors must be finite float32."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Cifar10CNN()
    for name, value in state.items():
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
            raise ValueError(f"{name}: expected a float32 tensor")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name}: checkpoint contains NaN or infinity")
    model.load_state_dict(state, strict=True)
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description="Classify a 32x32 image with the fixed CIFAR-10 CNN.")
    parser.add_argument("image", type=Path, help="32x32 RGB image file")
    parser.add_argument("--weights", type=Path, default=INIT_CHECKPOINT, help="plain PyTorch state_dict")
    args = parser.parse_args()
    model = load_model(args.weights)
    with torch.inference_mode():
        logits = model(load_image(args.image))[0]
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite logits. Check the scale of the programmed weights.")
    scores = dict(zip(CLASS_NAMES, logits.tolist()))
    # Report every tied winner so the zero checkpoint does not predict airplane.
    best_score = max(scores.values())
    top_classes = [label for label, score in scores.items() if score == best_score]
    print(json.dumps({"top_classes": top_classes, "logits": scores}, indent=2))


if __name__ == "__main__":
    main()
