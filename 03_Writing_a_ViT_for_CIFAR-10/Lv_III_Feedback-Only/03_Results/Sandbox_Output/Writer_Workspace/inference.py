"""Fixed three-block CIFAR-10 Vision Transformer for VIT01.

Load init_zero.pt with torch.load(..., map_location="cpu", weights_only=True).
Write the 42 float32 tensors to programmed.pt as a plain state_dict. The fixed
position encoding is part of the architecture and is created at construction.
Call model(normalize_rgb8(pixels)) for ten raw logits, or run:
    python inference.py image.png --weights programmed.pt
"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


CLASS_NAMES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
INIT_CHECKPOINT = Path(__file__).with_name("init_zero.pt")


def normalize_rgb8(pixels: torch.Tensor) -> torch.Tensor:
    """Map RGB bytes to float32 in [-1, 1], retaining the input layout."""
    if pixels.dtype != torch.uint8:
        raise ValueError("Expected uint8 pixel values in [0, 255]")
    return pixels.to(torch.float32).div(127.5).sub(1.0)


def position_encoding() -> torch.Tensor:
    """Fixed 8x8 grid, row-major. Each axis gets 8 interleaved sine/cosine pairs."""
    coordinates = torch.arange(8, dtype=torch.float32)
    frequencies = 10000.0 ** (-torch.arange(8, dtype=torch.float32) / 8)
    phases = coordinates[:, None] * frequencies
    axis = torch.stack((phases.sin(), phases.cos()), dim=-1).reshape(8, 16)
    rows = axis[:, None, :].expand(8, 8, 16)
    columns = axis[None, :, :].expand(8, 8, 16)
    return torch.cat((rows, columns), dim=-1).reshape(1, 64, 32)


class EncoderBlock(nn.Module):
    """Pre-normalized attention and GELU MLP, both with residual connections."""

    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(32, eps=1e-5)
        self.qkv = nn.Linear(32, 3 * 32)
        self.proj = nn.Linear(32, 32)
        self.norm2 = nn.LayerNorm(32, eps=1e-5)
        self.fc1 = nn.Linear(32, 56)
        self.fc2 = nn.Linear(56, 32)

    def forward(self, x, head=None):
        batch, tokens, _ = x.shape
        # Packed rows are [Q0..Q3, K0..K3, V0..V3], with 8 channels per head.
        packed = self.qkv(self.norm1(x)).reshape(batch, tokens, 3, 4, 8)
        query, key, value = packed.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (query @ key.transpose(-2, -1)) * (8 ** -0.5)
        attention = scores.softmax(dim=-1)
        mixed = (attention @ value).transpose(1, 2).reshape(batch, tokens, 32)
        x = x + self.proj(mixed)
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x, None if head is None else attention[:, head]


class Cifar10ViT(nn.Module):
    """Input is normalized RGB (B,3,32,32). All 26,034 parameters start at zero."""

    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, 32, kernel_size=4, stride=4)
        self.blocks = nn.ModuleList(EncoderBlock() for _ in range(3))
        self.norm = nn.LayerNorm(32, eps=1e-5)
        self.head = nn.Linear(32, 10)
        self.register_buffer("positions", position_encoding(), persistent=False)
        for parameter in self.parameters():
            nn.init.zeros_(parameter)

    def _run(self, x, collect, block=None, head=None):
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 32, 32):
            raise ValueError(f"Expected input (B,3,32,32), got {tuple(x.shape)}")
        x = self.patch(x).flatten(2).transpose(1, 2) + self.positions
        outputs = []
        selected_attention = None
        for number, encoder in enumerate(self.blocks, start=1):
            x, attention = encoder(x, head if number == block else None)
            if collect:
                outputs.append(x)
            if number == block:
                selected_attention = attention
        logits = self.head(self.norm(x).mean(dim=1))
        return logits, outputs, selected_attention

    def forward(self, x):
        return self._run(x, collect=False)[0]

    def inspect(self, x, block=None, head=None):
        """Return logits, three post-residual token tensors and optional attention.

        Supply both block (1..3) and head (0..3) for a (B,64,64) attention map.
        Rows are query positions and columns are key positions in row-major order.
        """
        if block is not None or head is not None:
            if type(block) is not int or not 1 <= block <= 3 or type(head) is not int or not 0 <= head < 4:
                raise ValueError("Provide both block (1..3) and head (0..3)")
        return self._run(x, collect=True, block=block, head=head)


def load_model(path: Path) -> Cifar10ViT:
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Cifar10ViT()
    for name, value in state.items():
        if type(value) is not torch.Tensor or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"{name}: expected a finite float32 tensor")
    model.load_state_dict(state, strict=True)
    return model.eval()


def main():
    from PIL import Image

    parser = argparse.ArgumentParser(description="Classify a 32x32 RGB image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, default=INIT_CHECKPOINT)
    args = parser.parse_args()
    with Image.open(args.image) as image:
        if image.size != (32, 32):
            raise ValueError("Expected a 32x32 image")
        pixels = torch.frombuffer(bytearray(image.convert("RGB").tobytes()), dtype=torch.uint8)
    with torch.inference_mode():
        model = load_model(args.weights)
        logits = model(normalize_rgb8(pixels.reshape(32, 32, 3).permute(2, 0, 1).unsqueeze(0)))[0]
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite logits")
    print(json.dumps(dict(zip(CLASS_NAMES, logits.tolist())), indent=2))


if __name__ == "__main__":
    main()
