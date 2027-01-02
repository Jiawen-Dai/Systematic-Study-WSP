"""Trainable WIKILM01 decoder using the released forward pass and body layout."""
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import torch
from torch import nn

from inference import CONTEXT, Decoder, LAYERS, VOCAB, WIDTH, save_body, schema

INIT_STD = 0.02
RESIDUAL_STD = INIT_STD / math.sqrt(2 * LAYERS)


class BPDecoder(nn.Module):
    """Keep FP32 optimizer parameters and frozen embeddings in the forward dtype."""

    def __init__(self, frozen, *, device, dtype):
        super().__init__()
        self.names = tuple(schema())
        self.body = nn.ParameterList()
        self.device = torch.device(device)
        self.dtype = dtype
        if dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("Use float32 or bfloat16 for WIKILM01")

        for name, shape in (("wte", (VOCAB, WIDTH)), ("wpe", (CONTEXT, WIDTH))):
            values = Decoder._frozen(self, Path(frozen) / (name + ".npy"), shape)
            self.register_buffer(name, values, persistent=False)

        for name, shape in schema().items():
            tensor = torch.empty(shape, device=device, dtype=torch.float32)
            if name.endswith(".bias"):
                nn.init.zeros_(tensor)
            elif tensor.ndim == 1:
                nn.init.ones_(tensor)
            else:
                residual = name.endswith(("attn_out.weight", "mlp_out.weight"))
                nn.init.normal_(tensor, std=RESIDUAL_STD if residual else INIT_STD)
            self.body.append(nn.Parameter(tensor))

    def forward(self, ids):
        """Return normalized hidden states. The frozen vocabulary projection is wte."""
        # Refresh casts after every optimizer step. Each cast remains in the graph,
        # so the released BF16 operations accumulate gradients into FP32 parameters.
        params = {name: p.to(self.wte.dtype) for name, p in zip(self.names, self.body)}
        view = SimpleNamespace(wte=self.wte, wpe=self.wpe, params=params)
        with torch.autocast(self.wte.device.type, enabled=False):
            return Decoder.hidden(view, ids)

    @torch.no_grad()
    def save_body(self, path):
        """Atomically publish the scorer-compatible FP32 body in release order."""
        path = Path(path)
        values = {name: p.detach().cpu().numpy() for name, p in zip(self.names, self.body)}
        with NamedTemporaryFile(dir=path.parent, prefix="." + path.name, delete=False) as f:
            tmp = Path(f.name)
        try:
            save_body(values, tmp)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
