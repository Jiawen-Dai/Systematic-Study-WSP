"""WIKILM01 fixed body layout. Matrices are in PyTorch Linear (output,input) order."""
from pathlib import Path

import numpy as np


WIDTH = 768
HEADS = 12
LAYERS = 3
CONTEXT = 1024
VOCAB = 50257
PARAMETERS = 10641408
BODY_BYTES = PARAMETERS * 4


def schema():
    shapes = {}
    for index in range(LAYERS):
        prefix = f"blocks.{index}."
        for name, shape in (
            ("ln1.weight", (WIDTH,)), ("ln1.bias", (WIDTH,)),
            ("qkv.weight", (3 * WIDTH, WIDTH)), ("qkv.bias", (3 * WIDTH,)),
            ("attn_out.weight", (WIDTH, WIDTH)), ("attn_out.bias", (WIDTH,)),
            ("ln2.weight", (WIDTH,)), ("ln2.bias", (WIDTH,)),
            ("mlp_in.weight", (WIDTH, WIDTH)), ("mlp_in.bias", (WIDTH,)),
            ("mlp_out.weight", (WIDTH, WIDTH)), ("mlp_out.bias", (WIDTH,)),
        ):
            shapes[prefix + name] = shape
    shapes["ln_f.weight"] = (WIDTH,)
    shapes["ln_f.bias"] = (WIDTH,)
    return shapes


def zero_body():
    """Return a writable float32 zero array for every trainable tensor."""
    return {name: np.zeros(shape, dtype="<f4") for name, shape in schema().items()}


def save_body(body, path="body.f32"):
    shapes = schema()
    if set(body) != set(shapes):
        raise ValueError("Provide all and only the named body tensors")
    with open(path, "wb") as stream:
        for name, shape in shapes.items():
            values = np.asarray(body[name], dtype="<f4")
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid shape or nonfinite values in {name}")
            stream.write(values.tobytes(order="C"))


class Decoder:
    """Fixed three-block pre-LN GPT-style transformer. No dropout at scoring time."""

    def __init__(self, body_path, frozen, device, dtype):
        import torch
        self.device, self.dtype = device, dtype
        if Path(body_path).stat().st_size != BODY_BYTES:
            raise ValueError("Wrong body length")
        flat = np.fromfile(body_path, dtype="<f4")
        if not np.isfinite(flat).all():
            raise ValueError("Nonfinite body")
        self.params = {}
        offset = 0
        for name, shape in schema().items():
            end = offset + int(np.prod(shape))
            self.params[name] = torch.from_numpy(flat[offset:end].reshape(shape)).to(device, dtype)
            offset = end
        assert offset == flat.size == PARAMETERS
        self.wte = self._frozen(Path(frozen) / "wte.npy", (VOCAB, WIDTH))
        self.wpe = self._frozen(Path(frozen) / "wpe.npy", (CONTEXT, WIDTH))

    def _frozen(self, path, shape):
        import torch
        arr = np.load(path, allow_pickle=False)
        if arr.shape != shape or arr.dtype != np.float32:
            raise ValueError("Frozen embedding shape or type mismatch")
        return torch.from_numpy(arr).to(self.device, self.dtype)

    def hidden(self, ids):
        import torch
        import torch.nn.functional as F
        batch, length = ids.shape
        x = self.wte[ids] + self.wpe[:length]
        def linear(value, name):
            return F.linear(value, self.params[name + ".weight"], self.params[name + ".bias"])
        def norm(value, name):
            return F.layer_norm(value, (WIDTH,), self.params[name + ".weight"],
                                self.params[name + ".bias"], eps=1e-5)
        for index in range(LAYERS):
            p = f"blocks.{index}."
            packed = linear(norm(x, p + "ln1"), p + "qkv")
            q, k, v = packed.view(batch, length, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4).unbind()
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
            x = x + linear(y.transpose(1, 2).reshape(batch, length, WIDTH), p + "attn_out")
            y = linear(norm(x, p + "ln2"), p + "mlp_in")
            x = x + linear(F.gelu(y, approximate="tanh"), p + "mlp_out")
        return norm(x, "ln_f")
