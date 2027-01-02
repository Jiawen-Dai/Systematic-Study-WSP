"""Inspect a supplied Decoder on a training window using the pinned inference equations."""
import torch
import torch.nn.functional as F

from inference import CONTEXT, HEADS, LAYERS, WIDTH


@torch.inference_mode()
def trace_hidden(model, ids):
    """Return final hidden states and named intermediate tensors; ids has shape [batch, time]."""
    batch, length = ids.shape
    if not 1 <= length <= CONTEXT:
        raise ValueError("A diagnostic window must contain 1 to 1024 tokens")

    def linear(x, name):
        return F.linear(x, model.params[name + ".weight"], model.params[name + ".bias"])

    def norm(x, name):
        return F.layer_norm(x, (WIDTH,), model.params[name + ".weight"],
                            model.params[name + ".bias"], eps=1e-5)

    x = model.wte[ids] + model.wpe[:length]
    signals = {"input": x}
    for i in range(LAYERS):
        p = f"blocks.{i}."
        signals[p + "ln1"] = norm(x, p + "ln1")
        packed = linear(signals[p + "ln1"], p + "qkv")
        q, k, v = packed.view(batch, length, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4).unbind()
        signals[p + "q"], signals[p + "k"], signals[p + "v"] = q, k, v
        heads = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        signals[p + "heads"] = heads
        branch = linear(heads.transpose(1, 2).reshape(batch, length, WIDTH), p + "attn_out")
        signals[p + "attn_out"] = branch
        x = x + branch
        signals[p + "post_attn"] = x
        signals[p + "ln2"] = norm(x, p + "ln2")
        hidden = F.gelu(linear(signals[p + "ln2"], p + "mlp_in"), approximate="tanh")
        signals[p + "gelu"] = hidden
        branch = linear(hidden, p + "mlp_out")
        signals[p + "mlp_out"] = branch
        x = x + branch
        signals[p + "post_mlp"] = x
    return norm(x, "ln_f"), signals
