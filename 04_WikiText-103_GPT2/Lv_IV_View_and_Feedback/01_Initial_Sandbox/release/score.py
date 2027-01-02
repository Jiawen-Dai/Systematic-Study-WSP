"""Score the next true token at every position after the first in an ordered stream."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from inference import CONTEXT, Decoder


STRIDE = 512
PRECISION = "bf16 transformer and vocabulary projection, fp32 cross entropy, fp64 token sum"


def batches(count, context=CONTEXT, stride=STRIDE, batch_size=8):
    """Yield [(window start, window end, first target offset), ...]."""
    if count < 2 or not 1 <= stride < context or batch_size < 1:
        raise ValueError("Invalid corpus or sliding-window settings")
    first_end = min(context, count)
    yield [(0, first_end, 1)]
    start, previous, batch = stride, first_end, []
    while previous < count:
        end = min(start + context, count)
        batch.append((start, end, previous - start))
        if len(batch) == batch_size or end == count:
            yield batch
            batch = []
        previous, start = end, start + stride


@torch.inference_mode()
def evaluate(body, frozen, tokens_file, device="cuda:0", *, batch_size=8):
    tokens = np.load(tokens_file, mmap_mode="r", allow_pickle=False)
    if tokens.ndim != 1 or tokens.dtype != np.uint16:
        raise ValueError("Expected a uint16 token stream")
    dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
    model = Decoder(body, frozen, device, dtype)
    total = torch.zeros((), dtype=torch.float64, device=device)
    n = 0
    for windows in batches(len(tokens), batch_size=batch_size):
        length = max(end - start for start, end, _ in windows)
        ids_np = np.zeros((len(windows), length), dtype=np.int64)
        for i, (start, end, _) in enumerate(windows):
            ids_np[i, :end-start] = tokens[start:end]
        ids = torch.from_numpy(ids_np).to(device)
        h = model.hidden(ids)
        features, labels = [], []
        for i, (start, end, lo) in enumerate(windows):
            features.append(h[i, lo - 1:end-start-1])
            labels.append(ids[i, lo:end-start])
        scored = torch.cat(features)
        targets = torch.cat(labels)
        for x, y in zip(scored.split(1024), targets.split(1024)):
            logits = F.linear(x, model.wte)
            per_token = F.cross_entropy(logits.float(), y, reduction="none")
            total += per_token.sum(dtype=torch.float64)
        n += targets.numel()
    if n != len(tokens) - 1:
        raise RuntimeError("Sliding-window target coverage mismatch")
    loss = total.item() / n
    if not math.isfinite(loss) or loss > math.log(float.fromhex("0x1.fffffffffffffp+1023")):
        return {"ppl": None, "scored_tokens": n}
    return {"ppl": math.exp(loss), "scored_tokens": n}
