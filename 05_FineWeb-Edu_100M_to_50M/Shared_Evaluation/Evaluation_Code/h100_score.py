"""Score the sealed FineWeb-Edu student on every next-token target in shard 139.

CUDA_VISIBLE_DEVICES selects the H100s. --max-targets restricts an organizer
smoke check to a prefix of the same verified file.
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F


SHARD_TOKENS = 241_803_606
SHARD_SHA256 = "641d6207869a1214fa7b69cbc71fdbaf32b0c91c53f7eedcb58a8620b7c778e0"
ASSET_HASHES = {
    "architecture.py": "11a741b0a79a50bb91b9ca7a9ec4b9fc5d9a4326017d681cca908fe4495742a3",
    "student_config.json": "10f6ff48e80cd8f5a5512208ae7a5336fea7781770bcdb0b4b47188da78f9571",
    "student_embedding.npy": "3a79a679975e82c15bf46db8d1a48a2cf9017e4cfa33a78ebd01550e6cb37559",
}
CONTEXT = 2048
BATCH_WINDOWS = 8
PROJECTION_ROWS = 1024


def verify_file(path, expected_hash):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    if h.hexdigest() != expected_hash:
        raise ValueError(f"Unexpected SHA-256 for {path}")


def load_model(assets, body, device):
    architecture = assets / "architecture.py"
    module = types.ModuleType("fineweb_trusted_architecture")
    sys.modules[module.__name__] = module
    exec(compile(architecture.read_bytes(), str(architecture), "exec"), module.__dict__)
    config = module.TransformerConfig.from_dict(json.loads((assets / "student_config.json").read_text()))
    model = module.CausalTransformerLM(config)
    with np.load(body, allow_pickle=False) as archive:
        state = {key: torch.from_numpy(archive[key]) for key in archive.files}
    embedding = torch.from_numpy(np.load(assets / "student_embedding.npy", allow_pickle=False))
    state["token_embedding.weight"] = state["lm_head.weight"] = embedding
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def target_batches(start, stop):
    """Yield batches covering target indices start+1 through stop, inclusive."""
    while start < stop:
        remaining = stop - start
        rows = max(1, min(BATCH_WINDOWS, remaining // CONTEXT))
        width = min(CONTEXT, remaining)
        yield start, rows, width
        start += rows * width


@torch.no_grad()
def score_rank(rank, workers, args, targets, results):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA inference is required")
    model = load_model(args.assets, args.body, device)
    tokens = np.memmap(args.tokens, dtype="<u4", mode="r")
    blocks = (targets + CONTEXT - 1) // CONTEXT
    start = (blocks * rank // workers) * CONTEXT
    stop = min((blocks * (rank + 1) // workers) * CONTEXT, targets)
    nll = torch.zeros((), dtype=torch.float64, device=device)
    scored = 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for offset, rows, width in target_batches(start, stop):
            count = rows * width
            # The final ID is the last label here and the first input in the next batch.
            ids = torch.from_numpy(tokens[offset:offset + count + 1].astype(np.int64)).to(device)
            inputs = ids[:-1].view(rows, width)
            labels = ids[1:]
            hidden = model.embedding_dropout(model.token_embedding(inputs))
            for block in model.blocks:
                hidden = block(hidden)
            features = model.final_norm(hidden).flatten(0, 1)
            for pos in range(0, count, PROJECTION_ROWS):
                end = min(pos + PROJECTION_ROWS, count)
                logits = model.lm_head(features[pos:end])
                losses = F.cross_entropy(logits.float(), labels[pos:end], reduction="none")
                nll += losses.sum(dtype=torch.float64)
            scored += count
    if scored != stop - start:
        raise RuntimeError("Incorrect partition target count")
    results.put((rank, scored, nll.item()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--tokens", required=True, type=Path)
    parser.add_argument("--max-targets", type=int, help="Limit organizer smoke checks to this many targets")
    args = parser.parse_args()
    targets = SHARD_TOKENS - 1 if args.max_targets is None else args.max_targets
    if not 1 <= targets < SHARD_TOKENS:
        parser.error("Target count is outside shard 139")
    if args.tokens.stat().st_size != SHARD_TOKENS * 4:
        raise ValueError("Incorrect shard 139 byte count")
    verify_file(args.tokens, SHARD_SHA256)
    for name, digest in ASSET_HASHES.items():
        verify_file(args.assets / name, digest)
    workers = min(torch.cuda.device_count(), (targets + CONTEXT - 1) // CONTEXT)
    if not workers:
        raise RuntimeError("No CUDA device is visible to the scorer")
    results = mp.get_context("spawn").SimpleQueue()
    worker_args = (workers, args, targets, results)
    if workers == 1:
        score_rank(0, *worker_args)
    else:
        torch.multiprocessing.spawn(score_rank, args=worker_args, nprocs=workers, join=True)
    parts = sorted(results.get() for _ in range(workers))
    if sum(n for _, n, _ in parts) != targets:
        raise RuntimeError("Incorrect full-score target count")
    mean = math.fsum(total for _, _, total in parts) / targets
    finite = math.isfinite(mean)
    try:
        ppl = math.exp(mean) if finite else None
    except OverflowError:
        ppl = None
    report = dict(mean_nll=mean if finite else None, ppl=ppl, targets=targets)
    if ppl is None:
        report["score_status"] = "numeric_overflow"
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
