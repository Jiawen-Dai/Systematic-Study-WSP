"""Train the written WIKILM01 body from step zero for the remaining BP token budget.

--matched-step K sets the budget to the full run's target count minus the
targets consumed by the first K baseline updates. Start with fresh AdamW and
the baseline's first batch. Fit warmup and cosine decay to the optimizer
updates needed to consume that exact budget.
"""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from bp_data import open_train_stream
from bp_evaluate import VALIDATION_SHA256, VALIDATION_TOKENS, evaluate_best, evaluate_epoch, evaluate_validation
from bp_model import BPDecoder, INIT_STD, RESIDUAL_STD
from inference import BODY_BYTES, CONTEXT, HEADS, LAYERS, PARAMETERS, VOCAB, WIDTH
from score import STRIDE

_WIKI_EXPERIMENT = next((p for p in Path(__file__).resolve().parents if (p / "Frozen_Embeddings_and_Data/v2").is_dir()), Path(__file__).resolve().parent)
ASSETS = Path(os.environ.get("WSP_WIKI_ASSETS", _WIKI_EXPERIMENT / "Frozen_Embeddings_and_Data/v2")).resolve()
WARMUP = 0.03
FINAL_LR_RATIO = 0.1
BETAS = (0.9, 0.95)
EPS = 1e-8
DECAY = 0.1
CLIP_NORM = 1.0
DEFAULT_GLOBAL_BATCH = 64
VALIDATE_EVERY = 250


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=ASSETS)
    p.add_argument("--fineweb", type=Path, help="Use the prepared GPT-2 FineWeb-Edu 2B train shards")
    p.add_argument("--validation-tokens", type=Path, default=Path(__file__).with_name("validation.tokens.npy"),
                   help="Fixed WikiText validation token array")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--written-body", type=Path, help="Selected writer's sealed body.f32 (required for a new run)")
    p.add_argument("--matched-step", type=int, help="Baseline updates at the matched loss, used only to set the token budget")
    p.add_argument("--print-config", action="store_true", help="Verify inputs and print the run configuration on CPU")
    p.add_argument("--world-size", type=int, help="GPU count to preview with --print-config")
    p.add_argument("--resume", action="store_true", help="Continue from this output's latest checkpoint")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=8, help="Sequences per GPU per microbatch")
    p.add_argument("--grad-accum", type=int, help="Microbatches per update (default targets a global batch of 64)")
    p.add_argument("--context", type=int, default=CONTEXT)
    p.add_argument("--max-targets", type=int, help="Limit each epoch to this many targets from the train prefix")
    p.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate")
    p.add_argument("--seed", default=3407, type=int)
    p.add_argument("--save-every", default=250, type=int)
    args = p.parse_args()
    if not args.resume and args.written_body is None:
        p.error("a new run requires --written-body")
    if not args.resume and args.matched_step is None:
        p.error("a new run requires --matched-step")
    if args.world_size is not None and (not args.print_config or args.world_size < 1):
        p.error("--world-size is a positive GPU count for --print-config")
    if args.grad_accum is not None and args.grad_accum < 1:
        p.error("--grad-accum must be positive")
    if (min(args.epochs, args.batch, args.save_every) < 1 or not 1 <= args.context <= CONTEXT
            or not 0 < args.lr < 1 or (args.max_targets is not None and args.max_targets < 1)):
        p.error("invalid training dimensions or learning rate")
    return args


def warmup_steps(steps):
    return max(1, round(steps * WARMUP))


def lr_for_step(index, steps, peak):
    warmup = warmup_steps(steps)
    if index < warmup:
        return peak * (index + 1) / warmup
    fraction = (index - warmup + 1) / (steps - warmup)
    return peak * (FINAL_LR_RATIO + (1 - FINAL_LR_RATIO) * 0.5 * (1 + math.cos(math.pi * fraction)))


def make_batch(stream, block_ids, lengths, context, device):
    # Ranks with no real targets in the final update still participate in DDP.
    rows = max(1, len(block_ids))
    x = np.zeros((rows, context), dtype=np.int64)
    y = np.full_like(x, -100)
    for i, (block, length) in enumerate(zip(block_ids, lengths)):
        start = int(block) * context
        n = int(length)
        tokens = stream.read(start, n + 1)
        x[i, :n] = tokens[:-1]
        y[i, :n] = tokens[1:]
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def configuration(args, world, corpus_tokens):
    targets = corpus_tokens - 1 if args.max_targets is None else args.max_targets
    if targets >= corpus_tokens:
        raise ValueError("Requested target count exceeds the corpus")
    blocks = math.ceil(targets / args.context)
    microbatch = args.batch * world
    accumulation = args.grad_accum
    if accumulation is None:
        if DEFAULT_GLOBAL_BATCH % microbatch:
            raise ValueError("Global batch 64 must be divisible by world_size × --batch; set --grad-accum explicitly")
        accumulation = DEFAULT_GLOBAL_BATCH // microbatch
    global_batch = microbatch * accumulation
    steps_per_epoch = math.ceil(blocks / global_batch)
    release = json.loads(Path(__file__).with_name("assets-manifest.json").read_text())
    inputs = ["tokenizer.json", "frozen/wte.npy", "frozen/wpe.npy"]
    validation = {}
    if args.fineweb is None:
        inputs.append("train/tokens.npy")
        val_path = args.validation_tokens.resolve()
        val = np.load(val_path, mmap_mode="r", allow_pickle=False)
        if val.shape != (VALIDATION_TOKENS,) or val.dtype != np.dtype("<u2") or val.max() >= VOCAB:
            raise ValueError("Expected a 1D array of WikiText validation uint16 GPT-2 tokens")
        digest = hashlib.sha256(val_path.read_bytes()).hexdigest()
        if digest != VALIDATION_SHA256:
            raise ValueError("WikiText validation token SHA-256 differs from the pinned release")
        validation = dict(validation_tokens=str(val_path), validation_sha256=digest,
                          validation_targets=len(val) - 1, validation_interval=VALIDATE_EVERY,
                          validation_steps="first, each interval, each epoch end, final update")
    return dict(
        dataset="fineweb-edu/sample-10BT (2B extract)" if args.fineweb else release["splits"]["train"]["name"],
        dataset_revision=None if args.fineweb else release["dataset_revision"],
        assets=str(args.assets.resolve()), fineweb=str(args.fineweb.resolve()) if args.fineweb else None,
        tokenizer=release["tokenizer"], gpt2_revision=release["gpt2_revision"],
        input_sha256={name: release["sha256"][name] for name in inputs},
        corpus_tokens=corpus_tokens, targets_per_epoch=targets, epochs=args.epochs,
        context=args.context, blocks_per_epoch=blocks, world_size=world, batch_per_rank=args.batch,
        global_sequences=global_batch, max_targets_per_step=global_batch * args.context,
        steps_per_epoch=steps_per_epoch, full_schedule_steps=steps_per_epoch * args.epochs,
        gradient_accumulation=accumulation,
        training_targets=targets * args.epochs, targets_per_trainable_parameter=targets * args.epochs / PARAMETERS,
        seed=args.seed, data_order="NumPy default_rng(seed + epoch).permutation(blocks), epoch starts at 0",
        train_stride=args.context, shuffle_without_replacement=True,
        loss="next-token cross-entropy, global valid-target mean",
        ignore_index=-100, label_smoothing=0.0, dropout=0.0,
        layers=LAYERS, width=WIDTH, heads=HEADS, head_dim=WIDTH // HEADS, mlp_width=WIDTH,
        architecture="pre-LN, causal scaled dot-product attention, tanh GELU, final LayerNorm",
        layer_norm_eps=1e-5, vocab=VOCAB, max_positions=CONTEXT, position_encoding="learned absolute",
        frozen="original GPT-2 wte and wpe; output tied to wte, no output bias",
        trainable_parameters=PARAMETERS, frozen_parameters=(VOCAB + CONTEXT) * WIDTH,
        total_parameters=PARAMETERS + (VOCAB + CONTEXT) * WIDTH,
        initialization="zero-mean normal matrices, zero biases, unit LayerNorm gains",
        init_std=INIT_STD, residual_output_std=RESIDUAL_STD,
        optimizer="fused AdamW", betas=list(BETAS), eps=EPS, matrix_weight_decay=DECAY,
        vector_weight_decay=0.0, max_grad_norm=CLIP_NORM, schedule="linear warmup then cosine",
        peak_lr=args.lr,
        compute_dtype="bfloat16", master_dtype="float32", optimizer_dtype="float32",
        loss_dtype="float32", ddp_backend="nccl" if world > 1 else None,
        torch_version=str(torch.__version__), numpy_version=str(np.__version__), cuda_build=torch.version.cuda,
        checkpoint_interval=args.save_every, log_interval=25,
        selection="lowest validation PPL" if validation else "final update",
        evaluation="score.evaluate with frozen weights", eval_context=CONTEXT,
        eval_stride=STRIDE, eval_batch=8, eval_loss_accumulator_dtype="float64",
        wiki_test_targets=release["splits"]["test"]["tokens"] - 1, **validation,
    )


def epoch_order(config, epoch):
    return np.random.default_rng(config["seed"] + epoch).permutation(config["blocks_per_epoch"])


def window_lengths(config, window_ids):
    context = config["context"]
    return np.minimum(context, config["targets_per_epoch"] - window_ids * context)


def accumulated_loss(network, model, window_ids, lengths, stream, config, rank, world, device):
    """Accumulate a global per-target mean across all microbatches and ranks."""
    batch = config["batch_per_rank"]
    context = config["context"]
    count = int(lengths.sum())
    total = torch.zeros((), device=device)
    stride = batch * world
    for start in range(0, len(window_ids), stride):
        local_start = start + rank * batch
        local = slice(local_start, local_start + batch)
        x, y = make_batch(stream, window_ids[local], lengths[local], context, device)
        sync = world == 1 or start + stride >= len(window_ids)
        with (nullcontext() if sync else network.no_sync()):
            hidden = network(x)
            logits = F.linear(hidden, model.wte)
            loss_sum = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="sum")
            (loss_sum * (world / count)).backward()
        total += loss_sum.detach()
        del hidden, logits, loss_sum
    return total, count


def read_written_body(path):
    if path.stat().st_size != BODY_BYTES:
        raise ValueError(f"Expected a {BODY_BYTES}-byte WIKILM01 FP32 body: {path}")
    flat = np.fromfile(path, dtype="<f4")
    if flat.size != PARAMETERS or not np.isfinite(flat).all():
        raise ValueError(f"Invalid or nonfinite written weights: {path}")
    return flat


@torch.no_grad()
def install_written_body(model, flat):
    # BPDecoder.body follows the release schema order. Keep its FP32 parameters
    # in place so the optimizer groups and frozen embedding buffers stay intact.
    pieces = torch.from_numpy(flat).split([p.numel() for p in model.body])
    for parameter, piece in zip(model.body, pieces):
        parameter.copy_(piece.view_as(parameter))


def prefix_targets(config, completed_steps):
    """Count valid targets consumed by the baseline through the matched update."""
    epochs, updates = divmod(completed_steps, config["steps_per_epoch"])
    targets = config["targets_per_epoch"]
    count = epochs * targets
    if updates:
        prefix = epoch_order(config, epochs)[:updates * config["global_sequences"]]
        count += int(window_lengths(config, prefix).sum())
    return count


def budget_end(config, budget):
    """Locate the last update, window and valid target in the fresh run's data order."""
    epoch, offset = divmod(budget - 1, config["targets_per_epoch"])
    ends = window_lengths(config, epoch_order(config, epoch)).cumsum()
    block = int(ends.searchsorted(offset + 1))
    update, window = divmod(block, config["global_sequences"])
    before_block = int(ends[block - 1]) if block else 0
    return epoch * config["steps_per_epoch"] + update + 1, window + 1, offset + 1 - before_block


def prepare_start(args, config):
    """Validate input identity before creating any output. Resume uses this run's own state."""
    mode = "written_from_zero_remaining_schedule"
    saved = {}
    if args.resume:
        saved = json.loads((args.output / "config.json").read_text()).get("weight_writing_start", {})
        if saved.get("mode") != mode:
            raise ValueError("Cannot resume this output with the remaining-budget learning-rate schedule")
    start = dict(saved, mode=mode)
    written = None
    if args.written_body is not None:
        written = read_written_body(args.written_body)
        start["written_body_sha256"] = hashlib.sha256(written).hexdigest()
    if args.matched_step is not None:
        start["budget_reference_step"] = args.matched_step
    step = start["budget_reference_step"]
    if not 0 < step < config["full_schedule_steps"]:
        raise ValueError("--matched-step must be inside the full BP schedule")
    if args.resume and start != saved:
        raise ValueError("The requested initialization differs from this run's saved starting point")

    config["initialization"] = "written FP32 body"
    del config["init_std"], config["residual_output_std"]
    config["weight_writing_start"] = start
    config["full_schedule_targets"] = config["training_targets"]
    config["matched_bp_targets"] = prefix_targets(config, step)
    config["training_targets"] -= config["matched_bp_targets"]
    config["targets_per_trainable_parameter"] = config["training_targets"] / PARAMETERS
    updates, windows, last_length = budget_end(config, config["training_targets"])
    config["steps"] = updates
    config["training_updates"] = updates
    config["final_update_windows"] = windows
    config["final_window_targets"] = last_length
    config["warmup_steps"] = warmup_steps(updates)
    config["initial_lr"] = lr_for_step(0, updates, config["peak_lr"])
    config["last_lr"] = lr_for_step(updates - 1, updates, config["peak_lr"])
    return written


def train(args, rank, world, device, stream, config):
    written = prepare_start(args, config)
    torch.manual_seed(args.seed)
    global_batch = config["global_sequences"]
    steps_per_epoch = config["steps_per_epoch"]
    training_updates = config["training_updates"]
    output = args.output
    if rank == 0:
        output.mkdir(parents=True, exist_ok=args.resume)
    if world > 1:
        dist.barrier()
    dtype = torch.bfloat16
    model = BPDecoder(args.assets / "frozen", device=device, dtype=dtype)
    params = list(model.parameters())
    groups = [{"params": [p for p in params if p.ndim == 2], "weight_decay": DECAY},
              {"params": [p for p in params if p.ndim != 2], "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=BETAS, eps=EPS, fused=True)
    checkpoint = output / "latest.pt"
    completed = 0
    if args.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        # Archive paths are relative to the checkpoint directory. Keep all other checks intact.
        for field in ("assets", "validation_tokens", "fineweb"):
            archived = state["config"].get(field)
            if archived and not Path(archived).is_absolute():
                # Accept the data location saved in the original BP checkpoint.
                if field == "assets":
                    archived = archived.replace("06_Frozen_Embeddings_and_Data/", "Frozen_Embeddings_and_Data/")
                state["config"][field] = str((args.output / archived).resolve())
        if state["config"] != config:
            raise ValueError("Resume configuration differs from saved run")
        model.load_state_dict(state["body"])
        optimizer.load_state_dict(state["optimizer"])
        completed = state["completed_steps"]
        if not 0 <= completed <= training_updates:
            raise ValueError("Checkpoint step outside this run's token budget")
        del state
    else:
        install_written_body(model, written)
        if rank == 0:
            (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    del written
    network = (DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False)
               if world > 1 else model)
    def evaluation_due(step):
        return args.fineweb is None and (step in (1, training_updates) or step % VALIDATE_EVERY == 0
                                         or step % steps_per_epoch == 0)

    def score_checkpoint(step):
        evaluate_validation(model, args, output, step, rank, world, device)
        if step % steps_per_epoch == 0:
            evaluate_epoch(model, args, output, step // steps_per_epoch, rank, world, device)

    if args.resume and completed and evaluation_due(completed):
        score_checkpoint(completed)
    for epoch in range(completed // steps_per_epoch, math.ceil(training_updates / steps_per_epoch)):
        order = epoch_order(config, epoch)
        epoch_updates = min(steps_per_epoch, training_updates - epoch * steps_per_epoch)
        for batch_index in range(completed % steps_per_epoch, epoch_updates):
            step = epoch * steps_per_epoch + batch_index
            first = batch_index * global_batch
            final_update = step + 1 == training_updates
            windows = config["final_update_windows"] if final_update else global_batch
            window_ids = order[first:first + windows]
            lengths = window_lengths(config, window_ids)
            if final_update:
                lengths[-1] = config["final_window_targets"]
            optimizer.zero_grad(set_to_none=True)
            lr = lr_for_step(step, training_updates, args.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            metric, count = accumulated_loss(network, model, window_ids, lengths, stream, config, rank, world, device)
            torch.nn.utils.clip_grad_norm_(params, CLIP_NORM, error_if_nonfinite=True)
            optimizer.step()
            if step == 0 or (step + 1) % 25 == 0 or final_update:
                if world > 1:
                    dist.reduce(metric, dst=0)
                if rank == 0:
                    print(json.dumps(dict(step=step + 1, steps=training_updates, lr=lr, targets=count,
                                          batch_nll=metric.item() / count)), flush=True)
            score_due = evaluation_due(step + 1)
            if rank == 0 and (score_due or (step + 1) % args.save_every == 0 or final_update):
                tmp = checkpoint.with_suffix(".tmp")
                torch.save(dict(completed_steps=step + 1, config=config, body=model.state_dict(),
                                optimizer=optimizer.state_dict()), tmp)
                tmp.replace(checkpoint)
            if score_due:
                score_checkpoint(step + 1)
        completed = 0
    if rank == 0:
        model.save_body(output / "body.f32")
        print(f"Exported {output / 'body.f32'}", flush=True)
    if args.fineweb is None:
        evaluate_best(model, args, output, rank, world, device)


def main():
    args = options()
    world = args.world_size or int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    stream = open_train_stream(args.assets, args.fineweb, verify_hashes=(rank == 0))
    config = configuration(args, world, len(stream))
    if args.print_config:
        prepare_start(args, config)
        if rank == 0:
            print(json.dumps(config, indent=2))
        return
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(hours=4))
    try:
        train(args, rank, world, device, stream, config)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
