"""Train a decoder-only Transformer on packed Llama-3.1 or GPT-2 token shards.

Single process::

    python train.py --data-root data/fineweb_edu --run-dir runs/baseline

Distributed::

    torchrun --standalone --nproc-per-node=8 train.py \
        --data-root data/fineweb_edu --run-dir runs/baseline
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import time
import warnings
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from data import (
    TRAIN_SAMPLER_VERSION,
    build_dataloaders,
    load_data_info,
    move_batch_to_device,
)
from transformer import CausalTransformerLM, TransformerConfig
from tokenization import add_tokenizer_arguments
from utils import (
    RunLogger,
    advance_interval,
    amp_dtype_from_name,
    atomic_json_dump,
    autocast_context,
    build_adamw,
    checkpoint_state,
    cleanup_distributed,
    configure_float32_matmul,
    cosine_learning_rate,
    count_parameters,
    init_distributed,
    load_checkpoint,
    make_grad_scaler,
    maybe_compile,
    reduce_sum,
    restore_rng_state,
    save_checkpoints,
    seed_everything,
    set_learning_rate,
    str2bool,
    validate_amp,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the causal Transformer baseline (Llama-3.1 tokenizer by default)."
    )

    data = parser.add_argument_group("data")
    data.add_argument(
        "--data-root",
        default=os.environ.get("WSP_FINEWEB_DATA", str(Path(__file__).resolve().parents[4] / "external_data/fineweb_edu_llama31")),
        help="Packed-token data directory (default: %(default)s).",
    )
    add_tokenizer_arguments(data)
    data.add_argument("--sequence-length", type=int, default=2_048)
    data.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Per-device microbatch size (default: 8); inferred if global batch is set.",
    )
    data.add_argument(
        "--global-batch-size",
        type=int,
        default=None,
        help="Sequences per update across ranks; otherwise uses batch_size * world_size * accumulation.",
    )
    data.add_argument("--eval-batch-size", type=int, default=4)
    data.add_argument("--num-workers", type=int, default=4)
    data.add_argument("--train-samples", type=int, default=2_000_000_000)
    data.add_argument(
        "--max-eval-samples",
        type=int,
        default=256,
        help="Global validation sample cap (default: %(default)s); 0 uses every complete block.",
    )

    model = parser.add_argument_group("Transformer model")
    model.add_argument("--d-model", type=int, default=512)
    model.add_argument("--num-layers", type=int, default=12)
    model.add_argument("--num-heads", "--heads", type=int, default=8)
    model.add_argument("--rope-base", type=float, default=10_000.0)
    model.add_argument(
        "--d-ff",
        type=int,
        default=1_408,
        help="SwiGLU branch width (default: %(default)s for the 100M preset).",
    )
    model.add_argument(
        "--linear-bias", type=str2bool, default=False,
        help="Enable legacy attention/FFN biases (default: false).",
    )
    model.add_argument("--embedding-dropout", type=float, default=0.0)
    model.add_argument("--attention-dropout", type=float, default=0.0)
    model.add_argument("--residual-dropout", type=float, default=0.0)
    model.add_argument(
        "--rms-eps", "--layer-norm-eps", dest="rms_eps", type=float, default=1.0e-6,
        help="RMSNorm epsilon; --layer-norm-eps is a legacy spelling of this option.",
    )
    model.add_argument("--initializer-range", type=float, default=0.02)
    model.add_argument("--tie-word-embeddings", type=str2bool, default=True)

    optimization = parser.add_argument_group("optimization")
    optimization.add_argument("--max-tokens", type=int, default=10_000_000_000)
    optimization.add_argument(
        "--warmup-tokens", type=int, default=100_000_000,
        help="Warmup target tokens (default: 100M, 1%% of the default 10B budget); 0 disables warmup.",
    )
    optimization.add_argument("--learning-rate", type=float, default=3.0e-4)
    optimization.add_argument("--min-learning-rate", type=float, default=3.0e-5)
    optimization.add_argument("--weight-decay", type=float, default=0.005)
    optimization.add_argument("--beta1", type=float, default=0.9)
    optimization.add_argument("--beta2", type=float, default=0.95)
    optimization.add_argument("--grad-accum-steps", type=int, default=4)
    optimization.add_argument("--clip-grad-norm", type=float, default=1.0)
    optimization.add_argument("--fused-adamw", type=str2bool, default=False)

    runtime = parser.add_argument_group("runtime")
    runtime.add_argument("--run-dir", required=True)
    runtime.add_argument("--resume", default=None)
    runtime.add_argument("--allow-world-size-change", action="store_true")
    runtime.add_argument(
        "--allow-nonexact-resume",
        action="store_true",
        help="Allow trajectory-critical CLI/data settings to differ from a checkpoint.",
    )
    runtime.add_argument("--seed", type=int, default=137)
    runtime.add_argument("--deterministic", type=str2bool, default=False)
    runtime.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    runtime.add_argument("--amp", type=str2bool, default=True)
    runtime.add_argument("--amp-dtype", choices=("bf16", "fp16"), default="bf16")
    runtime.add_argument("--allow-tf32", type=str2bool, default=True)
    runtime.add_argument("--compile", type=str2bool, default=True)
    runtime.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead", "max-autotune"),
        default="default",
    )
    runtime.add_argument("--ddp-timeout-minutes", type=int, default=30)

    intervals = parser.add_argument_group("logging and checkpoints")
    intervals.add_argument("--log-every-steps", type=int, default=20)
    intervals.add_argument("--eval-every-tokens", type=int, default=500_000_000)
    intervals.add_argument("--save-every-tokens", type=int, default=1_000_000_000)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    positive = {
        "sequence_length": args.sequence_length,
        "eval_batch_size": args.eval_batch_size,
        "d_model": args.d_model,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "d_ff": args.d_ff,
        "max_tokens": args.max_tokens,
        "grad_accum_steps": args.grad_accum_steps,
        "log_every_steps": args.log_every_steps,
        "eval_every_tokens": args.eval_every_tokens,
        "save_every_tokens": args.save_every_tokens,
        "train_samples": args.train_samples,
    }
    for name, value in positive.items():
        if value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive, got {value}.")
    if args.sequence_length < 2:
        raise ValueError("--sequence-length must be at least 2.")
    if args.num_workers < 0 or args.max_eval_samples < 0:
        raise ValueError("--num-workers and --max-eval-samples must be non-negative.")
    if args.warmup_tokens < 0:
        raise ValueError("--warmup-tokens must be non-negative.")
    if not 0.0 <= args.min_learning_rate <= args.learning_rate:
        raise ValueError(
            "Learning rates must satisfy 0 <= --min-learning-rate <= "
            "--learning-rate."
        )
    if not 0.0 <= args.weight_decay:
        raise ValueError("--weight-decay must be non-negative.")
    if not 0.0 < args.beta1 < 1.0 or not 0.0 < args.beta2 < 1.0:
        raise ValueError("AdamW betas must lie in (0, 1).")
    if args.clip_grad_norm < 0.0:
        raise ValueError("--clip-grad-norm must be non-negative.")
    if args.ddp_timeout_minutes <= 0:
        raise ValueError("--ddp-timeout-minutes must be positive.")
    if not math.isfinite(args.rms_eps) or args.rms_eps <= 0.0:
        raise ValueError("--rms-eps must be finite and positive.")
    if not math.isfinite(args.rope_base) or args.rope_base <= 0.0:
        raise ValueError("--rope-base must be finite and positive.")
    for name in ("batch_size", "global_batch_size"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive.")
    if args.resume is not None and not os.path.isfile(args.resume):
        raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")


def resolve_batch_size(args: argparse.Namespace, world_size: int) -> None:
    """Match AttractorV1/V2 batch resolution without changing explicit settings."""
    if world_size <= 0 or args.grad_accum_steps <= 0:
        raise ValueError("world_size and grad_accum_steps must be positive.")
    factor = world_size * args.grad_accum_steps
    if args.batch_size is None and args.global_batch_size is None:
        args.batch_size = 8
    elif args.batch_size is None:
        target = args.global_batch_size
        if target % factor:
            raise ValueError(
                f"Global batch {target} must be divisible by world_size "
                f"({world_size}) * grad_accum_steps ({args.grad_accum_steps})."
            )
        args.batch_size = target // factor
    effective = args.batch_size * factor
    if args.global_batch_size is not None and args.global_batch_size != effective:
        raise ValueError(
            f"Explicit batch settings produce global batch {effective}, "
            f"not --global-batch-size={args.global_batch_size}."
        )
    args.global_batch_size = effective


def resolved_model_config(
    args: argparse.Namespace, vocab_size: int
) -> TransformerConfig:
    return TransformerConfig(
        vocab_size=vocab_size,
        max_seq_len=args.sequence_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        rope_base=args.rope_base,
        d_ff=args.d_ff,
        linear_bias=args.linear_bias,
        embedding_dropout=args.embedding_dropout,
        attention_dropout=args.attention_dropout,
        residual_dropout=args.residual_dropout,
        rms_eps=args.rms_eps,
        initializer_range=args.initializer_range,
        tie_word_embeddings=args.tie_word_embeddings,
    )


def prepare_run_directory(
    run_dir: Path, resume: Optional[str], distributed_context
) -> None:
    error: Optional[str] = None
    if distributed_context.is_main:
        try:
            if resume is None and run_dir.exists() and any(run_dir.iterdir()):
                raise FileExistsError(
                    f"Run directory {run_dir} is not empty. Choose a new directory "
                    "or pass --resume."
                )
            run_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    if distributed_context.distributed:
        result = [error]
        dist.broadcast_object_list(result, src=0)
        error = result[0]
    if error is not None:
        raise RuntimeError(f"Run directory creation failed on rank zero: {error}")
    distributed_context.barrier()


def _validate_resume_config(
    checkpoint: dict[str, Any], config: TransformerConfig
) -> None:
    saved_type = checkpoint.get("model_type")
    if saved_type != "transformer":
        raise ValueError(
            "This standalone trainer only accepts Transformer checkpoints; "
            f"checkpoint model_type={saved_type!r}."
        )
    saved = dict(checkpoint.get("model_config") or {})
    saved.setdefault("linear_bias", True)
    current = config.to_dict()
    if saved != current:
        differing = {
            key: {"checkpoint": saved.get(key), "current": current.get(key)}
            for key in sorted(set(saved) | set(current))
            if saved.get(key) != current.get(key)
        }
        raise ValueError(f"Resume architecture does not match CLI configuration: {differing}")


def _resume_setting_differences(
    checkpoint: dict[str, Any], args: argparse.Namespace
) -> dict[str, dict[str, Any]]:
    saved_args = checkpoint.get("args", {})
    trajectory_keys = (
        "seed",
        "batch_size",
        "grad_accum_steps",
        "learning_rate",
        "min_learning_rate",
        "warmup_tokens",
        "max_tokens",
        "weight_decay",
        "beta1",
        "beta2",
        "clip_grad_norm",
        "fused_adamw",
        "amp",
        "amp_dtype",
        "deterministic",
        "allow_tf32",
        "compile",
        "compile_mode",
    )
    current_args = vars(args)
    return {
        key: {"checkpoint": saved_args.get(key), "current": current_args.get(key)}
        for key in trajectory_keys
        if saved_args.get(key) != current_args.get(key)
    }


@torch.no_grad()
def evaluate(
    model: CausalTransformerLM,
    loader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    distributed_context,
) -> dict[str, float]:
    """Evaluate locally, then reduce NLL once to support uneven rank lengths."""

    was_training = model.training
    model.eval()
    local_nll = 0.0
    local_targets = 0
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        input_ids = batch["input_ids"]
        with autocast_context(device, amp_enabled, amp_dtype):
            output = model(input_ids=input_ids, labels=input_ids)
        target_count = int(input_ids.shape[0] * (input_ids.shape[1] - 1))
        local_nll += float(output.loss.item()) * target_count
        local_targets += target_count

    totals = torch.tensor(
        [local_nll, float(local_targets)], device=device, dtype=torch.float64
    )
    reduce_sum(totals, distributed_context)
    total_targets = int(totals[1].item())
    if total_targets == 0:
        raise RuntimeError("Validation produced zero target tokens.")
    loss = float((totals[0] / totals[1]).item())
    perplexity = math.exp(loss) if loss < math.log(float("1e308")) else float("inf")
    model.train(was_training)
    return {"loss": loss, "perplexity": perplexity, "tokens": float(total_targets)}


def _next_batch(iterator, loader):
    try:
        return next(iterator)
    except StopIteration as exc:
        raise RuntimeError(
            "Training sample stream was exhausted. Increase --train-samples."
        ) from exc


def _safe_perplexity(loss: float) -> float:
    loss = float(loss)
    if math.isnan(loss):
        return float("nan")
    if loss >= math.log(float("1e308")):
        return float("inf")
    return math.exp(loss)


def _format_parameter_count(value: int) -> str:
    value = int(value)
    for scale, suffix in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "K")):
        if value >= scale:
            return f"{value / scale:.2f}{suffix}"
    return str(value)


def _format_elapsed_time(elapsed_seconds: float) -> str:
    total_seconds = max(0, int(elapsed_seconds))
    days, remainder = divmod(total_seconds, 24 * 60 * 60)
    hours, remainder = divmod(remainder, 60 * 60)
    minutes, seconds = divmod(remainder, 60)
    clock = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{days}d {clock}" if days else clock


def _format_best(
    label: str,
    loss: float,
    tokens: Optional[int],
    *,
    max_tokens: Optional[int] = None,
    elapsed_seconds: Optional[float] = None,
) -> str:
    token_text = "unknown" if tokens is None else f"{int(tokens):,}"
    message = f"Best {label} PPL={_safe_perplexity(loss):.3f} @ {token_text} tokens"
    if tokens is not None and max_tokens is not None and max_tokens > 0:
        progress = min(100.0, 100.0 * float(tokens) / float(max_tokens))
        message += f" | progress={progress:.2f}%"
    if elapsed_seconds is not None:
        message += f" | elapsed={_format_elapsed_time(elapsed_seconds)}"
    return message


def _optional_checkpoint_int(value: Any) -> Optional[int]:
    return None if value is None else int(value)


def main() -> None:
    args = build_parser().parse_args()
    validate_args(args)
    context = init_distributed(args.device, args.ddp_timeout_minutes)
    logger: Optional[RunLogger] = None

    try:
        resolve_batch_size(args, context.world_size)
        run_dir = Path(args.run_dir).expanduser().resolve()
        prepare_run_directory(run_dir, args.resume, context)
        logger = RunLogger(run_dir, enabled=context.is_main)
        configure_float32_matmul(args.allow_tf32)

        data_info = load_data_info(args.data_root, tokenizer=args.tokenizer)
        config = resolved_model_config(args, data_info.vocab_size)

        checkpoint = load_checkpoint(args.resume) if args.resume else None
        if checkpoint is not None:
            _validate_resume_config(checkpoint, config)
            saved_tokenizer = checkpoint.get("tokenizer_config", {})
            if saved_tokenizer != data_info.tokenizer_config():
                raise ValueError(
                    "Resume tokenizer metadata does not match the prepared dataset: "
                    f"{saved_tokenizer} != {data_info.tokenizer_config()}"
                )
            saved_data = checkpoint.get("data_config", {})
            current_data = {
                "sequence_length": args.sequence_length,
                "dtype": data_info.dtype,
                "vocab_size": data_info.vocab_size,
                "manifest_fingerprint": data_info.manifest_fingerprint,
                "train_sampler": TRAIN_SAMPLER_VERSION,
            }
            data_differs = saved_data != current_data
            setting_differences = _resume_setting_differences(checkpoint, args)
            if (data_differs or setting_differences) and not args.allow_nonexact_resume:
                raise ValueError(
                    "Resume would change the training trajectory. Use the original "
                    "dataset/settings or pass --allow-nonexact-resume. "
                    f"data_checkpoint={saved_data}, data_current={current_data}, "
                    f"setting_differences={setting_differences}"
                )
            if context.is_main and (data_differs or setting_differences):
                warnings.warn(
                    "Non-exact resume enabled: the dataset manifest or "
                    f"trajectory-critical settings changed. {setting_differences}",
                    stacklevel=2,
                )

        # Identical initialization on every rank, before DDP parameter sync.
        seed_everything(args.seed, deterministic=args.deterministic)
        base_model = CausalTransformerLM(config).to(context.device)
        optimizer = build_adamw(
            base_model,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            betas=(args.beta1, args.beta2),
            device=context.device,
            fused=args.fused_adamw,
        )

        amp_enabled = validate_amp(context.device, args.amp, args.amp_dtype)
        amp_dtype = amp_dtype_from_name(args.amp_dtype)
        use_scaler = bool(
            amp_enabled and context.device.type == "cuda" and args.amp_dtype == "fp16"
        )
        scaler = make_grad_scaler(use_scaler)

        optimizer_step = 0
        data_step = 0
        tokens_seen = 0
        best_train_loss = float("inf")
        best_train_tokens: Optional[int] = None
        best_val_loss = float("inf")
        best_val_tokens: Optional[int] = None
        train_sample_cursor = 0
        restored_window_nll = 0.0
        restored_window_targets = 0
        restored_window_updates = 0
        restore_state = None
        if checkpoint is not None:
            base_model.load_state_dict(checkpoint["model_state"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            if args.allow_nonexact_resume:
                for group_index, group in enumerate(optimizer.param_groups):
                    group["betas"] = (args.beta1, args.beta2)
                    group["weight_decay"] = (
                        args.weight_decay if group_index == 0 else 0.0
                    )
                    if "fused" in group:
                        group["fused"] = bool(args.fused_adamw)
            if checkpoint.get("grad_scaler_state") is not None:
                scaler.load_state_dict(checkpoint["grad_scaler_state"])
            optimizer_step = int(checkpoint["optimizer_step"])
            data_step = int(checkpoint.get("data_step", optimizer_step))
            tokens_seen = int(checkpoint["tokens_seen"])
            best_train_loss = float(
                checkpoint.get("best_train_loss", float("inf"))
            )
            best_train_tokens = _optional_checkpoint_int(
                checkpoint.get("best_train_tokens")
            )
            best_val_loss = float(checkpoint["best_val_loss"])
            best_val_tokens = _optional_checkpoint_int(
                checkpoint.get("best_val_tokens")
            )
            if (
                best_val_tokens is None
                and math.isfinite(best_val_loss)
                and Path(args.resume).name == "best.pt"
            ):
                best_val_tokens = tokens_seen

            saved_world_size = int(checkpoint.get("world_size", 1))
            cursors = checkpoint.get("train_sample_cursors", [])
            rng_states = checkpoint.get("rng_states", [])
            if saved_world_size == context.world_size:
                train_sample_cursor = int(cursors[context.rank])
                restore_state = rng_states[context.rank]
                window_nlls = checkpoint.get("train_window_nlls", [])
                window_target_counts = checkpoint.get(
                    "train_window_target_counts", []
                )
                saved_log_interval = checkpoint.get("args", {}).get(
                    "log_every_steps"
                )
                monitoring_resume_exact = (
                    not data_differs
                    and not setting_differences
                    and saved_log_interval == args.log_every_steps
                    and len(window_nlls) == context.world_size
                    and len(window_target_counts) == context.world_size
                    and "train_window_updates" in checkpoint
                )
                if monitoring_resume_exact:
                    restored_window_nll = float(window_nlls[context.rank])
                    restored_window_targets = int(
                        window_target_counts[context.rank]
                    )
                    restored_window_updates = int(
                        checkpoint["train_window_updates"]
                    )
                elif data_step % args.log_every_steps != 0 and context.is_main:
                    warnings.warn(
                        "The partial train-metric window cannot be restored exactly; "
                        "a fresh logging window will start after resume.",
                        stacklevel=2,
                    )
            elif not args.allow_world_size_change:
                raise ValueError(
                    f"Checkpoint world_size={saved_world_size}, current world_size="
                    f"{context.world_size}. Pass --allow-world-size-change to resume "
                    "parameters without an exact RNG/data trajectory."
                )
            else:
                if context.is_main:
                    warnings.warn(
                        "World size changed: optimizer/model state is restored, but "
                        "the rank-local data and RNG trajectory cannot be preserved.",
                        stacklevel=2,
                    )
                train_sample_cursor = data_step * args.batch_size * args.grad_accum_steps

        max_eval_samples = args.max_eval_samples or None
        train_loader, val_loader, _ = build_dataloaders(
            data_root=args.data_root,
            sequence_length=args.sequence_length,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
            rank=context.rank,
            world_size=context.world_size,
            train_start_sample=train_sample_cursor,
            train_samples=args.train_samples,
            max_eval_samples=max_eval_samples,
            pin_memory=context.device.type == "cuda",
            tokenizer=args.tokenizer,
        )

        total_parameters, trainable_parameters = count_parameters(base_model)
        global_batch = (
            args.batch_size * context.world_size * args.grad_accum_steps
        )
        predicted_tokens_per_update = global_batch * (args.sequence_length - 1)
        remaining_updates = math.ceil(
            max(0, args.max_tokens - tokens_seen) / predicted_tokens_per_update
        )
        required_samples = remaining_updates * args.batch_size * args.grad_accum_steps
        if required_samples > args.train_samples:
            raise ValueError(
                f"--train-samples={args.train_samples} is too small for the remaining "
                f"token budget; at least {required_samples} per-rank samples are needed."
            )

        config_write_error: Optional[str] = None
        if context.is_main:
            try:
                atomic_json_dump(vars(args), run_dir / "args.json")
                atomic_json_dump(config.to_dict(), run_dir / "model_config.json")
            except Exception as exc:
                config_write_error = f"{type(exc).__name__}: {exc}"
        if context.distributed:
            result = [config_write_error]
            dist.broadcast_object_list(result, src=0)
            config_write_error = result[0]
        if config_write_error is not None:
            raise RuntimeError(
                f"Run metadata write failed on rank zero: {config_write_error}"
            )
        context.barrier()
        start_message = (
            f"Start | Params={_format_parameter_count(total_parameters)} "
            f"(trainable={_format_parameter_count(trainable_parameters)}) | "
            f"World size={context.world_size} | Global batch={global_batch} | "
            f"Max tokens={args.max_tokens:,}"
        )
        logger.log(
            start_message,
            console=True,
            rank=context.rank,
            world_size=context.world_size,
            device=str(context.device),
            total_parameters=total_parameters,
            trainable_parameters=trainable_parameters,
            global_batch=global_batch,
            predicted_tokens_per_update=predicted_tokens_per_update,
            model_type="transformer",
            model_config=config.to_dict(),
        )

        compiled_model = maybe_compile(base_model, args.compile, args.compile_mode)
        if context.distributed:
            train_model: torch.nn.Module = DistributedDataParallel(
                compiled_model,
                device_ids=[context.local_rank] if context.device.type == "cuda" else None,
                output_device=context.local_rank if context.device.type == "cuda" else None,
                broadcast_buffers=False,
                find_unused_parameters=False,
            )
        else:
            train_model = compiled_model

        # Runtime dropout streams differ by rank; resume overrides this with the
        # exact saved state after all setup that could consume randomness.
        seed_everything(args.seed + context.rank, deterministic=args.deterministic)
        if restore_state is not None:
            restore_rng_state(restore_state, context.device)

        next_eval = advance_interval(0, args.eval_every_tokens, tokens_seen)
        next_save = advance_interval(0, args.save_every_tokens, tokens_seen)
        train_iterator = iter(train_loader)
        train_model.train()
        training_start_time = time.perf_counter()
        window_nll = restored_window_nll
        window_targets = restored_window_targets
        window_updates = restored_window_updates
        window_train_seconds = 0.0
        window_start_tokens = tokens_seen
        last_train_loss: Optional[float] = None
        last_train_tokens: Optional[int] = None

        while tokens_seen < args.max_tokens:
            update_start_time = time.perf_counter()
            learning_rate = cosine_learning_rate(
                tokens_seen,
                args.max_tokens,
                args.warmup_tokens,
                args.learning_rate,
                args.min_learning_rate,
            )
            set_learning_rate(optimizer, learning_rate)
            optimizer.zero_grad(set_to_none=True)

            update_nll = 0.0
            update_targets = 0
            for micro_step in range(args.grad_accum_steps):
                batch = _next_batch(train_iterator, train_loader)
                batch = move_batch_to_device(batch, context.device)
                input_ids = batch["input_ids"]
                if input_ids.shape != (args.batch_size, args.sequence_length):
                    raise RuntimeError(
                        "Training requires fixed, full packed blocks; got "
                        f"{tuple(input_ids.shape)}."
                    )
                train_sample_cursor += int(input_ids.shape[0])
                local_targets = int(input_ids.shape[0] * (input_ids.shape[1] - 1))

                should_sync = micro_step == args.grad_accum_steps - 1
                sync_context = (
                    contextlib.nullcontext()
                    if should_sync or not context.distributed
                    else train_model.no_sync()
                )
                with sync_context:
                    with autocast_context(context.device, amp_enabled, amp_dtype):
                        output = train_model(input_ids=input_ids, labels=input_ids)
                        scaled_loss = output.loss / args.grad_accum_steps
                    if use_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                update_nll += float(output.loss.detach().item()) * local_targets
                update_targets += local_targets

            if args.clip_grad_norm > 0.0:
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    base_model.parameters(), args.clip_grad_norm
                )
            step_applied = True
            if use_scaler:
                previous_scale = float(scaler.get_scale())
                scaler.step(optimizer)
                scaler.update()
                step_applied = float(scaler.get_scale()) >= previous_scale
            else:
                optimizer.step()

            data_step += 1
            if step_applied:
                optimizer_step += 1
            global_update_tokens = update_targets * context.world_size
            tokens_seen += global_update_tokens
            window_nll += update_nll
            window_targets += update_targets
            window_updates += 1
            window_train_seconds += time.perf_counter() - update_start_time

            train_improved = False
            should_log_train = (
                window_updates >= args.log_every_steps
                or tokens_seen >= args.max_tokens
            )
            should_eval = tokens_seen >= next_eval or tokens_seen >= args.max_tokens
            should_save = tokens_seen >= next_save or tokens_seen >= args.max_tokens
            if context.device.type == "cuda" and (
                should_log_train or should_eval or should_save
            ):
                synchronization_start = time.perf_counter()
                torch.cuda.synchronize(context.device)
                window_train_seconds += time.perf_counter() - synchronization_start

            if should_log_train:
                totals = torch.tensor(
                    [window_nll, float(window_targets)],
                    device=context.device,
                    dtype=torch.float64,
                )
                reduce_sum(totals, context)
                mean_loss = float((totals[0] / totals[1]).item())
                train_perplexity = _safe_perplexity(mean_loss)
                last_train_loss = mean_loss
                last_train_tokens = tokens_seen
                elapsed_tensor = torch.tensor(
                    window_train_seconds,
                    device=context.device,
                    dtype=torch.float64,
                )
                if context.distributed:
                    dist.all_reduce(elapsed_tensor, op=dist.ReduceOp.MAX)
                elapsed = max(1.0e-9, float(elapsed_tensor.item()))
                throughput = (tokens_seen - window_start_tokens) / elapsed
                best_train_eligible = (
                    window_updates >= args.log_every_steps
                    or not math.isfinite(best_train_loss)
                )
                train_improved = (
                    best_train_eligible and mean_loss < best_train_loss
                )
                if train_improved:
                    best_train_loss = mean_loss
                    best_train_tokens = tokens_seen
                train_message = (
                    _format_best(
                        "train",
                        best_train_loss,
                        best_train_tokens,
                        max_tokens=args.max_tokens,
                        elapsed_seconds=time.perf_counter() - training_start_time,
                    )
                    if train_improved
                    else (
                        f"train update={data_step} optimizer_step={optimizer_step} "
                        f"tokens={tokens_seen} loss={mean_loss:.6f} "
                        f"ppl={train_perplexity:.3f} lr={learning_rate:.3e} "
                        f"tok/s={throughput:.0f}"
                    )
                )
                logger.log(
                    train_message,
                    console=train_improved,
                    event="train",
                    data_step=data_step,
                    optimizer_step=optimizer_step,
                    tokens_seen=tokens_seen,
                    loss=mean_loss,
                    perplexity=train_perplexity,
                    best_train_loss=best_train_loss,
                    best_train_perplexity=_safe_perplexity(best_train_loss),
                    best_train_tokens=best_train_tokens,
                    learning_rate=learning_rate,
                    tokens_per_second=throughput,
                )
                window_nll = 0.0
                window_targets = 0
                window_updates = 0
                window_train_seconds = 0.0
                window_start_tokens = tokens_seen

            val_improved = False
            if should_eval:
                metrics = evaluate(
                    base_model,
                    val_loader,
                    context.device,
                    amp_enabled,
                    amp_dtype,
                    context,
                )
                val_improved = metrics["loss"] < best_val_loss
                if val_improved:
                    best_val_loss = metrics["loss"]
                    best_val_tokens = tokens_seen
                validation_message = (
                    _format_best(
                        "val",
                        best_val_loss,
                        best_val_tokens,
                        max_tokens=args.max_tokens,
                        elapsed_seconds=time.perf_counter() - training_start_time,
                    )
                    if val_improved
                    else (
                        f"validation tokens={tokens_seen} "
                        f"loss={metrics['loss']:.6f} "
                        f"ppl={metrics['perplexity']:.3f}"
                    )
                )
                logger.log(
                    validation_message,
                    console=val_improved,
                    event="validation",
                    optimizer_step=optimizer_step,
                    tokens_seen=tokens_seen,
                    best_val_loss=best_val_loss,
                    best_val_perplexity=_safe_perplexity(best_val_loss),
                    best_val_tokens=best_val_tokens,
                    **metrics,
                )
                train_model.train()
                next_eval = advance_interval(
                    next_eval, args.eval_every_tokens, tokens_seen
                )

            if should_save or val_improved:
                state = checkpoint_state(
                    model=base_model,
                    optimizer=optimizer,
                    scaler=scaler,
                    model_type="transformer",
                    model_config=config.to_dict(),
                    tokenizer_config=data_info.tokenizer_config(),
                    data_config={
                        "sequence_length": args.sequence_length,
                        "dtype": data_info.dtype,
                        "vocab_size": data_info.vocab_size,
                        "manifest_fingerprint": data_info.manifest_fingerprint,
                        "train_sampler": TRAIN_SAMPLER_VERSION,
                    },
                    args=vars(args),
                    optimizer_step=optimizer_step,
                    data_step=data_step,
                    tokens_seen=tokens_seen,
                    best_train_loss=best_train_loss,
                    best_train_tokens=best_train_tokens,
                    best_val_loss=best_val_loss,
                    best_val_tokens=best_val_tokens,
                    train_window_nll=window_nll,
                    train_window_targets=window_targets,
                    train_window_updates=window_updates,
                    train_sample_cursor=train_sample_cursor,
                    context=context,
                )
                # Keep latest.pt synchronized with validation-best thresholds.
                paths: list[Path] = [run_dir / "latest.pt"]
                if should_save and tokens_seen >= next_save:
                    paths.append(run_dir / f"step_{data_step:08d}.pt")
                if val_improved:
                    paths.append(run_dir / "best.pt")
                save_checkpoints(state, paths, context)
                logger.log(
                    f"Saved checkpoint at update={data_step}, tokens={tokens_seen}.",
                    event="checkpoint",
                    data_step=data_step,
                    optimizer_step=optimizer_step,
                    tokens_seen=tokens_seen,
                    files=[path.name for path in paths],
                )
                if should_save:
                    next_save = advance_interval(
                        next_save, args.save_every_tokens, tokens_seen
                    )

        elapsed_tensor = torch.tensor(
            time.perf_counter() - training_start_time,
            device=context.device,
            dtype=torch.float64,
        )
        if context.distributed:
            dist.all_reduce(elapsed_tensor, op=dist.ReduceOp.MAX)
        elapsed_seconds = float(elapsed_tensor.item())
        last_train_ppl = (
            None if last_train_loss is None else _safe_perplexity(last_train_loss)
        )
        best_val_ppl = _safe_perplexity(best_val_loss)
        complete_message = (
            f"Complete | Params={_format_parameter_count(total_parameters)} | "
            f"Tokens={tokens_seen:,} | "
            f"{_format_best('train', best_train_loss, best_train_tokens)} | "
            f"{_format_best('val', best_val_loss, best_val_tokens)}"
        )
        logger.log(
            complete_message,
            console=True,
            event="complete",
            data_step=data_step,
            optimizer_step=optimizer_step,
            tokens_seen=tokens_seen,
            total_parameters=total_parameters,
            trainable_parameters=trainable_parameters,
            elapsed_seconds=elapsed_seconds,
            last_train_loss=last_train_loss,
            last_train_perplexity=last_train_ppl,
            last_train_tokens=last_train_tokens,
            best_train_loss=best_train_loss,
            best_train_perplexity=_safe_perplexity(best_train_loss),
            best_train_tokens=best_train_tokens,
            best_val_loss=best_val_loss,
            best_val_perplexity=best_val_ppl,
            best_val_tokens=best_val_tokens,
        )
    finally:
        if logger is not None:
            logger.close()
        cleanup_distributed(context)


if __name__ == "__main__":
    main()
