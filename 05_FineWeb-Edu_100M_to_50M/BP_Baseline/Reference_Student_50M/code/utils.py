"""Training, distributed, logging, and checkpoint utilities."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import shutil
import tempfile
import warnings
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn


def str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}.")


@dataclass(frozen=True)
class DistributedContext:
    device: torch.device
    rank: int
    local_rank: int
    world_size: int
    distributed: bool
    backend: Optional[str]

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    def barrier(self) -> None:
        if self.distributed and dist.is_initialized():
            dist.barrier()


def init_distributed(
    device_request: str = "auto", timeout_minutes: int = 30
) -> DistributedContext:
    """Initialize a torchrun process group when ``WORLD_SIZE > 1``."""

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1

    request = str(device_request).lower()
    if request == "auto":
        use_cuda = torch.cuda.is_available()
    elif request == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is unavailable.")
        use_cuda = True
    elif request == "cpu":
        use_cuda = False
    else:
        raise ValueError("--device must be one of: auto, cuda, cpu.")

    if use_cuda:
        if distributed and local_rank >= torch.cuda.device_count():
            raise RuntimeError(
                f"LOCAL_RANK={local_rank}, but only {torch.cuda.device_count()} CUDA "
                "devices are visible."
            )
        cuda_index = local_rank if distributed else 0
        torch.cuda.set_device(cuda_index)
        device = torch.device("cuda", cuda_index)
        backend = "nccl" if distributed else None
    else:
        device = torch.device("cpu")
        backend = "gloo" if distributed else None

    if distributed:
        dist.init_process_group(
            backend=backend,
            rank=rank,
            world_size=world_size,
            timeout=timedelta(minutes=int(timeout_minutes)),
        )
    return DistributedContext(
        device=device,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        distributed=distributed,
        backend=backend,
    )


def cleanup_distributed(context: DistributedContext) -> None:
    if context.distributed and dist.is_initialized():
        dist.destroy_process_group()


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed user-space and PyTorch RNGs in the current process."""

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
    else:
        torch.backends.cudnn.benchmark = torch.cuda.is_available()


def configure_float32_matmul(allow_tf32: bool) -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")


def amp_dtype_from_name(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    raise ValueError(f"Unknown AMP dtype {name!r}; use bf16 or fp16.")


def validate_amp(device: torch.device, enabled: bool, dtype_name: str) -> bool:
    if not enabled:
        return False
    if device.type == "cpu" and dtype_name == "fp16":
        raise ValueError("FP16 autocast is not supported for this CPU training path.")
    if device.type == "cuda" and dtype_name == "bf16":
        checker = getattr(torch.cuda, "is_bf16_supported", None)
        if checker is not None and not checker():
            raise RuntimeError("This CUDA device does not support BF16 training.")
    return True


def autocast_context(
    device: torch.device, enabled: bool, dtype: torch.dtype
):
    if not enabled:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=True)


def make_grad_scaler(enabled: bool):
    """Create a CUDA FP16 GradScaler across supported PyTorch APIs."""

    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def cosine_learning_rate(
    tokens_seen: int,
    max_tokens: int,
    warmup_tokens: int,
    peak_lr: float,
    min_lr: float,
) -> float:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive.")
    if not 0.0 <= min_lr <= peak_lr:
        raise ValueError("Learning rates must satisfy 0 <= min_lr <= peak_lr.")
    if warmup_tokens > 0 and tokens_seen < warmup_tokens:
        return peak_lr * float(tokens_seen + 1) / float(warmup_tokens)
    if max_tokens <= warmup_tokens:
        return min_lr
    progress = (tokens_seen - warmup_tokens) / float(max_tokens - warmup_tokens)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (peak_lr - min_lr)


def set_learning_rate(optimizer: torch.optim.Optimizer, learning_rate: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(learning_rate)


def build_adamw(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
    betas: tuple[float, float],
    device: torch.device,
    fused: bool,
) -> torch.optim.AdamW:
    """Build AdamW while excluding biases and 1-D norm gains from decay."""

    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        leaf_name = name.rsplit(".", 1)[-1]
        is_bias = leaf_name == "bias" or leaf_name.startswith("bias_")
        (no_decay if is_bias or parameter.ndim < 2 else decay).append(parameter)

    groups = [
        {"params": decay, "weight_decay": float(weight_decay)},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    kwargs: dict[str, Any] = {
        "lr": float(learning_rate),
        "betas": tuple(float(value) for value in betas),
    }
    if fused:
        if device.type != "cuda":
            raise ValueError("Fused AdamW requires CUDA.")
        kwargs["fused"] = True
    try:
        return torch.optim.AdamW(groups, **kwargs)
    except TypeError as exc:
        if fused:
            raise RuntimeError(
                "This PyTorch build does not support fused AdamW; use --fused-adamw false."
            ) from exc
        raise


def reduce_sum(tensor: torch.Tensor, context: DistributedContext) -> torch.Tensor:
    if context.distributed:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def gather_objects(value: Any, context: DistributedContext) -> list[Any]:
    if not context.distributed:
        return [value]
    values: list[Any] = [None for _ in range(context.world_size)]
    dist.all_gather_object(values, value)
    return values


def capture_rng_state(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["torch_cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng_state(state: dict[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda" and "torch_cuda" in state:
        torch.cuda.set_rng_state(state["torch_cuda"], device)


def atomic_torch_save(value: Any, path: str | os.PathLike[str]) -> None:
    """Write a checkpoint through a same-directory temporary file."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(file_descriptor)
    try:
        torch.save(value, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_torch_save_many(
    value: Any, paths: Sequence[str | os.PathLike[str]]
) -> None:
    """Serialize once, then atomically publish the same checkpoint to every path."""

    destinations = list(dict.fromkeys(Path(path) for path in paths))
    if not destinations:
        return
    if len(destinations) == 1:
        atomic_torch_save(value, destinations[0])
        return

    for destination in destinations:
        destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, serialized = tempfile.mkstemp(
        prefix=".checkpoint.", suffix=".tmp", dir=destinations[0].parent
    )
    os.close(file_descriptor)
    staged: list[tuple[str, Path]] = []
    try:
        torch.save(value, serialized)
        for destination in destinations:
            descriptor, temporary = tempfile.mkstemp(
                prefix=f".{destination.name}.",
                suffix=".tmp",
                dir=destination.parent,
            )
            # Track the path before copying so failures clean up partial files.
            staged.append((temporary, destination))
            os.close(descriptor)
            os.unlink(temporary)
            try:
                os.link(serialized, temporary)
            except OSError:
                shutil.copyfile(serialized, temporary)
        for temporary, destination in staged:
            os.replace(temporary, destination)
        staged.clear()
    finally:
        for temporary, _ in staged:
            if os.path.exists(temporary):
                os.unlink(temporary)
        if os.path.exists(serialized):
            os.unlink(serialized)


def atomic_json_dump(value: Any, path: str | os.PathLike[str]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class RunLogger:
    """Rank-zero console and JSONL metric logger."""

    def __init__(self, run_dir: str | os.PathLike[str], enabled: bool) -> None:
        self.enabled = bool(enabled)
        self.path = Path(run_dir) / "metrics.jsonl"
        self._handle = None
        if self.enabled:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._handle = self.path.open("a", encoding="utf-8", buffering=1)
            except OSError as exc:
                warnings.warn(
                    "metrics.jsonl could not be opened; console reporting will "
                    f"continue. {type(exc).__name__}: {exc}",
                    stacklevel=2,
                )

    def log(self, message: str, *, console: bool = False, **metrics: Any) -> None:
        if not self.enabled:
            return
        if console:
            print(message, flush=True)
        if self._handle is not None:
            record = {"message": message, **metrics}
            try:
                self._handle.write(json.dumps(record, sort_keys=True) + "\n")
            except OSError as exc:
                warnings.warn(
                    "metrics.jsonl logging failed and has been disabled for the "
                    f"rest of this run. {type(exc).__name__}: {exc}",
                    stacklevel=2,
                )
                self.close()

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            try:
                handle.close()
            except OSError as exc:
                warnings.warn(
                    "metrics.jsonl could not be closed cleanly; file logging "
                    f"remains disabled. {type(exc).__name__}: {exc}",
                    stacklevel=2,
                )


def maybe_compile(model: nn.Module, enabled: bool, mode: str) -> nn.Module:
    if not enabled:
        return model
    if not hasattr(torch, "compile"):
        raise RuntimeError("torch.compile is unavailable in this PyTorch build.")
    return torch.compile(model, mode=mode, dynamic=False)


def checkpoint_state(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    model_type: str,
    model_config: dict[str, Any],
    tokenizer_config: dict[str, Any],
    data_config: dict[str, Any],
    args: dict[str, Any],
    optimizer_step: int,
    data_step: int,
    tokens_seen: int,
    best_train_loss: float,
    best_train_tokens: Optional[int],
    best_val_loss: float,
    best_val_tokens: Optional[int],
    train_window_nll: float,
    train_window_targets: int,
    train_window_updates: int,
    train_sample_cursor: int,
    context: DistributedContext,
) -> dict[str, Any]:
    """Collect a complete training state; every rank must call this function."""

    rng_states = gather_objects(capture_rng_state(context.device), context)
    cursors = gather_objects(int(train_sample_cursor), context)
    train_window_nlls = gather_objects(float(train_window_nll), context)
    train_window_target_counts = gather_objects(int(train_window_targets), context)
    return {
        "format_version": 1,
        "model_type": str(model_type),
        "model_config": model_config,
        "tokenizer_config": tokenizer_config,
        "data_config": data_config,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "grad_scaler_state": scaler.state_dict() if scaler is not None else None,
        "optimizer_step": int(optimizer_step),
        "data_step": int(data_step),
        "tokens_seen": int(tokens_seen),
        "best_train_loss": float(best_train_loss),
        "best_train_perplexity": (
            math.exp(best_train_loss)
            if best_train_loss < math.log(float("1e308"))
            else float("inf")
        ),
        "best_train_tokens": (
            None if best_train_tokens is None else int(best_train_tokens)
        ),
        "best_val_loss": float(best_val_loss),
        "best_val_perplexity": (
            math.exp(best_val_loss)
            if best_val_loss < math.log(float("1e308"))
            else float("inf")
        ),
        "best_val_tokens": (
            None if best_val_tokens is None else int(best_val_tokens)
        ),
        "train_window_nlls": train_window_nlls,
        "train_window_target_counts": train_window_target_counts,
        "train_window_updates": int(train_window_updates),
        "world_size": int(context.world_size),
        "rng_states": rng_states,
        "train_sample_cursors": cursors,
        "args": args,
    }


def save_checkpoints(
    state: dict[str, Any],
    paths: Sequence[str | os.PathLike[str]],
    context: DistributedContext,
) -> None:
    error: Optional[str] = None
    if context.is_main:
        try:
            atomic_torch_save_many(state, paths)
        except Exception as exc:  # propagate rank-zero I/O failure to every rank
            error = f"{type(exc).__name__}: {exc}"
    if context.distributed:
        result = [error]
        dist.broadcast_object_list(result, src=0)
        error = result[0]
    if error is not None:
        raise RuntimeError(f"Checkpoint save failed on rank zero: {error}")


def load_checkpoint(
    path: str | os.PathLike[str], map_location: str | torch.device = "cpu"
) -> dict[str, Any]:
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError as exc:
        if "weights_only" not in str(exc):
            raise
        checkpoint = torch.load(path, map_location=map_location)
    if not isinstance(checkpoint, dict) or "model_state" not in checkpoint:
        raise ValueError(f"{path} is not a supported text-LM training checkpoint.")
    if int(checkpoint.get("format_version", -1)) != 1:
        raise ValueError(
            f"Unsupported checkpoint format {checkpoint.get('format_version')!r}."
        )
    return checkpoint


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return int(total), int(trainable)


def advance_interval(current: int, interval: int, observed: int) -> int:
    """Return the first interval boundary strictly above ``observed``."""

    if interval <= 0:
        raise ValueError("interval must be positive.")
    if current > observed:
        return current
    return ((observed // interval) + 1) * interval


__all__ = [
    "DistributedContext",
    "RunLogger",
    "advance_interval",
    "amp_dtype_from_name",
    "atomic_json_dump",
    "atomic_torch_save",
    "atomic_torch_save_many",
    "autocast_context",
    "build_adamw",
    "checkpoint_state",
    "cleanup_distributed",
    "configure_float32_matmul",
    "cosine_learning_rate",
    "count_parameters",
    "gather_objects",
    "init_distributed",
    "load_checkpoint",
    "make_grad_scaler",
    "maybe_compile",
    "reduce_sum",
    "restore_rng_state",
    "save_checkpoints",
    "seed_everything",
    "set_learning_rate",
    "str2bool",
    "validate_amp",
]
