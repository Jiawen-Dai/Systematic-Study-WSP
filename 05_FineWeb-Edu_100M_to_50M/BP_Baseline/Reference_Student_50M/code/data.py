"""Data preparation and fixed-block loading for causal language modeling.

The training format is a set of flat binary token shards plus ``meta.json``.
Blocks are packed and contain no padding; the model performs the one-token
causal shift internally.
"""

from __future__ import annotations

import argparse
import bisect
import glob
import hashlib
import json
import os
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from tokenization import (
    DEFAULT_TOKENIZER,
    GPT2_TOKENIZER,
    GPT2_VOCAB_SIZE,
    add_tokenizer_arguments,
    load_tokenizer,
    tokenizer_fingerprint,
    tokenizer_spec,
)

TRAIN_SAMPLER_VERSION = "feistel_target_disjoint_v1"
MAX_OPEN_SHARDS_PER_WORKER = 128
_UINT64_MASK = (1 << 64) - 1


def _numpy_dtype(name: str) -> np.dtype:
    aliases = {
        "uint16": np.dtype(np.uint16),
        "u16": np.dtype(np.uint16),
        "uint32": np.dtype(np.uint32),
        "u32": np.dtype(np.uint32),
    }
    try:
        return aliases[str(name).lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported token dtype {name!r}; use uint16 or uint32.") from exc


def _splitmix64(value: int) -> int:
    """Stable 64-bit mixer used by the stateless training permutation."""

    value = (int(value) + 0x9E3779B97F4A7C15) & _UINT64_MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _UINT64_MASK
    return (value ^ (value >> 31)) & _UINT64_MASK


@lru_cache(maxsize=128)
def _feistel_round_keys(key: int) -> tuple[int, ...]:
    """Derive and cache the six round keys used by one logical epoch."""

    return tuple(
        _splitmix64(
            int(key)
            ^ (((round_index + 1) * 0xD1B54A32D192ED03) & _UINT64_MASK)
        )
        for round_index in range(6)
    )


def _feistel_permute(value: int, half_bits: int, key: int) -> int:
    """Permute one value in an even-bit power-of-two domain."""

    half_mask = (1 << half_bits) - 1
    left = (int(value) >> half_bits) & half_mask
    right = int(value) & half_mask
    for round_key in _feistel_round_keys(int(key) & _UINT64_MASK):
        round_value = _splitmix64(right ^ round_key) & half_mask
        left, right = right, (left ^ round_value) & half_mask
    return (left << half_bits) | right


def _bounded_permutation(index: int, size: int, key: int) -> int:
    """Map ``index`` through a deterministic permutation of ``range(size)``.

    A Feistel network permutes the smallest even-bit power-of-two domain that
    contains ``size``.  Cycle walking restricts that permutation to
    ``[0, size)`` without introducing collisions or modulo bias.
    """

    index = int(index)
    size = int(size)
    if size <= 0:
        raise ValueError(f"Permutation size must be positive, got {size}.")
    if index < 0 or index >= size:
        raise IndexError(index)
    if size == 1:
        return 0

    domain_bits = (size - 1).bit_length()
    if domain_bits % 2:
        domain_bits += 1
    half_bits = domain_bits // 2

    value = index
    while True:
        value = _feistel_permute(value, half_bits=half_bits, key=key)
        if value < size:
            return value


@dataclass(frozen=True)
class TokenDataInfo:
    data_root: str
    tokenizer_name: str
    tokenizer_revision: Optional[str]
    vocab_size: int
    eos_token_id: int
    pad_token_id: int
    dtype: str
    train_tokens: int
    val_tokens: int
    train_shards: tuple[str, ...]
    val_shards: tuple[str, ...]
    manifest_fingerprint: str
    tokenizer_fingerprint: Optional[str] = None

    def tokenizer_config(self) -> dict[str, Any]:
        config = {
            "name": self.tokenizer_name,
            "revision": self.tokenizer_revision,
            "vocab_size": self.vocab_size,
            "eos_token_id": self.eos_token_id,
            "pad_token_id": self.pad_token_id,
        }
        if self.tokenizer_fingerprint is not None:
            config["fingerprint"] = self.tokenizer_fingerprint
        return config


def _resolve_shards(root: Path, values: Sequence[str], pattern: str) -> tuple[str, ...]:
    if values:
        paths = tuple(str(root / value) for value in values)
    else:
        paths = tuple(sorted(glob.glob(str(root / pattern))))
    if not paths:
        raise FileNotFoundError(f"No shards found under {root} matching {pattern!r}.")
    missing = [path for path in paths if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(f"Missing token shards: {missing}")
    return paths


def load_data_info(
    data_root: str | os.PathLike[str], *, tokenizer: Optional[str] = None
) -> TokenDataInfo:
    """Load and validate the token-shard metadata."""

    root = Path(data_root).expanduser().resolve()
    meta_path = root / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"{meta_path} does not exist. Run `python data.py prepare ...` first."
        )
    meta_bytes = meta_path.read_bytes()
    meta = json.loads(meta_bytes.decode("utf-8"))

    tokenizer_name = str(meta.get("tokenizer_name", GPT2_TOKENIZER))
    spec = tokenizer_spec(tokenizer_name)
    if tokenizer is not None and tokenizer_spec(tokenizer) != spec:
        raise ValueError(
            f"Dataset uses {spec.name}, but --tokenizer selects {tokenizer}. "
            "Use matching token shards; changing the flag does not convert token IDs."
        )
    vocab_size = int(meta.get("vocab_size", spec.vocab_size))
    if vocab_size != spec.vocab_size:
        raise ValueError(
            f"{spec.name} vocabulary must contain {spec.vocab_size} tokens, got {vocab_size}."
        )

    dtype_name = str(meta.get("dtype", "uint16"))
    dtype = _numpy_dtype(dtype_name)
    if vocab_size - 1 > np.iinfo(dtype).max:
        raise ValueError(
            f"{dtype_name} cannot represent this vocabulary; Llama shards require uint32."
        )
    eos_token_id = int(meta.get("eos_token_id", spec.eos_token_id))
    pad_token_id = int(meta.get("pad_token_id", spec.eos_token_id))
    if not 0 <= eos_token_id < vocab_size or not 0 <= pad_token_id < vocab_size:
        raise ValueError("EOS/pad token ids must lie inside the selected vocabulary.")
    if eos_token_id != spec.eos_token_id:
        raise ValueError(f"{spec.name} requires EOS token id {spec.eos_token_id}.")

    train_shards = _resolve_shards(
        root, meta.get("train_shards", ()), "train_*.bin"
    )
    val_shards = _resolve_shards(root, meta.get("val_shards", ()), "val_*.bin")
    fingerprint = hashlib.sha256(meta_bytes)
    for path in (*train_shards, *val_shards):
        shard_path = Path(path)
        fingerprint.update(shard_path.name.encode("utf-8"))
        fingerprint.update(str(shard_path.stat().st_size).encode("ascii"))
    return TokenDataInfo(
        data_root=str(root),
        tokenizer_name=tokenizer_name,
        tokenizer_revision=meta.get("tokenizer_revision"),
        vocab_size=vocab_size,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        dtype=dtype_name,
        train_tokens=int(meta.get("train_tokens", 0)),
        val_tokens=int(meta.get("val_tokens", 0)),
        train_shards=train_shards,
        val_shards=val_shards,
        manifest_fingerprint=fingerprint.hexdigest(),
        tokenizer_fingerprint=meta.get("tokenizer_fingerprint"),
    )


class _BinaryDatasetBase(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, paths: Sequence[str], sequence_length: int, dtype: str) -> None:
        super().__init__()
        if sequence_length < 2:
            raise ValueError("sequence_length must be at least 2.")
        self.sequence_length = int(sequence_length)
        self.dtype_name = str(dtype).lower()
        self.dtype = _numpy_dtype(self.dtype_name)
        self.paths: list[str] = []
        self.sizes: list[int] = []
        self._array_cache: OrderedDict[int, np.memmap] = OrderedDict()
        self._array_cache_pid = os.getpid()

        for path in paths:
            size_bytes = os.path.getsize(path)
            if size_bytes % self.dtype.itemsize != 0:
                raise ValueError(
                    f"Shard {path} has {size_bytes} bytes, not divisible by "
                    f"dtype itemsize {self.dtype.itemsize}."
                )
            token_count = size_bytes // self.dtype.itemsize
            if token_count < self.sequence_length:
                warnings.warn(
                    f"Ignoring short shard {path}: {token_count} tokens < "
                    f"sequence_length={self.sequence_length}.",
                    stacklevel=2,
                )
                continue
            self.paths.append(str(path))
            self.sizes.append(int(token_count))
        if not self.paths:
            raise ValueError("No shard contains one complete sequence block.")

    def __getstate__(self) -> dict[str, Any]:
        # Worker processes must create their own file mappings.  Keeping the
        # cache out of pickle also prevents inherited descriptors when a dataset
        # has already been inspected in the parent process.
        state = dict(self.__dict__)
        state["_array_cache"] = OrderedDict()
        state["_array_cache_pid"] = None
        return state

    @staticmethod
    def _close_memmap(array: np.memmap) -> None:
        mapping = getattr(array, "_mmap", None)
        if mapping is not None:
            mapping.close()

    def _array(self, shard: int) -> np.memmap:
        """Open one shard on demand and retain only a bounded worker-local LRU."""

        shard = int(shard)
        current_pid = os.getpid()
        if self._array_cache_pid != current_pid:
            for inherited in self._array_cache.values():
                self._close_memmap(inherited)
            self._array_cache = OrderedDict()
            self._array_cache_pid = current_pid
        try:
            array = self._array_cache.pop(shard)
        except KeyError:
            array = np.memmap(self.paths[shard], mode="r", dtype=self.dtype)
        self._array_cache[shard] = array

        while len(self._array_cache) > MAX_OPEN_SHARDS_PER_WORKER:
            _, evicted = self._array_cache.popitem(last=False)
            self._close_memmap(evicted)
        return array

    def _tensor_slice(self, shard: int, start: int) -> torch.Tensor:
        values = np.asarray(
            self._array(shard)[start : start + self.sequence_length],
            dtype=np.int64,
        )
        return torch.from_numpy(values.copy())


class StatelessRandomBlockDataset(_BinaryDatasetBase):
    """Globally shuffled target-disjoint blocks, without replacement per epoch.

    Consecutive blocks inside a shard use ``stride = sequence_length - 1``.
    They share only the boundary context token, so their shifted language-model
    targets never overlap.  A stateless permutation visits every block exactly
    once per logical epoch.  Interleaving global positions across ranks keeps
    rank-local streams disjoint and makes resume independent of worker
    scheduling and prefetching.
    """

    def __init__(
        self,
        paths: Sequence[str],
        sequence_length: int,
        dtype: str,
        samples: int,
        seed: int,
        rank: int,
        start_sample: int = 0,
        world_size: int = 1,
    ) -> None:
        super().__init__(paths, sequence_length, dtype)
        if samples <= 0:
            raise ValueError(f"samples must be positive, got {samples}.")
        if start_sample < 0:
            raise ValueError(f"start_sample must be non-negative, got {start_sample}.")
        if world_size <= 0 or not 0 <= rank < world_size:
            raise ValueError(f"Invalid rank/world_size pair: {rank}/{world_size}.")
        self.samples = int(samples)
        self.seed = int(seed) & _UINT64_MASK
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.start_sample = int(start_sample)
        self.stride = self.sequence_length - 1
        self.blocks_per_shard = [
            1 + (size - self.sequence_length) // self.stride for size in self.sizes
        ]
        self.cumulative_blocks = np.cumsum(
            self.blocks_per_shard, dtype=np.int64
        ).tolist()
        self.total_blocks = int(self.cumulative_blocks[-1])

    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        index = int(index)
        if index < 0 or index >= self.samples:
            raise IndexError(index)

        local_position = self.start_sample + index
        global_position = local_position * self.world_size + self.rank
        epoch, epoch_position = divmod(global_position, self.total_blocks)
        epoch_key = _splitmix64(
            self.seed
            ^ (((epoch + 1) * 0x9E3779B97F4A7C15) & _UINT64_MASK)
        )
        block = _bounded_permutation(
            epoch_position,
            size=self.total_blocks,
            key=epoch_key,
        )

        shard = bisect.bisect_right(self.cumulative_blocks, block)
        previous = 0 if shard == 0 else self.cumulative_blocks[shard - 1]
        block_in_shard = int(block - previous)
        start = block_in_shard * self.stride
        return {"input_ids": self._tensor_slice(shard, start)}


class SequentialBlockDataset(_BinaryDatasetBase):
    """All non-overlapping validation blocks, including exact final blocks."""

    def __init__(
        self,
        paths: Sequence[str],
        sequence_length: int,
        dtype: str,
        max_samples: Optional[int] = None,
    ) -> None:
        super().__init__(paths, sequence_length, dtype)
        self.blocks_per_shard = [size // self.sequence_length for size in self.sizes]
        self.cumulative_blocks = np.cumsum(
            self.blocks_per_shard, dtype=np.int64
        ).tolist()
        total = int(self.cumulative_blocks[-1])
        self.samples = total if max_samples is None else min(total, int(max_samples))
        if self.samples <= 0:
            raise ValueError("Validation dataset contains no complete block.")

    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        index = int(index)
        if index < 0 or index >= self.samples:
            raise IndexError(index)
        shard = bisect.bisect_right(self.cumulative_blocks, index)
        previous = 0 if shard == 0 else self.cumulative_blocks[shard - 1]
        block_index = index - previous
        return {
            "input_ids": self._tensor_slice(
                shard, block_index * self.sequence_length
            )
        }


class DistributedStrideSampler(Sampler[int]):
    """Non-padding distributed sampler for unbiased validation metrics."""

    def __init__(self, dataset: Dataset[Any], rank: int, world_size: int) -> None:
        if world_size <= 0 or not 0 <= rank < world_size:
            raise ValueError(f"Invalid rank/world_size pair: {rank}/{world_size}.")
        self.dataset = dataset
        self.rank = int(rank)
        self.world_size = int(world_size)

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self) -> int:
        remaining = len(self.dataset) - self.rank
        return 0 if remaining <= 0 else (remaining + self.world_size - 1) // self.world_size


def build_dataloaders(
    data_root: str,
    sequence_length: int,
    batch_size: int,
    eval_batch_size: int,
    num_workers: int,
    seed: int,
    rank: int = 0,
    world_size: int = 1,
    train_start_sample: int = 0,
    train_samples: int = 100_000_000,
    max_eval_samples: Optional[int] = None,
    pin_memory: bool = True,
    tokenizer: Optional[str] = None,
) -> tuple[DataLoader, DataLoader, TokenDataInfo]:
    """Build rank-aware training and validation loaders."""

    if batch_size <= 0 or eval_batch_size <= 0:
        raise ValueError("batch_size and eval_batch_size must be positive.")
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative.")

    info = load_data_info(data_root, tokenizer=tokenizer)
    train_dataset = StatelessRandomBlockDataset(
        info.train_shards,
        sequence_length=sequence_length,
        dtype=info.dtype,
        samples=train_samples,
        seed=seed,
        rank=rank,
        start_sample=train_start_sample,
        world_size=world_size,
    )
    val_dataset = SequentialBlockDataset(
        info.val_shards,
        sequence_length=sequence_length,
        dtype=info.dtype,
        max_samples=max_eval_samples,
    )
    if len(train_dataset) < batch_size:
        raise ValueError(
            f"train_samples={len(train_dataset)} is smaller than batch_size={batch_size}."
        )

    common: dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": bool(pin_memory),
    }
    if num_workers > 0:
        common.update(persistent_workers=True, prefetch_factor=2)

    # DataLoader creates worker base seeds when an iterator is constructed.
    # Dedicated generators keep that bookkeeping from consuming the model's
    # dropout RNG, which is necessary for exact same-world-size resume.
    train_generator = torch.Generator().manual_seed(seed + 10_003 * rank)
    val_generator = torch.Generator().manual_seed(seed + 20_011 * rank)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        generator=train_generator,
        **common,
    )
    val_sampler = (
        DistributedStrideSampler(val_dataset, rank=rank, world_size=world_size)
        if world_size > 1
        else None
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        sampler=val_sampler,
        shuffle=False,
        drop_last=False,
        generator=val_generator,
        **common,
    )
    return train_loader, val_loader, info


def move_batch_to_device(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {
        name: tensor.to(device, non_blocking=device.type == "cuda")
        for name, tensor in batch.items()
    }


def load_gpt2_tokenizer(revision: Optional[str] = None):
    """Backward-compatible explicit GPT-2 loader."""
    return load_tokenizer("gpt2", revision=revision)


class _TokenShardWriter:
    """Incremental, atomically finalized binary shard writer."""

    def __init__(
        self,
        output_dir: Path,
        prefix: str,
        dtype: np.dtype,
        shard_tokens: int,
        vocab_size: int,
    ) -> None:
        self.output_dir = output_dir
        self.prefix = prefix
        self.dtype = dtype
        self.shard_tokens = int(shard_tokens)
        self.vocab_size = int(vocab_size)
        if self.vocab_size - 1 > np.iinfo(dtype).max:
            raise ValueError("Token storage dtype cannot represent the full vocabulary.")
        self.total_tokens = 0
        self.current_tokens = 0
        self.shard_index = 0
        self.shards: list[str] = []
        self._handle = None
        self._temporary_path: Optional[Path] = None

    def _open(self) -> None:
        final_name = f"{self.prefix}_{self.shard_index:05d}.bin"
        self._temporary_path = self.output_dir / f".{final_name}.tmp"
        self._handle = self._temporary_path.open("wb")

    def _finish_shard(self) -> None:
        if self._handle is None or self._temporary_path is None:
            return
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()
        final_name = f"{self.prefix}_{self.shard_index:05d}.bin"
        os.replace(self._temporary_path, self.output_dir / final_name)
        self.shards.append(final_name)
        self.shard_index += 1
        self.current_tokens = 0
        self._handle = None
        self._temporary_path = None

    def write(self, token_ids: Sequence[int]) -> None:
        if not token_ids:
            return
        array = np.asarray(token_ids, dtype=np.int64)
        if array.min(initial=0) < 0 or array.max(initial=0) >= self.vocab_size:
            raise ValueError("Token id lies outside the selected vocabulary.")
        offset = 0
        while offset < array.size:
            if self._handle is None:
                self._open()
            available = self.shard_tokens - self.current_tokens
            chunk = array[offset : offset + available].astype(self.dtype, copy=False)
            chunk.tofile(self._handle)
            written = int(chunk.size)
            self.current_tokens += written
            self.total_tokens += written
            offset += written
            if self.current_tokens == self.shard_tokens:
                self._finish_shard()

    def close(self) -> None:
        if self._handle is not None:
            self._finish_shard()


def prepare_huggingface_dataset(
    output_dir: str,
    dataset_name: str,
    dataset_config: Optional[str],
    split: str,
    text_column: str,
    train_tokens: int,
    val_tokens: int,
    shard_tokens: int,
    seed: int,
    shuffle_buffer: int,
    tokenizer_revision: Optional[str],
    overwrite: bool,
    *,
    tokenizer_name: str = DEFAULT_TOKENIZER,
    tokenizer_path: Optional[str] = None,
    local_files_only: bool = False,
    data_files: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Stream, tokenize, and atomically shard a text dataset.

    The validation/training transition occurs only between documents, so one
    document can never appear in both splits.  Token targets may therefore be
    exceeded by up to one document.
    """

    if min(train_tokens, val_tokens, shard_tokens) <= 0:
        raise ValueError("train_tokens, val_tokens, and shard_tokens must be positive.")
    if shuffle_buffer < 0:
        raise ValueError("shuffle_buffer must be non-negative.")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Data preparation requires `pip install datasets`.") from exc

    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    existing = list(root.glob("train_*.bin")) + list(root.glob("val_*.bin"))
    if (root / "meta.json").exists():
        existing.append(root / "meta.json")
    if existing and not overwrite:
        raise FileExistsError(
            f"{root} already contains prepared data. Pass --overwrite to replace it."
        )
    spec = tokenizer_spec(tokenizer_name)
    tokenizer = load_tokenizer(
        tokenizer_name,
        revision=tokenizer_revision,
        path=tokenizer_path,
        local_files_only=local_files_only,
    )
    if overwrite:
        for path in existing:
            path.unlink()

    dtype = np.dtype(np.uint16 if len(tokenizer) <= 65_536 else np.uint32)
    dataset = load_dataset(
        dataset_name,
        dataset_config,
        split=split,
        streaming=True,
        **({"data_files": list(data_files)} if data_files else {}),
    )
    if shuffle_buffer > 0:
        dataset = dataset.shuffle(seed=seed, buffer_size=shuffle_buffer)

    val_writer = _TokenShardWriter(
        root, "val", dtype, shard_tokens, len(tokenizer)
    )
    train_writer = _TokenShardWriter(
        root, "train", dtype, shard_tokens, len(tokenizer)
    )
    phase = "val"
    documents = {"val": 0, "train": 0}
    try:
        for row in dataset:
            text = row.get(text_column)
            if not isinstance(text, str) or not text:
                continue
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            token_ids.append(int(tokenizer.eos_token_id))

            if phase == "val" and val_writer.total_tokens >= val_tokens:
                phase = "train"
            if phase == "train" and train_writer.total_tokens >= train_tokens:
                break

            if phase == "val":
                val_writer.write(token_ids)
            else:
                train_writer.write(token_ids)
            documents[phase] += 1
    finally:
        val_writer.close()
        train_writer.close()

    if val_writer.total_tokens < val_tokens or train_writer.total_tokens < train_tokens:
        raise RuntimeError(
            "Dataset stream ended before reaching the requested token budgets: "
            f"val={val_writer.total_tokens}/{val_tokens}, "
            f"train={train_writer.total_tokens}/{train_tokens}."
        )

    meta: dict[str, Any] = {
        "format_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset_name,
        "dataset_config": dataset_config,
        "dataset_split": split,
        "text_column": text_column,
        "seed": int(seed),
        "tokenizer_name": spec.name,
        "tokenizer_revision": tokenizer_revision,
        "vocab_size": len(tokenizer),
        "eos_token_id": int(tokenizer.eos_token_id),
        "pad_token_id": int(tokenizer.pad_token_id),
        "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
        "dtype": dtype.name,
        "train_tokens": train_writer.total_tokens,
        "val_tokens": val_writer.total_tokens,
        "train_documents": documents["train"],
        "val_documents": documents["val"],
        "train_shards": train_writer.shards,
        "val_shards": val_writer.shards,
    }
    tokenizer.save_pretrained(root / "tokenizer")
    temporary_meta = root / ".meta.json.tmp"
    with temporary_meta.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_meta, root / "meta.json")
    return meta


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Prepare streamed text shards.")
    prepare.add_argument("--output-dir", required=True)
    prepare.add_argument("--dataset-name", default="HuggingFaceFW/fineweb-edu")
    prepare.add_argument("--dataset-config", default="sample-10BT")
    prepare.add_argument(
        "--data-files",
        nargs="+",
        default=None,
        help="Local Parquet/JSON files or quoted glob patterns for datasets.load_dataset.",
    )
    prepare.add_argument("--split", default="train")
    prepare.add_argument("--text-column", default="text")
    prepare.add_argument("--train-tokens", type=int, default=1_000_000_000)
    prepare.add_argument("--val-tokens", type=int, default=10_000_000)
    prepare.add_argument("--shard-tokens", type=int, default=10_000_000)
    prepare.add_argument("--seed", type=int, default=137)
    prepare.add_argument("--shuffle-buffer", type=int, default=10_000)
    add_tokenizer_arguments(prepare, load_files=True)
    prepare.add_argument("--overwrite", action="store_true")

    inspect = subparsers.add_parser("inspect", help="Print validated metadata.")
    inspect.add_argument("--data-root", required=True)
    add_tokenizer_arguments(inspect)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "prepare":
        meta = prepare_huggingface_dataset(
            output_dir=args.output_dir,
            dataset_name=args.dataset_name,
            dataset_config=args.dataset_config,
            split=args.split,
            text_column=args.text_column,
            train_tokens=args.train_tokens,
            val_tokens=args.val_tokens,
            shard_tokens=args.shard_tokens,
            seed=args.seed,
            shuffle_buffer=args.shuffle_buffer,
            tokenizer_revision=args.tokenizer_revision,
            overwrite=args.overwrite,
            tokenizer_name=args.tokenizer,
            tokenizer_path=args.tokenizer_path,
            local_files_only=args.local_files_only,
            data_files=args.data_files,
        )
        print(json.dumps(meta, indent=2, sort_keys=True))
    else:
        info = load_data_info(args.data_root, tokenizer=args.tokenizer)
        print(json.dumps(info.__dict__, indent=2))


if __name__ == "__main__":
    main()


__all__ = [
    "DistributedStrideSampler",
    "GPT2_TOKENIZER",
    "GPT2_VOCAB_SIZE",
    "MAX_OPEN_SHARDS_PER_WORKER",
    "SequentialBlockDataset",
    "StatelessRandomBlockDataset",
    "TRAIN_SAMPLER_VERSION",
    "TokenDataInfo",
    "build_dataloaders",
    "load_data_info",
    "load_gpt2_tokenizer",
    "move_batch_to_device",
    "prepare_huggingface_dataset",
]
