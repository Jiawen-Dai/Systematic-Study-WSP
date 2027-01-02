"""Base GPT-2 / Llama-3.1 tokenizers, matching AttractorV1/V2 preprocessing.

Training reads metadata only. Tokenizer files are loaded exclusively during
data preparation or inference; no pretrained model weights are loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GPT2_TOKENIZER = "gpt2"
GPT2_VOCAB_SIZE = 50_257
LLAMA_TOKENIZER = "meta-llama/Llama-3.1-8B"
LLAMA_VOCAB_SIZE = 128_256
DEFAULT_TOKENIZER = "llama"


@dataclass(frozen=True)
class TokenizerSpec:
    name: str
    vocab_size: int
    eos_token_id: int
    bos_token_id: int | None = None


GPT2 = TokenizerSpec(GPT2_TOKENIZER, GPT2_VOCAB_SIZE, 50_256)
LLAMA = TokenizerSpec(LLAMA_TOKENIZER, LLAMA_VOCAB_SIZE, 128_001, 128_000)


def tokenizer_spec(name: str = DEFAULT_TOKENIZER) -> TokenizerSpec:
    if name == GPT2.name:
        return GPT2
    if name in {"llama", LLAMA.name, "meta-llama/Meta-Llama-3.1-8B"}:
        return LLAMA
    raise ValueError(f"Unsupported tokenizer {name!r}; select gpt2 or llama.")


def add_tokenizer_arguments(
    parser: argparse._ActionsContainer, *, load_files: bool = False
) -> None:
    parser.add_argument(
        "--tokenizer",
        choices=("gpt2", "llama"),
        default=DEFAULT_TOKENIZER,
        help="Base tokenizer (default: %(default)s); must match shards/checkpoint.",
    )
    if load_files:
        parser.add_argument(
            "--tokenizer-path",
            default=None,
            help="Local tokenizer directory; a path disables tokenizer downloads.",
        )
        parser.add_argument("--tokenizer-revision", default=None)
        parser.add_argument("--local-files-only", action="store_true")


def load_tokenizer(
    name: str = DEFAULT_TOKENIZER,
    revision: str | None = None,
    *,
    path: str | None = None,
    local_files_only: bool = False,
):
    """Load a base tokenizer without adding vocabulary entries or chat formatting."""
    spec = tokenizer_spec(name)
    source = spec.name
    if path is not None:
        directory = Path(path).expanduser().resolve()
        if not directory.is_dir():
            raise FileNotFoundError(f"Tokenizer directory does not exist: {directory}")
        source = str(directory)
        local_files_only = True
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Tokenizer support requires `pip install transformers`."
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(
        source,
        revision=revision,
        use_fast=True,
        local_files_only=local_files_only,
        trust_remote_code=False,
    )
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer with tokenizer.json is required.")
    if (
        len(tokenizer) != spec.vocab_size
        or max(tokenizer.get_vocab().values()) != spec.vocab_size - 1
    ):
        raise ValueError(f"{spec.name} requires a {spec.vocab_size}-token vocabulary.")
    if tokenizer.eos_token_id != spec.eos_token_id:
        raise ValueError(
            f"{spec.name} requires EOS id {spec.eos_token_id}; use the base tokenizer."
        )
    if spec.bos_token_id is not None and tokenizer.bos_token_id != spec.bos_token_id:
        raise ValueError(f"{spec.name} requires BOS id {spec.bos_token_id}.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not 0 <= tokenizer.pad_token_id < spec.vocab_size:
        raise ValueError("Padding token id must lie inside the selected vocabulary.")
    return tokenizer


def tokenizer_fingerprint(tokenizer) -> str:
    """Same path-independent backend fingerprint as AttractorV1/V2."""
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    backend.pop("padding", None)
    backend.pop("truncation", None)
    payload = json.dumps(
        backend, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_checkpoint_tokenizer(
    metadata: dict[str, Any],
    vocab_size: int,
    *,
    name: str = DEFAULT_TOKENIZER,
    path: str | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
):
    spec = tokenizer_spec(name)
    # Metadata without a tokenizer name belongs to the original GPT-2 format.
    saved = tokenizer_spec(str(metadata.get("name", GPT2_TOKENIZER)))
    if saved != spec:
        raise ValueError(
            f"Checkpoint uses {saved.name}, but --tokenizer selects {spec.name}."
        )
    if (
        int(metadata.get("vocab_size", -1)) != spec.vocab_size
        or vocab_size != spec.vocab_size
    ):
        raise ValueError("Checkpoint model and tokenizer vocabulary sizes do not match.")
    tokenizer = load_tokenizer(
        name,
        revision=revision if revision is not None else metadata.get("revision"),
        path=path,
        local_files_only=local_files_only,
    )
    if (
        tokenizer.eos_token_id != metadata.get("eos_token_id")
        or tokenizer.pad_token_id != metadata.get("pad_token_id")
    ):
        raise ValueError("Loaded tokenizer special tokens do not match checkpoint metadata.")
    if (
        metadata.get("fingerprint") is not None
        and tokenizer_fingerprint(tokenizer) != metadata["fingerprint"]
    ):
        raise ValueError("Loaded tokenizer mapping does not match the checkpoint fingerprint.")
    return tokenizer
