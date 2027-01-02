"""Autoregressive text generation from a Transformer checkpoint.

This simple reference path has no KV cache and therefore recomputes the full
causal forward pass after each new token.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import torch

from tokenization import add_tokenizer_arguments, load_checkpoint_tokenizer
from transformer import CausalTransformerLM, TransformerConfig
from utils import (
    amp_dtype_from_name,
    autocast_context,
    load_checkpoint,
    seed_everything,
    str2bool,
    validate_amp,
)


def _resolve_device(value: str) -> torch.device:
    value = value.lower()
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {value!r} was requested, but CUDA is unavailable.")
    return device


def _filter_logits(
    logits: torch.Tensor, top_k: int, top_p: float
) -> torch.Tensor:
    if top_k > 0:
        top_k = min(int(top_k), logits.shape[-1])
        threshold = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probabilities = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probabilities, dim=-1)
        remove = cumulative > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf"))
        logits.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)
    return logits


@torch.inference_mode()
def generate(
    model: CausalTransformerLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    eos_token_id: Optional[int],
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("Generation currently accepts one prompt with shape [1, N].")
    if input_ids.shape[1] == 0:
        raise ValueError("The prompt must contain at least one token.")
    if input_ids.shape[1] + max_new_tokens > model.config.max_seq_len:
        raise ValueError(
            f"Prompt ({input_ids.shape[1]} tokens) + generation "
            f"({max_new_tokens}) exceeds max_seq_len={model.config.max_seq_len}. "
            "Generation is limited to the configured context length; "
            "the context is not silently cropped."
        )

    generated = input_ids
    for _ in range(max_new_tokens):
        with autocast_context(generated.device, amp_enabled, amp_dtype):
            output = model(generated)
        next_logits = output.logits[:, -1, :].float()

        if temperature == 0.0:
            next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            next_logits = _filter_logits(next_logits / temperature, top_k, top_p)
            probabilities = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)

        generated = torch.cat((generated, next_token), dim=1)
        if eos_token_id is not None and int(next_token.item()) == int(eos_token_id):
            break
    return generated


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    add_tokenizer_arguments(parser, load_files=True)
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt")
    prompt.add_argument("--prompt-file")
    parser.add_argument("--output-file", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="0 selects greedy decoding.",
    )
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--stop-at-eos", type=str2bool, default=True)
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--amp", type=str2bool, default=True)
    parser.add_argument("--amp-dtype", choices=("bf16", "fp16"), default="bf16")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.max_new_tokens < 0:
        raise ValueError("--max-new-tokens must be non-negative.")
    if args.temperature < 0.0:
        raise ValueError("--temperature must be non-negative.")
    if args.top_k < 0:
        raise ValueError("--top-k must be non-negative.")
    if not 0.0 < args.top_p <= 1.0:
        raise ValueError("--top-p must lie in (0, 1].")

    device = _resolve_device(args.device)
    amp_enabled = validate_amp(device, args.amp, args.amp_dtype)
    amp_dtype = amp_dtype_from_name(args.amp_dtype)
    seed_everything(args.seed)

    checkpoint = load_checkpoint(args.checkpoint)
    if checkpoint.get("model_type") != "transformer":
        raise ValueError(
            "This standalone inference script only accepts Transformer "
            f"checkpoints; model_type={checkpoint.get('model_type')!r}."
        )
    config = TransformerConfig.from_dict(checkpoint["model_config"])
    tokenizer_meta = checkpoint.get("tokenizer_config", {})
    tokenizer = load_checkpoint_tokenizer(
        tokenizer_meta,
        config.vocab_size,
        name=args.tokenizer,
        path=args.tokenizer_path,
        revision=args.tokenizer_revision,
        local_files_only=args.local_files_only,
    )

    prompt_text = (
        args.prompt
        if args.prompt is not None
        else Path(args.prompt_file).read_text(encoding="utf-8")
    )
    token_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    if not token_ids:
        raise ValueError("The prompt produced zero tokens.")

    model = CausalTransformerLM(config).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    input_ids = torch.tensor([token_ids], device=device, dtype=torch.long)
    generated = generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        eos_token_id=tokenizer.eos_token_id if args.stop_at_eos else None,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
    )
    text = tokenizer.decode(generated[0].tolist(), skip_special_tokens=False)
    print(text)
    if args.output_file is not None:
        Path(args.output_file).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()


__all__ = ["generate"]
