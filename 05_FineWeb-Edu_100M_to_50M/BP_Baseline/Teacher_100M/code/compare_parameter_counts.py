"""Verify pre-RMSNorm/RoPE counts with default and wider GPT-2 backbones.

This script intentionally does not import the comparison model or PyTorch, so
the standalone Transformer package has no source dependency on WONN.
"""

REFERENCE_PARAMETER_COUNT = 229_983_313
EXPECTED_TRANSFORMER_PARAMETER_COUNT = 228_891_648
EXPECTED_LLAMA_PARAMETER_COUNT = 104_215_040


def transformer_parameter_count(
    *,
    vocab_size: int = 128_256,
    max_seq_len: int = 2_048,
    d_model: int = 512,
    num_layers: int = 12,
    d_ff: int = 1_408,
    linear_bias: bool = False,
    tie_word_embeddings: bool = True,
) -> int:
    """Count parameters for the exact architecture in ``transformer.py``.

    ``max_seq_len`` is retained for callers passing model dimensions, but does
    not affect parameter count: RoPE has no trainable position table.
    """

    token_embedding = vocab_size * d_model
    untied_head = 0 if tie_word_embeddings else vocab_size * d_model

    # Each block has two RMSNorms, fused QKV and output projections, and SwiGLU.
    # Attention/FFN biases are optional for loading the previous baseline.
    rms_norms = 2 * d_model
    attention = d_model * (3 * d_model) + linear_bias * (3 * d_model)
    attention += d_model * d_model + linear_bias * d_model
    gate_projection = d_model * d_ff + linear_bias * d_ff
    up_projection = d_model * d_ff + linear_bias * d_ff
    down_projection = d_ff * d_model + linear_bias * d_model
    feed_forward = gate_projection + up_projection + down_projection
    per_block = rms_norms + attention + feed_forward

    final_norm = d_model
    return (
        token_embedding
        + num_layers * per_block
        + final_norm
        + untied_head
    )


def main() -> None:
    llama_parameters = transformer_parameter_count()
    transformer_parameters = transformer_parameter_count(
        vocab_size=50_257, max_seq_len=1_024, d_model=1_024,
        num_layers=12, d_ff=2_048, linear_bias=True, tie_word_embeddings=False,
    )
    difference = transformer_parameters - REFERENCE_PARAMETER_COUNT
    relative = 100.0 * difference / REFERENCE_PARAMETER_COUNT

    print(f"Default Llama Transformer:       {llama_parameters:,}")
    print(f"GPT-2 RoPE Transformer, D=1024:   {transformer_parameters:,}")
    print(f"Legacy GPT-2 WONN reference:     {REFERENCE_PARAMETER_COUNT:,}")
    print(f"GPT-2 difference:               {difference:+,} ({relative:+.6f}%)")

    if (
        transformer_parameters != EXPECTED_TRANSFORMER_PARAMETER_COUNT
        or llama_parameters != EXPECTED_LLAMA_PARAMETER_COUNT
    ):
        raise RuntimeError("Unexpected Transformer parameter count.")


if __name__ == "__main__":
    main()
