from __future__ import annotations

import io
from unittest.mock import patch

import torch
import torch.nn.functional as F

from compare_parameter_counts import transformer_parameter_count
from transformer import CausalSelfAttention, CausalTransformerLM, RMSNorm, TransformerConfig
from utils import count_parameters


def tiny_config(**overrides) -> TransformerConfig:
    values = {
        "vocab_size": 97,
        "max_seq_len": 16,
        "d_model": 32,
        "num_layers": 2,
        "num_heads": 4,
        "d_ff": 128,
        "embedding_dropout": 0.0,
        "attention_dropout": 0.0,
        "residual_dropout": 0.0,
    }
    values.update(overrides)
    return TransformerConfig(**values)


def test_llama_default_100m_dimensions_count_and_tying() -> None:
    config = TransformerConfig()
    assert (config.d_model, config.num_layers, config.num_heads, config.d_ff) == (
        512,
        12,
        8,
        1_408,
    )
    assert config.tie_word_embeddings is True
    assert config.rms_eps == 1.0e-6
    assert config.rope_base == 10_000.0
    assert config.vocab_size == 128_256
    assert config.max_seq_len == 2_048
    assert config.linear_bias is False
    assert transformer_parameter_count() == 104_215_040

    # Validate the implementation count without allocating a roughly 104.2M-
    # parameter CPU model in the test process.
    with torch.device("meta"):
        model = CausalTransformerLM(config)
    assert count_parameters(model) == (104_215_040, 104_215_040)
    assert all(module.bias is None for module in model.modules()
               if isinstance(module, torch.nn.Linear))
    assert model.lm_head.weight is model.token_embedding.weight


def test_wide_gpt2_parameter_count_with_rope() -> None:
    legacy = dict(
        vocab_size=50_257, max_seq_len=1_024, d_model=1_024,
        num_layers=12, d_ff=2_048, linear_bias=True, tie_word_embeddings=False,
    )
    config = TransformerConfig(**legacy, num_heads=16, rms_eps=1.0e-6)
    with torch.device("meta"):
        model = CausalTransformerLM(config)
    assert count_parameters(model) == (228_891_648, 228_891_648)
    assert transformer_parameter_count(**legacy) == 228_891_648


def test_exact_number_of_transformer_blocks() -> None:
    model = CausalTransformerLM(tiny_config(num_layers=3))
    assert len(model.blocks) == 3
    assert all(block.__class__.__name__ == "TransformerBlock" for block in model.blocks)


def test_swiglu_structure_and_forward() -> None:
    config = tiny_config(d_model=32, d_ff=96)
    feed_forward = CausalTransformerLM(config).blocks[0].ffn.eval()
    assert feed_forward.gate_proj.weight.shape == (96, 32)
    assert feed_forward.up_proj.weight.shape == (96, 32)
    assert feed_forward.down_proj.weight.shape == (32, 96)
    assert feed_forward.gate_proj.bias is None
    assert feed_forward.up_proj.bias is None
    assert feed_forward.down_proj.bias is None

    inputs = torch.randn(2, 5, 32)
    expected = feed_forward.down_proj(
        F.silu(feed_forward.gate_proj(inputs)) * feed_forward.up_proj(inputs)
    )
    torch.testing.assert_close(feed_forward(inputs), expected)


def test_shifted_loss_and_backward() -> None:
    torch.manual_seed(1)
    model = CausalTransformerLM(tiny_config())
    input_ids = torch.randint(0, model.config.vocab_size, (2, 8))
    output = model(input_ids=input_ids, labels=input_ids)
    expected = F.cross_entropy(
        output.logits[:, :-1].contiguous().float().view(-1, model.config.vocab_size),
        input_ids[:, 1:].contiguous().view(-1),
    )
    torch.testing.assert_close(output.loss, expected)
    output.loss.backward()
    assert model.token_embedding.weight.grad is not None
    assert torch.isfinite(model.token_embedding.weight.grad).all()


def test_causal_prefix_invariance() -> None:
    torch.manual_seed(2)
    model = CausalTransformerLM(tiny_config()).eval()
    first = torch.tensor([[1, 2, 3, 4, 5, 6]])
    second = torch.tensor([[1, 2, 3, 4, 20, 21]])
    with torch.no_grad():
        first_logits = model(first).logits[:, :4]
        second_logits = model(second).logits[:, :4]
    torch.testing.assert_close(first_logits, second_logits, rtol=0.0, atol=1.0e-6)


def test_state_dict_round_trip_preserves_tying_mode_and_logits() -> None:
    for tie_word_embeddings in (False, True):
        torch.manual_seed(3)
        config = tiny_config(
            tie_word_embeddings=tie_word_embeddings, rope_base=20_000.0, rms_eps=2.0e-5
        )
        model = CausalTransformerLM(config).eval()
        input_ids = torch.randint(0, config.vocab_size, (1, 7))
        with torch.no_grad():
            reference = model(input_ids).logits

        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored_config = TransformerConfig.from_dict(config.to_dict())
        assert restored_config.rope_base == 20_000.0
        assert restored_config.rms_eps == 2.0e-5
        restored = CausalTransformerLM(restored_config).eval()
        restored.load_state_dict(torch.load(buffer, weights_only=True), strict=True)
        assert (
            restored.lm_head.weight is restored.token_embedding.weight
        ) is tie_word_embeddings
        with torch.no_grad():
            actual = restored(input_ids).logits
        torch.testing.assert_close(actual, reference)


def test_explicit_tied_head_parameter_formula() -> None:
    config = tiny_config(tie_word_embeddings=True)
    model = CausalTransformerLM(config)
    analytic = transformer_parameter_count(
        vocab_size=config.vocab_size,
        max_seq_len=config.max_seq_len,
        d_model=config.d_model,
        num_layers=config.num_layers,
        d_ff=config.d_ff,
        tie_word_embeddings=True,
    )
    assert count_parameters(model)[0] == analytic
    assert model.lm_head.weight is model.token_embedding.weight


def test_legacy_bias_checkpoint_loads_strictly_and_preserves_logits() -> None:
    config = tiny_config(linear_bias=True)
    model = CausalTransformerLM(config).eval()
    metadata = config.to_dict()
    del metadata["linear_bias"]
    restored_config = TransformerConfig.from_dict(metadata)
    assert restored_config.linear_bias is True
    restored = CausalTransformerLM(restored_config).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    tokens = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        torch.testing.assert_close(model(tokens).logits, restored(tokens).logits,
                                   rtol=0, atol=0)


def test_model_uses_rmsnorm_at_both_branches_and_final_output() -> None:
    config = tiny_config(rms_eps=2.0e-5)
    model = CausalTransformerLM(config)
    norms = [module for module in model.modules() if isinstance(module, RMSNorm)]
    assert len(norms) == 2 * config.num_layers + 1
    assert not any(isinstance(module, torch.nn.LayerNorm) for module in model.modules())
    assert isinstance(model.final_norm, RMSNorm)
    for block in model.blocks:
        assert isinstance(block.attention_norm, RMSNorm)
        assert isinstance(block.ffn_norm, RMSNorm)
    for norm in norms:
        assert norm.eps == config.rms_eps
        assert set(norm.state_dict()) == {"weight"}
        torch.testing.assert_close(norm.weight, torch.ones_like(norm.weight), rtol=0, atol=0)


def test_rmsnorm_preserves_common_mode_and_matches_reference_gradients() -> None:
    torch.manual_seed(7)
    norm = RMSNorm(8)
    with torch.no_grad():
        # Nonuniform scales verify that the learned weight participates.
        norm.weight.copy_(torch.linspace(0.5, 1.5, 8))
    inputs = (torch.randn(2, 5, 8) + 2.0).requires_grad_()
    actual = norm(inputs)
    expected = inputs / torch.sqrt(inputs.square().mean(-1, keepdim=True) + norm.eps)
    expected = expected * norm.weight
    torch.testing.assert_close(actual, expected, rtol=1.0e-6, atol=1.0e-6)
    upstream = torch.randn_like(actual)
    actual_grads = torch.autograd.grad((actual * upstream).sum(), (inputs, norm.weight))
    expected_grads = torch.autograd.grad((expected * upstream).sum(), (inputs, norm.weight))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1.0e-5, atol=1.0e-6)
    # A constant nonzero token must not collapse to zero as it would under LN.
    constant = torch.full((1, 1, 8), 3.0)
    torch.testing.assert_close(norm(constant), norm.weight[None, None, :], rtol=1.0e-6, atol=1.0e-6)


def test_rmsnorm_low_precision_uses_fp32_mean_square_per_token() -> None:
    norm = RMSNorm(4)
    for dtype in (torch.bfloat16, torch.float16):
        # Squaring these values in FP16 would overflow.
        inputs = torch.tensor([[[1000, -2000, 3000, 4000], [1, 2, 3, 4]]], dtype=dtype)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = norm(inputs)
        reference = inputs.double() / torch.sqrt(inputs.double().square().mean(-1, keepdim=True) + norm.eps)
        assert actual.dtype == dtype
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.double(), reference, rtol=2 * torch.finfo(dtype).eps, atol=1.0e-6)
        changed = inputs.clone()
        changed[:, 1] = 0
        torch.testing.assert_close(norm(changed)[:, 0], actual[:, 0], rtol=0, atol=0)


def complex_rope_reference(x: torch.Tensor, base: float) -> torch.Tensor:
    """Independent complex-number form of adjacent-pair rotary encoding."""
    pairs = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    frequencies = torch.tensor(
        [base ** (-2 * index / x.shape[-1]) for index in range(x.shape[-1] // 2)],
        device=x.device,
        dtype=torch.float32,
    )
    angles = torch.arange(x.shape[-2], device=x.device, dtype=torch.float32)[:, None] * frequencies
    rotations = torch.polar(torch.ones_like(angles), angles)
    return torch.view_as_real(pairs * rotations).flatten(-2).to(x.dtype)


def test_rope_matches_complex_rotation_with_low_precision_inputs() -> None:
    torch.manual_seed(4)
    attention = CausalSelfAttention(tiny_config())
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        # Positions beyond 256/2048 expose BF16/FP16 position rounding.
        q = torch.randn(1, 4, 2051, 8).to(dtype)
        k = torch.randn_like(q)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual_q, actual_k = attention._apply_rope(q, k)
        for original, actual in ((q, actual_q), (k, actual_k)):
            expected = complex_rope_reference(original, attention.rope_base)
            assert actual.dtype == dtype
            # Complex multiplication can round differently before the final
            # BF16/FP16 cast; allow one relative unit of the output precision.
            torch.testing.assert_close(
                actual.float(), expected.float(), rtol=torch.finfo(dtype).eps, atol=1.0e-6
            )
            torch.testing.assert_close(actual[:, :, 0], original[:, :, 0], rtol=0, atol=0)


def test_rope_attention_output_and_gradients_match_reference() -> None:
    torch.manual_seed(5)
    config = tiny_config()
    attention = CausalSelfAttention(config).eval()
    inputs = torch.randn(2, 7, config.d_model, requires_grad=True)
    q, k, v = attention.qkv_proj(inputs).chunk(3, dim=-1)
    q, k, v = (
        value.reshape(2, 7, config.num_heads, -1).transpose(1, 2)
        for value in (q, k, v)
    )
    q = complex_rope_reference(q, config.rope_base)
    k = complex_rope_reference(k, config.rope_base)
    scores = q @ k.transpose(-2, -1) / (attention.head_dim ** 0.5)
    causal_mask = torch.ones(7, 7, dtype=torch.bool).tril()
    scores = scores.masked_fill(~causal_mask, float("-inf"))
    expected = torch.softmax(scores, dim=-1) @ v
    expected = attention.out_proj(expected.transpose(1, 2).reshape(2, 7, config.d_model))
    actual = attention(inputs)
    torch.testing.assert_close(actual, expected, rtol=1.0e-5, atol=1.0e-6)
    # Also exercise the causal fallback when SDPA is unavailable.
    with patch.object(F, "scaled_dot_product_attention", create=True):
        del F.scaled_dot_product_attention
        torch.testing.assert_close(attention(inputs), expected, rtol=1.0e-5, atol=1.0e-6)
    upstream = torch.randn_like(actual)
    variables = (inputs, *attention.parameters())
    actual_gradients = torch.autograd.grad((actual * upstream).sum(), variables)
    expected_gradients = torch.autograd.grad((expected * upstream).sum(), variables)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1.0e-5, atol=2.0e-6)


def test_rope_attention_scores_depend_on_relative_position() -> None:
    torch.manual_seed(6)
    attention = CausalSelfAttention(tiny_config())
    q = torch.randn(1, 4, 1, 8).expand(-1, -1, 7, -1)
    k = torch.randn(1, 4, 1, 8).expand_as(q)
    rotated_q, rotated_k = attention._apply_rope(q, k)
    scores = rotated_q @ rotated_k.transpose(-2, -1)
    torch.testing.assert_close(scores[..., :-1, :-1], scores[..., 1:, 1:], rtol=1.0e-5, atol=2.0e-6)
    assert not torch.allclose(scores[..., 0, 0], scores[..., 0, 1])


def test_no_learned_positions_or_sequence_dependent_parameters() -> None:
    short = CausalTransformerLM(tiny_config(max_seq_len=16))
    long = CausalTransformerLM(tiny_config(max_seq_len=32))
    assert not hasattr(short, "position_embedding")
    assert not any("position_embedding" in key or "rope_inv_freq" in key for key in short.state_dict())
    assert count_parameters(short) == count_parameters(long)
    assert transformer_parameter_count(max_seq_len=16) == transformer_parameter_count(max_seq_len=32)
    # The configured context limit still applies to model calls and inference.
    try:
        short(torch.zeros(1, 17, dtype=torch.long))
    except ValueError as exc:
        assert "exceeds max_seq_len" in str(exc)
    else:
        raise AssertionError("Expected the configured context limit to be enforced.")


def test_rope_rejects_odd_head_dimensions_and_invalid_bases() -> None:
    invalid = [({"d_model": 28, "num_heads": 4}, "even head_dim")]
    invalid += [({"rope_base": base}, "rope_base") for base in (0, -1, float("inf"), float("nan"))]
    for overrides, message in invalid:
        try:
            tiny_config(**overrides)
        except ValueError as exc:
            assert message in str(exc)
        else:
            raise AssertionError(f"Invalid RoPE settings accepted: {overrides}")
