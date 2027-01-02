"""Portable regression snapshot of AttractorV1/V2 training defaults."""

from __future__ import annotations

import os
from pathlib import Path
import unittest

from tokenization import LLAMA_VOCAB_SIZE
from train import (
    _resume_setting_differences,
    _validate_resume_config,
    build_parser,
    resolve_batch_size,
    resolved_model_config,
    validate_args,
)
from transformer import TransformerConfig


class DefaultAlignmentTests(unittest.TestCase):
    def args(self, *overrides):
        return build_parser().parse_args(["--run-dir", "unused-test-run", *overrides])

    def test_shared_training_defaults(self):
        expected = {
            "data_root": os.environ.get("WSP_FINEWEB_DATA", str(Path(__file__).resolve().parents[5] / "external_data/fineweb_edu_llama31")),
            "tokenizer": "llama",
            "sequence_length": 2048,
            "batch_size": None,
            "global_batch_size": None,
            "eval_batch_size": 4,
            "num_workers": 4,
            "train_samples": 2_000_000_000,
            "max_eval_samples": 256,
            "max_tokens": 10_000_000_000,
            "warmup_tokens": 100_000_000,
            "learning_rate": 3e-4,
            "min_learning_rate": 3e-5,
            "weight_decay": 0.005,
            "beta1": 0.9,
            "beta2": 0.95,
            "grad_accum_steps": 4,
            "clip_grad_norm": 1.0,
            "rms_eps": 1.0e-6,
            "fused_adamw": False,
            "seed": 137,
            "deterministic": False,
            "device": "auto",
            "amp": True,
            "amp_dtype": "bf16",
            "allow_tf32": True,
            "compile": True,
            "compile_mode": "default",
            "ddp_timeout_minutes": 30,
            "log_every_steps": 20,
            "eval_every_tokens": 500_000_000,
            "save_every_tokens": 1_000_000_000,
        }
        args = self.args()
        validate_args(args)
        for key, value in expected.items():
            with self.subTest(setting=key):
                self.assertEqual(getattr(args, key), value)

    def test_direct_model_and_cli_configuration_match(self):
        config = resolved_model_config(self.args(), LLAMA_VOCAB_SIZE)
        self.assertEqual(config.to_dict(), TransformerConfig().to_dict())
        self.assertEqual((config.d_model, config.num_layers, config.num_heads), (512, 12, 8))
        self.assertEqual(config.d_ff, 1408)
        self.assertFalse(config.linear_bias)
        self.assertTrue(config.tie_word_embeddings)
        self.assertEqual(config.rms_eps, 1.0e-6)
        self.assertEqual(config.rope_base, 10_000.0)
        self.assertEqual((config.embedding_dropout, config.attention_dropout, config.residual_dropout), (0.0, 0.0, 0.0))

    def test_default_microbatch_and_global_batch(self):
        for world in (1, 2, 4, 8, 16):
            with self.subTest(world_size=world):
                args = self.args()
                resolve_batch_size(args, world)
                self.assertEqual(args.batch_size, 8)
                self.assertEqual(args.global_batch_size, 32 * world)

    def test_global_240_infers_batch(self):
        for world in (1, 2, 3, 4, 6):
            with self.subTest(world_size=world):
                args = self.args("--global-batch-size", "240")
                resolve_batch_size(args, world)
                self.assertEqual(args.batch_size, 240 // (world * 4))
                self.assertEqual(args.global_batch_size, 240)

    def test_global_240_on_eight_gpus_with_explicit_accumulation(self):
        args = self.args("--global-batch-size", "240", "--grad-accum-steps", "1")
        resolve_batch_size(args, 8)
        self.assertEqual(args.batch_size, 30)
        self.assertEqual(args.global_batch_size, 240)

    def test_legacy_explicit_batch_is_preserved(self):
        args = self.args("--batch-size", "40", "--grad-accum-steps", "3")
        resolve_batch_size(args, 2)
        self.assertEqual(args.batch_size, 40)
        self.assertEqual(args.global_batch_size, 240)

    def test_consistent_explicit_global_and_microbatch(self):
        args = self.args("--global-batch-size", "240", "--batch-size", "40", "--grad-accum-steps", "3")
        resolve_batch_size(args, 2)
        self.assertEqual(args.global_batch_size, 240)

    def test_inconsistent_explicit_batch_is_rejected(self):
        args = self.args("--global-batch-size", "240", "--batch-size", "8")
        with self.assertRaisesRegex(ValueError, "Explicit batch settings"):
            resolve_batch_size(args, 8)

    def test_nondivisible_global_batch_is_rejected(self):
        args = self.args("--global-batch-size", "240")
        with self.assertRaisesRegex(ValueError, "must be divisible"):
            resolve_batch_size(args, 16)

    def test_nonpositive_batch_flags_are_rejected(self):
        for flag in ("--batch-size", "--global-batch-size"):
            for value in ("0", "-1"):
                with self.subTest(flag=flag, value=value):
                    with self.assertRaisesRegex(ValueError, "must be positive"):
                        validate_args(self.args(flag, value))

    def test_explicit_wide_gpt2_configuration_remains_available(self):
        args = self.args(
            "--tokenizer", "gpt2", "--sequence-length", "1024",
            "--d-model", "1024", "--num-heads", "16", "--d-ff", "2048",
            "--tie-word-embeddings", "false", "--layer-norm-eps", "1e-5",
            "--batch-size", "40", "--grad-accum-steps", "3",
            "--max-tokens", "25000000000", "--warmup-tokens", "250000000",
            "--max-eval-samples", "0", "--compile", "false",
        )
        validate_args(args)
        resolve_batch_size(args, 2)
        self.assertEqual(args.global_batch_size, 240)
        self.assertEqual(args.sequence_length, 1024)
        self.assertEqual(args.max_eval_samples, 0)
        self.assertFalse(args.compile)
        config = resolved_model_config(args, 50_257)
        self.assertEqual((config.d_model, config.num_heads, config.d_ff), (1024, 16, 2048))
        self.assertFalse(config.tie_word_embeddings)
        self.assertEqual(config.rms_eps, 1.0e-5)
        saved_args = vars(args).copy()
        del saved_args["global_batch_size"]
        self.assertEqual(_resume_setting_differences({"args": saved_args}, args), {})

    def test_warmup_is_fixed_like_reference(self):
        self.assertEqual(self.args("--max-tokens", "10000000000").warmup_tokens, 100_000_000)

    def test_rope_base_cli_validation_and_serialization(self):
        args = self.args("--rope-base", "20000")
        validate_args(args)
        config = resolved_model_config(args, LLAMA_VOCAB_SIZE)
        self.assertEqual(config.to_dict()["rope_base"], 20_000.0)
        for value in ("0", "-1", "inf", "nan"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "rope-base"):
                    validate_args(self.args("--rope-base", value))

    def test_resume_requires_same_rope_configuration(self):
        config = TransformerConfig()
        checkpoint = {"model_type": "transformer", "model_config": config.to_dict()}
        _validate_resume_config(checkpoint, config)
        checkpoint["model_config"]["rope_base"] = 20_000.0
        with self.assertRaisesRegex(ValueError, "rope_base"):
            _validate_resume_config(checkpoint, config)
        # Absolute-position checkpoints from the previous architecture had no RoPE field.
        del checkpoint["model_config"]["rope_base"]
        with self.assertRaisesRegex(ValueError, "rope_base"):
            _validate_resume_config(checkpoint, config)

    def test_legacy_linear_bias_resume_requires_explicit_opt_in(self):
        config = resolved_model_config(self.args("--linear-bias", "true"), LLAMA_VOCAB_SIZE)
        saved = config.to_dict()
        del saved["linear_bias"]
        checkpoint = {"model_type": "transformer", "model_config": saved}
        self.assertTrue(TransformerConfig.from_dict(saved).linear_bias)
        _validate_resume_config(checkpoint, config)
        with self.assertRaisesRegex(ValueError, "linear_bias"):
            _validate_resume_config(checkpoint, TransformerConfig())

    def test_rms_epsilon_cli_alias_and_validation(self):
        for flag in ("--rms-eps", "--layer-norm-eps"):
            args = self.args(flag, "2e-5")
            validate_args(args)
            config = resolved_model_config(args, LLAMA_VOCAB_SIZE)
            self.assertEqual(config.to_dict()["rms_eps"], 2.0e-5)
            self.assertNotIn("layer_norm_eps", config.to_dict())
        for value in ("0", "-1", "inf", "nan"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "rms-eps"):
                    validate_args(self.args("--rms-eps", value))
                with self.assertRaisesRegex(ValueError, "rms_eps"):
                    TransformerConfig(rms_eps=float(value))

    def test_resume_and_inference_reject_layernorm_configuration(self):
        config = TransformerConfig()
        saved = config.to_dict()
        saved["layer_norm_eps"] = saved.pop("rms_eps")
        with self.assertRaisesRegex(ValueError, "architecture"):
            _validate_resume_config({"model_type": "transformer", "model_config": saved}, config)
        with self.assertRaisesRegex(ValueError, "LayerNorm checkpoints are incompatible"):
            TransformerConfig.from_dict(saved)


if __name__ == "__main__":
    unittest.main()
