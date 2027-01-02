"""Offline tokenizer/data integration tests; no downloads or GPU allocation."""

from __future__ import annotations

import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

import data
import inference
import tokenization as tok
import train
from transformer import CausalTransformerLM, TransformerConfig


class FakeTokenizer:
    def __init__(self, name="llama"):
        self.spec = tok.tokenizer_spec(name)
        self.is_fast = True
        self.eos_token_id = self.spec.eos_token_id
        self.bos_token_id = self.spec.bos_token_id
        self.pad_token_id = self.spec.eos_token_id
        self.eos_token = "<eos>"
        self.backend = {"model": {"vocab": {"a": 0}}, "padding": None, "truncation": None}
        self.backend_tokenizer = types.SimpleNamespace(to_str=lambda: json.dumps(self.backend))
        self.encode_calls = []

    def __len__(self):
        return self.spec.vocab_size

    def get_vocab(self):
        return {"a": 0, "last": self.spec.vocab_size - 1}

    def encode(self, text, *, add_special_tokens):
        self.encode_calls.append((text, add_special_tokens))
        base = 100_000 if self.spec == tok.LLAMA else 10
        if text == "b":
            base += 3
        return [base, base + 1, base + 2]

    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "tokenizer.json").write_text(json.dumps(self.backend))


class TokenizationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="transformer-tokenizer-test-")
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def write_dataset(self, name="llama", **overrides):
        spec = tok.tokenizer_spec(name)
        dtype = "uint32" if spec == tok.LLAMA else "uint16"
        ids = [100_000, 100_001, 100_002, spec.eos_token_id] if name == "llama" else [1, 2, 3, spec.eos_token_id]
        for split in ("train", "val"):
            np.asarray(ids, dtype=dtype).tofile(self.root / f"{split}_00000.bin")
        meta = {
            "tokenizer_name": spec.name, "vocab_size": spec.vocab_size,
            "eos_token_id": spec.eos_token_id, "pad_token_id": spec.eos_token_id,
            "dtype": dtype, "train_tokens": 4, "val_tokens": 4,
            "train_shards": ["train_00000.bin"], "val_shards": ["val_00000.bin"],
        }
        meta.update(overrides)
        (self.root / "meta.json").write_text(json.dumps(meta))
        return meta

    def test_all_cli_defaults_are_llama(self):
        self.assertEqual(train.build_parser().parse_args(["--data-root", "data", "--run-dir", "run"]).tokenizer, "llama")
        self.assertEqual(inference.build_parser().parse_args(["--checkpoint", "x", "--prompt", "a"]).tokenizer, "llama")
        self.assertEqual(data._build_parser().parse_args(["prepare", "--output-dir", "data"]).tokenizer, "llama")
        self.assertEqual(data._build_parser().parse_args(["inspect", "--data-root", "data"]).tokenizer, "llama")
        self.assertEqual(TransformerConfig().vocab_size, tok.LLAMA_VOCAB_SIZE)

    def test_explicit_gpt2_cli_is_supported(self):
        args = train.build_parser().parse_args(["--data-root", "data", "--run-dir", "run", "--tokenizer", "gpt2"])
        config = train.resolved_model_config(args, tok.GPT2_VOCAB_SIZE)
        self.assertEqual(args.tokenizer, "gpt2")
        self.assertEqual(config.vocab_size, 50_257)
        self.assertEqual((config.d_model, config.max_seq_len, config.d_ff), (512, 2048, 1408))

    def test_tokenizer_aliases(self):
        for name in ("llama", tok.LLAMA_TOKENIZER, "meta-llama/Meta-Llama-3.1-8B"):
            self.assertEqual(tok.tokenizer_spec(name), tok.LLAMA)
        with self.assertRaises(ValueError):
            tok.tokenizer_spec("unknown")

    def test_llama_metadata_load_does_not_need_tokenizer_libraries(self):
        self.write_dataset(tokenizer_fingerprint="example-fingerprint")
        with patch.dict("sys.modules", {"transformers": None, "datasets": None}):
            info = data.load_data_info(self.root, tokenizer="llama")
        self.assertEqual(info.vocab_size, 128_256)
        self.assertEqual(info.tokenizer_config()["fingerprint"], "example-fingerprint")

    def test_old_gpt2_metadata_remains_compatible(self):
        self.write_dataset("gpt2")
        info = data.load_data_info(self.root, tokenizer="gpt2")
        self.assertEqual(info.tokenizer_config(), {
            "name": "gpt2", "revision": None, "vocab_size": 50_257,
            "eos_token_id": 50_256, "pad_token_id": 50_256,
        })

    def test_legacy_metadata_auto_detection(self):
        meta = self.write_dataset("gpt2")
        del meta["tokenizer_name"]
        (self.root / "meta.json").write_text(json.dumps(meta))
        self.assertEqual(data.load_data_info(self.root).tokenizer_name, "gpt2")

    def test_wrong_tokenizer_selection_rejected(self):
        self.write_dataset("gpt2")
        with self.assertRaisesRegex(ValueError, "Dataset uses"):
            data.load_data_info(self.root, tokenizer="llama")

    def test_llama_uint16_rejected(self):
        self.write_dataset(dtype="uint16")
        with self.assertRaisesRegex(ValueError, "uint32"):
            data.load_data_info(self.root)

    def test_wrong_vocab_rejected(self):
        self.write_dataset(vocab_size=50_257)
        with self.assertRaisesRegex(ValueError, "vocabulary must contain"):
            data.load_data_info(self.root)

    def test_wrong_eos_rejected(self):
        self.write_dataset(eos_token_id=50_256)
        with self.assertRaisesRegex(ValueError, "requires EOS"):
            data.load_data_info(self.root)

    def test_uint32_ids_survive_loading_and_training_forward(self):
        self.write_dataset()
        loader, val_loader, info = data.build_dataloaders(
            str(self.root), sequence_length=4, batch_size=1, eval_batch_size=1,
            num_workers=0, seed=137, train_samples=1, pin_memory=False, tokenizer="llama",
        )
        ids = next(iter(loader))["input_ids"]
        self.assertEqual(ids.tolist(), [[100_000, 100_001, 100_002, 128_001]])
        self.assertEqual(ids.dtype, torch.int64)
        self.assertTrue(torch.equal(ids, next(iter(val_loader))["input_ids"]))
        model = CausalTransformerLM(TransformerConfig(
            vocab_size=info.vocab_size, max_seq_len=4, d_model=8,
            num_layers=1, num_heads=2, d_ff=16,
        ))
        output = model(ids, labels=ids)
        self.assertTrue(torch.isfinite(output.loss))
        output.loss.backward()
        self.assertTrue(torch.isfinite(model.token_embedding.weight.grad).all())
        self.assertEqual(tuple(output.logits.shape), (1, 4, 128_256))

    def test_writer_rejects_uint16_for_llama(self):
        with self.assertRaisesRegex(ValueError, "cannot represent"):
            data._TokenShardWriter(self.root, "train", np.dtype("uint16"), 8, tok.LLAMA_VOCAB_SIZE)

    def test_local_path_forces_offline_loading(self):
        fake = FakeTokenizer()
        loader = Mock(return_value=fake)
        module = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=loader))
        with patch.dict("sys.modules", {"transformers": module}):
            self.assertIs(tok.load_tokenizer(path=str(self.root)), fake)
        self.assertEqual(loader.call_args.args, (str(self.root.resolve()),))
        self.assertTrue(loader.call_args.kwargs["local_files_only"])
        self.assertFalse(loader.call_args.kwargs["trust_remote_code"])

    def test_missing_local_path_does_not_fall_back_to_hub(self):
        with self.assertRaises(FileNotFoundError):
            tok.load_tokenizer(path=str(self.root / "missing"))

    def test_base_tokenizer_special_ids_checked(self):
        fake = FakeTokenizer()
        fake.eos_token_id = 128_009
        module = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=Mock(return_value=fake)))
        with patch.dict("sys.modules", {"transformers": module}):
            with self.assertRaisesRegex(ValueError, "requires EOS"):
                tok.load_tokenizer(path=str(self.root))

    def test_fingerprint_ignores_padding_but_detects_mapping_changes(self):
        fake = FakeTokenizer()
        before = tok.tokenizer_fingerprint(fake)
        fake.backend["padding"] = {"length": 128}
        fake.backend["truncation"] = {"max_length": 128}
        self.assertEqual(before, tok.tokenizer_fingerprint(fake))
        fake.backend["model"]["vocab"]["a"] = 1
        self.assertNotEqual(before, tok.tokenizer_fingerprint(fake))

    def test_checkpoint_fingerprint_round_trip(self):
        fake = FakeTokenizer()
        self.write_dataset(tokenizer_fingerprint=tok.tokenizer_fingerprint(fake))
        metadata = data.load_data_info(self.root).tokenizer_config()
        with patch.object(tok, "load_tokenizer", return_value=fake):
            self.assertIs(tok.load_checkpoint_tokenizer(metadata, 128_256), fake)
            metadata["fingerprint"] = "wrong"
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                tok.load_checkpoint_tokenizer(metadata, 128_256)

    def test_checkpoint_tokenizer_mismatch_fails_before_loading(self):
        with patch.object(tok, "load_tokenizer") as loader:
            with self.assertRaisesRegex(ValueError, "Checkpoint uses"):
                tok.load_checkpoint_tokenizer({"name": "gpt2", "vocab_size": 50_257}, 50_257)
            loader.assert_not_called()

    def test_old_gpt2_checkpoint_without_fingerprint(self):
        fake = FakeTokenizer("gpt2")
        self.write_dataset("gpt2")
        metadata = data.load_data_info(self.root).tokenizer_config()
        with patch.object(tok, "load_tokenizer", return_value=fake):
            self.assertIs(tok.load_checkpoint_tokenizer(metadata, 50_257, name="gpt2"), fake)

    def test_prepare_both_tokenizers_eos_packing_and_document_split(self):
        for name in ("llama", "gpt2"):
            with self.subTest(tokenizer=name):
                fake = FakeTokenizer(name)
                dataset_loader = Mock(return_value=[{"text": "a"}, {"text": "b"}])
                module = types.SimpleNamespace(load_dataset=dataset_loader)
                root = self.root / name
                with patch.dict("sys.modules", {"datasets": module}), patch.object(data, "load_tokenizer", return_value=fake):
                    meta = data.prepare_huggingface_dataset(
                        str(root), "parquet", None, "train", "text", 3, 3, 100,
                        137, 0, None, False, tokenizer_name=name,
                        tokenizer_path=str(self.root), local_files_only=True,
                        data_files=["local.parquet"],
                    )
                self.assertEqual((meta["train_tokens"], meta["val_tokens"]), (4, 4))
                self.assertEqual((meta["train_documents"], meta["val_documents"]), (1, 1))
                self.assertEqual(meta["dtype"], "uint32" if name == "llama" else "uint16")
                base = 100_000 if name == "llama" else 10
                self.assertEqual(np.fromfile(root / meta["val_shards"][0], dtype=meta["dtype"]).tolist(), [base, base + 1, base + 2, fake.eos_token_id])
                self.assertEqual(np.fromfile(root / meta["train_shards"][0], dtype=meta["dtype"]).tolist(), [base + 3, base + 4, base + 5, fake.eos_token_id])
                self.assertEqual(fake.encode_calls, [("a", False), ("b", False)])
                self.assertTrue((root / "tokenizer" / "tokenizer.json").is_file())
                self.assertEqual(data.load_data_info(root, tokenizer=name).tokenizer_fingerprint, tok.tokenizer_fingerprint(fake))
                self.assertEqual(dataset_loader.call_args.kwargs["data_files"], ["local.parquet"])


if __name__ == "__main__":
    unittest.main()
