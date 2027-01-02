#!/usr/bin/env python3
"""Check the active training environment without installing packages or training."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import os
from pathlib import Path
import re
import socket
import sys


PROJECT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Additional train.py arguments select the settings to check.",
        allow_abbrev=False,
    )
    parser.add_argument("--require-gpus", type=int, default=0,
                        help="Require and exercise this many local GPUs; 0 skips GPU checks.")
    parser.add_argument("--check-data", action="store_true",
                        help="Validate the selected packed-shard directory.")
    checks, training_args = parser.parse_known_args()
    if checks.require_gpus < 0:
        parser.error("--require-gpus must be non-negative.")

    print(f"Host: {socket.gethostname()}", flush=True)
    print(f"Python: {sys.executable} ({sys.version.split()[0]})", flush=True)
    print(f"Conda: {os.environ.get('CONDA_PREFIX', '(not activated)')}", flush=True)
    failed = False

    def report(name, action, *, required=True):
        nonlocal failed
        try:
            detail = action()
            print(f"[OK] {name}: {detail}", flush=True)
        except Exception as exc:
            failed |= required
            level = "FAIL" if required else "OPTIONAL"
            print(f"[{level}] {name}: {type(exc).__name__}: {exc}", flush=True)

    # Only torch and numpy are imported by packed-shard training. The remaining
    # requirements support preparation/inference/tests and do not block training.
    purposes = {
        "torch": "training",
        "numpy": "training",
        "transformers": "tokenization/inference",
        "datasets": "data preparation",
        "pytest": "tests",
    }
    for line in (PROJECT / "requirements.txt").read_text().splitlines():
        requirement = line.strip()
        if not requirement or requirement.startswith("#"):
            continue
        package, minimum = requirement.split(">=", 1)

        def check_package(package=package, minimum=minimum):
            version = importlib.metadata.version(package)
            # requirements.txt currently uses numeric major.minor lower bounds.
            release = re.match(r"^\d+(?:\.\d+)*", version)
            wanted = tuple(int(part) for part in minimum.split("."))
            actual = tuple(int(part) for part in release.group().split("."))
            actual = (actual + (0,) * len(wanted))[:len(wanted)]
            if actual < wanted:
                raise RuntimeError(f"{version} installed; need {package}>={minimum}")
            importlib.import_module(package)
            return f"{version} ({purposes[package]})"

        report(requirement, check_package, required=package in {"torch", "numpy"})

    if failed:
        print("Required packages failed. Fix them in the Python environment above.", flush=True)
        return 1

    sys.path.insert(0, str(PROJECT))
    try:
        import numpy as np
        import torch
        from data import SequentialBlockDataset, load_data_info
        from train import build_parser, resolved_model_config, validate_args
        from utils import amp_dtype_from_name, validate_amp

        args = build_parser().parse_args(["--run-dir", "__environment_check__", *training_args])
        validate_args(args)
        # Validate architecture without allocating the full model.
        resolved_model_config(args, 128256 if args.tokenizer == "llama" else 50257)
        print("[OK] Project training imports and configuration", flush=True)
    except Exception as exc:
        print(f"[FAIL] Project imports/configuration: {type(exc).__name__}: {exc}", flush=True)
        return 1

    def numpy_bridge():
        values = np.array([1.0, 2.0], dtype=np.float32)
        result = torch.from_numpy(values).numpy()
        assert np.array_equal(values, result)
        return "NumPy -> PyTorch -> NumPy"

    report("NumPy/PyTorch compatibility", numpy_bridge)
    print(f"PyTorch CUDA build: {torch.version.cuda}", flush=True)

    if args.compile:
        def compile_imports():
            if not hasattr(torch, "compile"):
                raise RuntimeError("torch.compile is unavailable.")
            importlib.import_module("torch._inductor")
            # Import the CUDA compilation dependency even on a login node.
            if torch.version.cuda is not None:
                triton = importlib.import_module("triton")
                return f"Inductor and Triton {triton.__version__} importable; compilation not executed"
            return "Inductor importable; compilation not executed"
        report("Compile dependencies", compile_imports)

    if checks.check_data:
        def check_data():
            info = load_data_info(args.data_root, tokenizer=args.tokenizer)
            for split, shards in (("train", info.train_shards), ("val", info.val_shards)):
                dataset = SequentialBlockDataset(
                    shards, args.sequence_length, info.dtype, max_samples=1
                )
                ids = dataset[0]["input_ids"]
                if int(ids.min()) < 0 or int(ids.max()) >= info.vocab_size:
                    raise ValueError(f"{split} sample has token IDs outside the vocabulary.")
            return (f"{info.data_root}; {len(info.train_shards)} train / "
                    f"{len(info.val_shards)} val shards; first complete blocks readable")
        report("Prepared data", check_data)

    if checks.require_gpus:
        def check_gpus():
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable; run this check inside a GPU allocation.")
            count = torch.cuda.device_count()
            if count < checks.require_gpus:
                raise RuntimeError(f"Expected {checks.require_gpus} visible GPUs, found {count}.")
            if not torch.distributed.is_nccl_available():
                raise RuntimeError("This PyTorch build has no NCCL backend.")
            for index in range(checks.require_gpus):
                device = torch.device("cuda", index)
                with torch.cuda.device(device):
                    validate_amp(device, args.amp, args.amp_dtype)
                    dtype = amp_dtype_from_name(args.amp_dtype) if args.amp else torch.float32
                    q = torch.randn(1, 2, 8, 64, device=device, dtype=dtype, requires_grad=True)
                    output = torch.nn.functional.scaled_dot_product_attention(
                        q, q, q, is_causal=True
                    )
                    output.float().square().mean().backward()
                    if not torch.isfinite(output).all() or not torch.isfinite(q.grad).all():
                        raise RuntimeError(f"GPU {index}: non-finite SDPA output/gradient.")
                    torch.cuda.synchronize(device)
                    print(f"[OK] GPU {index}: {torch.cuda.get_device_name(index)}, "
                          f"{dtype}, causal SDPA forward/backward", flush=True)
            return f"{checks.require_gpus} GPUs passed; NCCL available (collectives not tested)"
        report("GPU runtime", check_gpus)
    else:
        print("[SKIP] GPU runtime; use --require-gpus 4 inside an allocation.", flush=True)

    print("Environment check " + ("FAILED." if failed else "PASSED for the selected checks."),
          flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
