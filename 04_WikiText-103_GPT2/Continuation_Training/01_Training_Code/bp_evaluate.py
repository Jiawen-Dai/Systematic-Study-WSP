"""Score immutable BP candidates with the WIKILM01 scorer and select by validation PPL."""
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist

from score import evaluate

VALIDATION_SHA256 = "0df34284d53d07797b538755c0124374e94b82ed6a3002a514bbee2f0acb2f4a"
VALIDATION_TOKENS = 251048


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read(path):
    return json.loads(path.read_text())


def _once(record, body, tokens, token_sha, targets, args, device, **identity):
    identity.update(body_sha256=_sha256(body), token_sha256=token_sha)
    if record.exists():
        result = _read(record)
        if (any(result.get(k) != v for k, v in identity.items())
                or result["scored_tokens"] != targets or not math.isfinite(result["ppl"])):
            raise RuntimeError(f"Scoring record disagrees with this evaluation: {record}")
        return result
    if _sha256(tokens) != token_sha:
        raise ValueError(f"Corpus checksum mismatch: {tokens}")
    print(json.dumps(dict(scoring=identity, targets=targets)), flush=True)
    metrics = evaluate(body, args.assets / "frozen", tokens, device=device, batch_size=8)
    if (metrics["scored_tokens"] != targets or metrics["ppl"] is None
            or not math.isfinite(metrics["ppl"])):
        raise RuntimeError(f"Invalid scoring result for {tokens}: {metrics}")
    result = dict(**identity, **metrics)
    record.parent.mkdir(parents=True, exist_ok=True)
    tmp = record.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(record)
    print(json.dumps(result), flush=True)
    return result


def _validate(model, args, output, step, device):
    with TemporaryDirectory(dir=output, prefix=".validation-") as temp:
        candidate = Path(temp) / "body.f32"
        model.save_body(candidate)
        val = _once(output / "validation" / f"step-{step:06d}.json", candidate,
                    Path(args.validation_tokens), VALIDATION_SHA256, VALIDATION_TOKENS - 1,
                    args, device, split="validation", step=step)

        # The saved training checkpoint precedes this callback. After interruption
        # the same step can finish publishing either best file without rescoring.
        checkpoint = output / "best.pt"
        best_body = output / "best.f32"
        if checkpoint.exists():
            best = torch.load(checkpoint, weights_only=True, map_location="cpu")
            if best["validation_sha256"] != VALIDATION_SHA256:
                raise RuntimeError("Saved best belongs to a different validation stream")
            if best["step"] == step:
                if best["body_sha256"] != val["body_sha256"] or best["val_ppl"] != val["ppl"]:
                    raise RuntimeError("Saved best and validation receipt disagree")
                if not best_body.exists() or _sha256(best_body) != val["body_sha256"]:
                    os.replace(candidate, best_body)
                return
            if best["val_ppl"] <= val["ppl"]:
                return
        tmp = Path(temp) / "best.pt"
        torch.save(dict(step=step, body=model.state_dict(), body_sha256=val["body_sha256"],
                        val_ppl=val["ppl"], validation_sha256=VALIDATION_SHA256,
                        validation_targets=VALIDATION_TOKENS - 1,
                        config=_read(output / "config.json")), tmp)
        os.replace(tmp, checkpoint)
        os.replace(candidate, best_body)
        print(json.dumps(dict(best_step=step, best_val_ppl=val["ppl"])), flush=True)


def _epoch(model, args, output, epoch, device):
    # Epoch bodies survive later updates and remain independently scoreable.
    body = output / f"epoch-{epoch:02d}.f32"
    if not body.exists():
        model.save_body(body)
    release = _read(args.assets / "manifest.json")
    _once(output / f"epoch-{epoch:02d}-train.json", body, args.assets / "train/tokens.npy",
          release["sha256"]["train/tokens.npy"], release["splits"]["train"]["tokens"] - 1,
          args, device, split="train", epoch=epoch)


def _test_best(model, args, output, device):
    best = torch.load(output / "best.pt", weights_only=True, map_location="cpu")
    body = output / "best.f32"
    if best["body_sha256"] != _sha256(body) or best["validation_sha256"] != VALIDATION_SHA256:
        raise RuntimeError("Selected best and its exported weights disagree")
    release = _read(args.assets / "manifest.json")
    _once(output / "test-best.json", body, args.assets / "test/tokens.npy",
          release["sha256"]["test/tokens.npy"], release["splits"]["test"]["tokens"] - 1,
          args, device, split="test", selected_step=best["step"], val_ppl=best["val_ppl"])


def _primary(rank, world, fn, *args):
    if world == 1:
        return fn(*args)
    status = [None]
    if rank == 0:
        try:
            fn(*args)
        except Exception as exc:
            status[0] = repr(exc)
            raise
        finally:
            dist.broadcast_object_list(status, src=0)
    else:
        dist.broadcast_object_list(status, src=0)
        if status[0] is not None:
            raise RuntimeError(f"Scoring failed on rank zero: {status[0]}")


def evaluate_validation(model, args, output, step, rank, world, device):
    if args.fineweb is None:
        _primary(rank, world, _validate, model, args, output, step, device)


def evaluate_epoch(model, args, output, epoch, rank, world, device):
    if args.fineweb is None:
        _primary(rank, world, _epoch, model, args, output, epoch, device)


def evaluate_best(model, args, output, rank, world, device):
    if args.fineweb is None:
        _primary(rank, world, _test_best, model, args, output, device)
