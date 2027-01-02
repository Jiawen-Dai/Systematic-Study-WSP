"""Run in the original ViT BP project with the original PyTorch environment.

Print one JSON object containing clean train CE for epochs 0--200 after
checking the archived epoch history and both saved model states.
"""

import contextlib
import hashlib
import json
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import torch

_BASE = (Path(__file__).resolve().parent / '../Original_Training').resolve()
sys.path.insert(0, str(_BASE))
import train_cifar10_vit as trainer


def main():
    run = _BASE / Path("runs/bp-50k-eval10k-cropflip-seed3407")
    config = json.loads((run / "config.json").read_text())
    result = json.loads((run / "results.json").read_text())
    logged = [json.loads(line) for line in (run / "epochs.jsonl").read_text().splitlines()]
    device = torch.device("cuda:0")
    if str(torch.__version__) != config["torch_version"] or not config["crop_flip"]:
        raise ValueError("Expected the original PyTorch environment and crop-flip run")
    if torch.cuda.get_device_name(device) != config["hardware"]:
        raise ValueError("GPU model differs from the archived training environment")
    args = Namespace(**{k: config[k] for k in (
        "seed", "epochs", "batch_size", "lr", "weight_decay", "crop_flip", "device")})
    args.data = (run / config["data"]).resolve()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    api = trainer.read_network(trainer.RELEASE / "vit_weights/inference.py")
    train_set = tuple(torch.from_numpy(a).to(device) for a in trainer.official_train(args.data))
    torch.manual_seed(args.seed)
    initial = trainer.make_model(api)
    wire = b"".join(v.numpy().astype("<f4", copy=False).tobytes() for v in initial.state_dict().values())
    if hashlib.sha256(wire).hexdigest() != config["initial_state_sha256"]:
        raise ValueError("Initialization differs from archive")
    original_measure = trainer.measure
    def train_score(model):
        return original_measure(model, train_set, api.normalize_rgb8, args.batch_size)

    curve = [dict(epoch=0, **train_score(initial.to(device)))]
    del initial

    def measure_with_train(model, split, normalize, batch_size):
        measured = original_measure(model, split, normalize, batch_size)
        epoch = len(curve)
        if measured["samples"] == config["validation_samples"] and epoch <= args.epochs:
            previous = logged[epoch - 1]
            if previous["epoch"] != epoch or measured != previous["validation"]:
                raise ValueError(f"Original validation metrics did not reproduce at epoch {epoch}: "
                                 f"{previous['validation']} vs {measured}")
            curve.append(dict(epoch=epoch, **train_score(model)))
            if epoch <= 3 or epoch % 20 == 0:
                print(f"Verified epoch {epoch}: train CE {curve[-1]['mean_cross_entropy']:.8f}",
                      file=sys.stderr, flush=True)
        return measured

    trainer.measure = measure_with_train
    with tempfile.TemporaryDirectory(prefix="vit-ce-replay-") as tmp:
        args.output = Path(tmp) / "run"
        with (Path(tmp) / "log.txt").open("w") as log, contextlib.redirect_stdout(log):
            trainer.train(args)
        history = [json.loads(line) for line in (args.output / "epochs.jsonl").read_text().splitlines()]
        if history != logged or len(curve) != args.epochs + 1:
            raise ValueError("Replay and archived training histories differ")
        for filename in (config["best_checkpoint"], config["final_checkpoint"]):
            a = torch.load(run / filename, map_location="cpu", weights_only=True)
            b = torch.load(args.output / filename, map_location="cpu", weights_only=True)
            if a.keys() != b.keys() or not all(torch.equal(a[k], b[k]) for k in a):
                raise ValueError(f"Checkpoint tensors differ for {filename}")
    selected = result["selected_epoch"]
    if any(curve[selected][k] != v for k, v in result["train"].items()):
        raise ValueError("Selected model clean train metrics differ")
    print(json.dumps({
        "source_run": str(run.resolve()), "augmentation": config["augmentation"],
        "seed": args.seed, "initial_state_sha256": config["initial_state_sha256"],
        "inference_sha256": config["inference_sha256"],
        "best_checkpoint_sha256": result["checkpoint_sha256"],
        "final_checkpoint_sha256": result["final"]["checkpoint_sha256"],
        "verification": "Exact match to original per-epoch history, best and final checkpoint tensors.",
        "metric": "Hard-label cross-entropy in nats, evaluated on all 50000 unaugmented training images at each epoch end.",
        "selected_epoch": selected, "best_test_top1": result["validation"]["top1"], "epochs": curve,
    }, indent=2))


if __name__ == "__main__":
    main()
