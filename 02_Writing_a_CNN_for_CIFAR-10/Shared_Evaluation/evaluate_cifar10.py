"""Evaluate the submitted checkpoint with the original, frozen inference.py."""
import argparse
import hashlib
import importlib.util
import json
import pickle
from pathlib import Path

import torch


def read_inference(path):
    spec = importlib.util.spec_from_file_location("fixed_inference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(inference_path, checkpoint, test_batch):
    raw = test_batch.read_bytes()
    if hashlib.md5(raw).hexdigest() != "40351d587109b95175f43aff81a1287e":
        raise ValueError("Expected the official CIFAR-10 Python test_batch")
    batch = pickle.loads(raw, encoding="bytes")
    images = torch.from_numpy(batch[b"data"]).reshape(-1, 3, 32, 32)
    labels = torch.tensor(batch[b"labels"])
    api = read_inference(inference_path)
    model = api.load_model(checkpoint)
    interventions = [(0, 0, [1.4, 1.4, 1., 1.]), (38, 1, [0., 0., 2., 2.])]
    matrices = {key: torch.zeros(10, 10, dtype=torch.long) for key in ["intact", 0, 38]}
    changes = {ch: dict(flipped=0, gained=0, lost=0, max_logit_error=0.) for ch, _, _ in interventions}
    ties = 0

    def count_predictions(key, y, pred):
        matrices[key] += torch.bincount(10 * y + pred, minlength=100).reshape(10, 10)

    with torch.inference_mode():
        for i in range(0, len(images), 128):
            x = api.normalize_rgb8(images[i:i + 128])
            y = labels[i:i + 128]
            captured = []
            hook = model.quadrants.register_forward_hook(lambda m, args, output: captured.append(output))
            try:
                logits = model(x)
            finally:
                hook.remove()
            pred = logits.argmax(1)
            ties += int(((logits == logits.amax(1, keepdim=True)).sum(1) > 1).sum())
            count_predictions("intact", y, pred)
            for ch, target, coefficients in interventions:
                # quadrants receives the post-ReLU conv3 activation.
                def ablate(module, args):
                    activations = args[0].clone()
                    activations[:, ch] = 0
                    return (activations,)

                hook = model.quadrants.register_forward_pre_hook(ablate)
                try:
                    edited = model(x)
                finally:
                    hook.remove()
                pred_after = edited.argmax(1)
                count_predictions(ch, y, pred_after)
                delta = changes[ch]
                delta["flipped"] += int((pred_after != pred).sum())
                delta["gained"] += int(((pred_after == y) & (pred != y)).sum())
                delta["lost"] += int(((pred_after != y) & (pred == y)).sum())
                expected = captured[0][:, ch].flatten(1) @ torch.tensor(coefficients)
                error = (logits[:, target] - edited[:, target] - expected).abs().max()
                delta["max_logit_error"] = max(delta["max_logit_error"], float(error))

    intact = matrices["intact"]
    for ch, target, _ in interventions:
        changes[ch]["correct_after"] = int(matrices[ch].diag().sum())
        changes[ch]["target_correct_before"] = int(intact[target, target])
        changes[ch]["target_correct_after"] = int(matrices[ch][target, target])
        changes[ch]["predicted_as_target_before"] = int(intact[:, target].sum())
        changes[ch]["predicted_as_target_after"] = int(matrices[ch][:, target].sum())
    return {
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "inference_sha256": hashlib.sha256(inference_path.read_bytes()).hexdigest(),
        "test_batch_md5": hashlib.md5(raw).hexdigest(),
        "torch_version": str(torch.__version__),
        "samples": len(labels),
        "correct": int(intact.diag().sum()),
        "top1_ties": ties,
        "class_order": api.CLASS_NAMES,
        "confusion_rows_true_columns_predicted": intact.tolist(),
        "ablations": changes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--test-batch", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(evaluate(args.inference, args.checkpoint, args.test_batch), indent=2))
