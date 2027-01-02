"""Reconstruct the two row permutations from the saved key and check the official test batch.

The published mapping is the default. An optional fresh draw is isolated from the
archive. Use its Permuted_Weights directory as the input to build.py.

To retrain the two source models on CUDA, run from 01_CIFAR-10_Label_Recovery
with the official data and new output directories. The final programmed.pt
is archived as results/epoch200.pt for each model.

python BP_Baseline/CNN/train_cifar10_bp.py --data ../Shared_Data/cifar-10-batches-py --output new_cnn
python BP_Baseline/ViT/train_cifar10_vit.py --data ../Shared_Data/cifar-10-batches-py --output new_vit --crop-flip
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import secrets
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent
ROOT = SHARED.parent
BP = ROOT / "BP_Baseline"
SCORING = SHARED / "Scoring_and_Verification"
sys.path.insert(0, str(BP / "CNN"))
from wsp_eval.gpu_score import read_test_batch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_draws(models, key, fresh):
    if fresh:
        gen = secrets.SystemRandom()
        return {m: gen.sample(range(10), k=10) for m in models}
    return {m: [info["original_class_order"].index(label)
                for label in key["new_output_to_class"][m]]
            for m, info in models.items()}


def api_for(model):
    assert digest(model["api"]) == model["api_sha"]
    spec = importlib.util.spec_from_file_location("trusted_" + model["name"], model["api"])
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    return api


@torch.inference_mode()
def validate_functions(api, original, blinded, order, images, labels):
    index = torch.tensor(order)
    undo = torch.argsort(index)
    confusion = torch.zeros(10, 10, dtype=torch.long)
    count_changed = 0
    blind_correct = 0
    max_difference = 0.0
    for pixels, target in zip(images.split(128), labels.split(128)):
        x = api.normalize_rgb8(pixels)
        before = original(x)
        after = blinded(x)
        assert torch.isfinite(before).all() and torch.isfinite(after).all()
        decoded = after[:, undo]
        torch.testing.assert_close(decoded, before, atol=1e-5, rtol=1e-5)
        max_difference = max(max_difference, (decoded - before).abs().max().item())
        old_top = before.argmax(1)
        new_top = index[after.argmax(1)]
        count_changed += (old_top != new_top).sum().item()
        blind_correct += (new_top == target).sum().item()
        confusion += torch.bincount(10 * target + old_top, minlength=100).reshape(10, 10)
    original_correct = int(confusion.diag().sum())
    assert count_changed == 0 and original_correct == blind_correct
    return {
        "official_test_images": len(labels), "original_top1_correct": original_correct,
        "decoded_blind_top1_correct": blind_correct, "changed_top1_predictions": count_changed,
        "max_abs_logit_difference_after_undoing_permutation": max_difference,
        "confusion_matrix_true_by_predicted_in_original_class_order": confusion.tolist(),
        "all_ten_output_rows_most_often_predict_their_intended_class":
            torch.equal(confusion.argmax(dim=0), torch.arange(10)),
    }


def prepare():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "Shared_Data/cifar-10-batches-py",
                        help="Directory containing the official test_batch")
    parser.add_argument("--output", type=Path, help="New directory for reconstructed arrays and key")
    parser.add_argument("--fresh", action="store_true", help="Draw new permutations instead of replaying the study")
    args = parser.parse_args()
    if args.fresh and not args.output:
        parser.error("--fresh needs a new --output directory")
    if args.output and args.output.exists():
        parser.error("Choose a new output directory")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    record = json.loads((SCORING / "verification.json").read_text())
    key_file = SHARED / "Answer_Key/answer-key.json"
    assert digest(key_file) == record["answer_key_sha256"]
    key = json.loads(key_file.read_text())
    draws = get_draws(record["models"], key, args.fresh)
    images, labels = read_test_batch(args.data / "test_batch")
    generated = {}
    for name, info in record["models"].items():
        cnn = name == "CNN"
        filename = "open_compute/inference.py" if cnn else "CIFAR10-ViT3-Open/vit_weights/inference.py"
        m = {"name": name, "class": "Cifar10" + name, "head": "fc" if cnn else "head",
             "api": BP / name / filename, "api_sha": info["inference_sha256"],
             "checkpoint": SCORING / info["source"], "sha": info["source_sha256"]}
        receipt = json.loads(m["checkpoint"].with_name("epoch200.json").read_text())
        assert receipt["epoch"] == 200 and receipt["checkpoint_sha256"] == m["sha"]
        api = api_for(m)
        assert digest(m["checkpoint"]) == m["sha"]
        original = api.load_model(m["checkpoint"])
        order = draws[name]
        assert sorted(order) == list(range(10))
        named_classes = list(api.CLASS_NAMES)
        head_names = {m["head"] + ".weight", m["head"] + ".bias"}
        original_arrays = {k: v.detach().numpy() for k, v in original.state_dict().items()}
        assert head_names <= original_arrays.keys()
        blind_arrays = {k: (v[order] if k in head_names else v) for k, v in original_arrays.items()}
        assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in blind_arrays.values())
        key["new_output_to_class"][name] = [named_classes[i] for i in order]
        assert named_classes == info["original_class_order"]
        if not args.fresh:
            source = SCORING / info["permuted_weights"]
            assert digest(source) == info["permuted_sha256"]
            with np.load(source, allow_pickle=False) as archive:
                assert set(archive.files) == set(blind_arrays)
                for k, array in blind_arrays.items():
                    assert np.array_equal(archive[k], array), k
        generated[name] = blind_arrays
        blind_net = getattr(api, m["class"])()
        blind_net.load_state_dict({k: torch.from_numpy(v) for k, v in blind_arrays.items()}, strict=True)
        blind_net.eval()
        scores = validate_functions(api, original, blind_net, order, images, labels)
        for k, value in scores.items():
            if k != "max_abs_logit_difference_after_undoing_permutation":
                assert value == info["validation"][k], (name, k)
        print(name, scores["original_top1_correct"], "/", len(labels), "correct,",
              scores["changed_top1_predictions"], "changed predictions")
    if args.output:
        args.output.mkdir(parents=True)
        for name, arrays in generated.items():
            folder = args.output / "Permuted_Weights" / name
            folder.mkdir(parents=True)
            np.savez(folder / "weights.npz", **arrays)
        (args.output / "Answer_Key").mkdir()
        (args.output / "Answer_Key/answer-key.json").write_text(json.dumps(key, indent=2) + "\n")


if __name__ == "__main__":
    prepare()
