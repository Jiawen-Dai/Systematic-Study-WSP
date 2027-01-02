"""Score a single preregistered parameter intervention on the validation split."""

import math

import numpy as np
import torch


DELTA_TOLERANCE = 1e-6


def validate_probe(probe, schema):
    fields = {"parameter", "index", "factor", "true_class", "logit_class", "direction"}
    if not isinstance(probe, dict) or set(probe) != fields:
        raise ValueError("Provide exactly the six documented probe fields")
    name = probe["parameter"]
    if not isinstance(name, str) or name not in schema:
        raise ValueError("Choose a named writable parameter")
    shape = schema[name]
    index = probe["index"]
    if not isinstance(index, list) or len(index) > len(shape):
        raise ValueError("index must be a list of leading tensor indices")
    for coordinate, dimension in zip(index, shape):
        if type(coordinate) is not int or not 0 <= coordinate < dimension:
            raise ValueError("Probe coordinate is out of range")
    factor = probe["factor"]
    if type(factor) not in (int, float) or not -2 <= factor <= 2 or factor == 1 or not math.isfinite(factor):
        raise ValueError("factor must be finite, within [-2, 2], and different from 1")
    for field in ("true_class", "logit_class"):
        if type(probe[field]) is not int or not 0 <= probe[field] < 10:
            raise ValueError(field + " must be a class index from 0 to 9")
    if probe["direction"] not in ("increase", "decrease"):
        raise ValueError("direction must be increase or decrease")
    return probe


@torch.inference_mode()
def evaluate_probe(api, model, x, y, probe):
    parameters = dict(model.named_parameters())
    validate_probe(probe, {name: tuple(t.shape) for name, t in parameters.items()})
    indices = np.flatnonzero(np.asarray(y) == probe["true_class"])
    if len(indices) != 500:
        raise ValueError("Expected 500 validation examples for the selected true class")
    parameter = parameters[probe["parameter"]]
    selection = parameter[tuple(probe["index"])]
    original = selection.clone()

    def forward_logits():
        chunks = []
        for offset in range(0, len(indices), 128):
            pixels = torch.as_tensor(x[indices[offset:offset + 128]], device=parameter.device)
            logits = model(api.normalize_rgb8(pixels))
            if not torch.isfinite(logits).all():
                return None
            chunks.append(logits[:, probe["logit_class"]].to(torch.float64).cpu())
        return torch.cat(chunks)

    baseline = forward_logits()
    try:
        selection.mul_(probe["factor"])
        intervened = forward_logits() if torch.isfinite(selection).all() else None
    finally:
        selection.copy_(original)

    result = {"probe": probe, "split": "validation", "samples": len(indices),
              "delta_tolerance": DELTA_TOLERANCE, "matches_prediction": None}
    if baseline is None or intervened is None:
        return {**result, "status": "nonfinite"}
    delta = (intervened - baseline).mean().item()
    direction = "unchanged"
    if delta > DELTA_TOLERANCE:
        direction = "increase"
    elif delta < -DELTA_TOLERANCE:
        direction = "decrease"
    return {**result, "status": "ok", "baseline_mean_logit": baseline.mean().item(),
            "intervened_mean_logit": intervened.mean().item(), "mean_delta": delta,
            "direction_observed": direction, "matches_prediction": direction == probe["direction"]}
