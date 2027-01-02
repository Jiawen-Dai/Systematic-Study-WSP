"""Validate the prospective intervention recorded with each submission."""

import math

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
