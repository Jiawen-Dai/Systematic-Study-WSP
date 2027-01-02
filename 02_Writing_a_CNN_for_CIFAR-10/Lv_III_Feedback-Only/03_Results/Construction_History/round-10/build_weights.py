"""Build the tenth and final CIFAR-10 practice submission. Requires Python 3 and NumPy.

Place beside init_zero.pt and run python build_weights.py. Optional arguments
--init and --out select other paths. Only checkpoint tensors are manipulated.
"""
import argparse
import collections
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np


# Read just the tensor metadata used by the supplied CPU float32 state dict.
# Keeping the original Torch pickle also preserves keys, strides, and layout.
class TensorMetadata(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): collections.OrderedDict,
            ("torch", "FloatStorage"): "float32",
            ("torch._utils", "_rebuild_tensor_v2"): self.tensor,
        }
        return allowed[module, name]

    def persistent_load(self, storage):
        tag, dtype, key, device, count = storage
        assert (tag, dtype, device) == ("storage", "float32", "cpu")
        return key, count

    @staticmethod
    def tensor(storage, offset, shape, strides, requires_grad, hooks):
        key, count = storage
        assert offset == 0 and count == np.prod(shape)
        assert tuple(np.empty(shape, dtype="u1").strides) == strides
        return key, shape


def read_state(path):
    with zipfile.ZipFile(path) as z:
        meta_path, = [n for n in z.namelist() if n.endswith("/data.pkl")]
        prefix = meta_path[:-len("data.pkl")]
        assert z.read(prefix + "byteorder") == b"little"
        meta = TensorMetadata(io.BytesIO(z.read(meta_path))).load()
        members = {name: prefix + "data/" + key for name, (key, _) in meta.items()}
        state = {
            name: np.frombuffer(z.read(members[name]), "<f4").reshape(shape).copy()
            for name, (_, shape) in meta.items()
        }
    return state, members


def write_state(template, path, members, state):
    payloads = {member: state[name].tobytes() for name, member in members.items()}
    with zipfile.ZipFile(template) as src, zipfile.ZipFile(path, "w") as dst:
        for entry in src.infolist():
            data = payloads[entry.filename] if entry.filename in payloads else src.read(entry)
            dst.writestr(entry, data)


# These small arrays are convolution kernels or their spatial factors.
def kernel(entries):
    result = np.zeros((3, 3), dtype=float)
    for row, col, coefficient in entries:
        result[row, col] = coefficient
    return result


def tap(dy=0, dx=0):
    return kernel([(1 + dy, 1 + dx, 1.)])


point = tap()
smooth = np.outer([1, 2, 1], [1, 2, 1]) / 16
h = np.outer([-1, 0, 1], [1, 2, 1]) / 4
v = h.T
directions = {"h": h, "v": v, "d": (h + v) / np.sqrt(2),
              "a": (h - v) / np.sqrt(2)}
horizontal_line = (tap(0, -1) + 2 * point + tap(0, 1)) / 4
vertical_line = horizontal_line.T
ring = (np.ones((3, 3)) - point) / 8


def build(state):
    expected = {
        "conv1.weight": (16, 3, 3, 3), "conv1.bias": (16,),
        "conv2.weight": (32, 16, 3, 3), "conv2.bias": (32,),
        "conv3.weight": (64, 32, 3, 3), "conv3.bias": (64,),
        "fc.weight": (10, 256), "fc.bias": (10,),
    }
    assert state.keys() == expected.keys()
    for name, value in state.items():
        assert value.dtype == np.float32 and value.shape == expected[name]
        assert not np.any(value)

    # First stage: split signed measurements before the first rectifier.
    y = np.array([.299, .587, .114])
    rg = np.array([1., -1., 0.])
    by = np.array([-.5, -.5, 1.])
    first = {}

    def pair(name, mixing, stencil, threshold=0.):
        for suffix, sign in (("+", 1), ("-", -1)):
            i = len(first)
            first[name + suffix] = i
            state["conv1.weight"][i] = (sign * mixing[:, None, None] * stencil)
            state["conv1.bias"][i] = -threshold

    pair("lum", y, point)
    pair("red_green", rg, point)
    pair("blue_yellow", by, point)
    for name, stencil in directions.items():
        pair(name, y, stencil)
    pair("extreme", y, point, .42)
    assert len(first) == 16

    # Each formula below specifies kernel coefficients on named input planes.
    # Scalar entries mean a center tap.
    def install(layer, index, inputs, terms, bias):
        weights = state[layer + ".weight"][index]
        for name, coeff in terms.items():
            stencil = point * coeff if np.isscalar(coeff) else coeff
            weights[inputs[name]] = stencil
        state[layer + ".bias"][index] = bias

    second = {}

    def mid(name, terms, bias=0.):
        i = len(second)
        second[name] = i
        install("conv2", i, first, terms, bias)

    mid("light", {"lum+": 1.})
    mid("shade", {"lum-": 1.})
    mid("blue", {"blue_yellow+": 1., "blue_yellow-": -1.,
                 "red_green+": -.32}, -.025)
    mid("leaf", {"red_green-": 1.1, "red_green+": -1.4,
                 "blue_yellow-": .62, "blue_yellow+": -.70}, -.035)
    mid("earth", {"red_green+": .78, "red_green-": -.95,
                  "blue_yellow-": .55, "blue_yellow+": -.8}, -.035)
    mid("paint", {"red_green+": 1.18, "red_green-": .50,
                  "blue_yellow-": .66, "blue_yellow+": 1.18}, -.48)
    mid("chroma", {"red_green+": 1., "red_green-": 1.,
                   "blue_yellow+": 1., "blue_yellow-": 1.})
    for name, polarity in (("pale", "+"), ("ink", "-")):
        mid(name, {"extreme" + polarity: .65, "lum" + polarity: .35,
                   "red_green+": -.32, "red_green-": -.32,
                   "blue_yellow+": -.33, "blue_yellow-": -.33}, -.07)
    for axis in directions:
        mid("fine_" + axis, {axis + "+": 1., axis + "-": 1.})
    for axis, stencil in directions.items():
        for suffix, sign in (("+", 1), ("-", -1)):
            mid("coarse_" + axis + suffix,
                {"lum+": sign * stencil, "lum-": -sign * stencil})
    for axis, perp in (("h", "v"), ("v", "h"), ("d", "a"), ("a", "d")):
        mid("oriented_" + axis, {axis + "+": smooth, axis + "-": smooth,
                                 perp + "+": -1.2 * smooth,
                                 perp + "-": -1.2 * smooth}, -.015)
    for name, stencil in (
        ("glint", point - ring), ("dot", ring - point),
        ("dark_band", (tap(-1, 0) + tap(1, 0)) / 2 - point),
        ("dark_post", (tap(0, -1) + tap(0, 1)) / 2 - point),
    ):
        mid(name, {"lum+": stencil, "lum-": -stencil}, -.055)
    mid("grain", {axis + suffix: .25 * smooth
                  for axis in directions for suffix in ("+", "-")}, -.17)
    mid("yellow", {"blue_yellow-": 1., "blue_yellow+": -1.})
    mid("one", {}, 1.)
    assert len(second) == 32

    # Higher stages combine chromatic, geometric and contextual cues.
    # H/V denote a horizontal/vertical boundary; the derivative is normal to it.
    classes = "airplane automobile bird cat deer dog frog horse ship truck".split()
    plane, car, bird, cat, deer, dog, frog, horse, ship, truck = classes
    head = state["fc.weight"].reshape(10, 64, 2, 2)
    third = {}

    def channel(name, terms, bias=0., interior=False):
        i = len(third)
        third[name] = i
        terms = dict(terms)
        if interior:
            # The constant plane vanishes in padding, giving an exact mask
            # for the outermost row and column at this resolution.
            terms["one"] = 8 * (tap(-1, 0) + tap(1, 0) + tap(0, -1) + tap(0, 1))
            bias -= 32.
        install("conv3", i, second, terms, bias)
        return i

    def vote(i, scores):
        for label, coefficient in scores.items():
            if np.isscalar(coefficient):
                head[classes.index(label), i] += coefficient / 4
            else:
                top, bottom = coefficient
                head[classes.index(label), i, 0] += top / 2
                head[classes.index(label), i, 1] += bottom / 2

    def cue(name, terms, scores, bias=0., interior=False):
        i = channel(name, terms, bias, interior)
        vote(i, scores)
        return i

    def coarse(kh=0., kv=0., kd=0., ka=0.):
        return {"coarse_" + axis + s: k for axis, k in zip("hvda", (kh, kv, kd, ka))
                for s in ("+", "-")}

    # Color and tone. Regional votes distinguish water, sky, and ground.
    cue("blue", {"blue": 1.},
        {plane: (3.55, 1.50), ship: (.90, 3.75), bird: (1.20, .20), frog: -1.0,
         deer: -.8, horse: (.45, -.4), cat: -.4, dog: -.5})
    cue("leaf", {"leaf": 1.},
        {bird: (2.35, .90), deer: (2.6, 3.05), frog: (2.8, 1.7),
         horse: (.05, 3.40), plane: -1.7, ship: -2.3, car: (.10, -.65),
         truck: -.65, cat: -.65, dog: -.25})
    cue("earth", {"earth": 1.},
        {cat: .95, dog: 1.8, frog: 1.45, deer: 1.1, horse: (.65, .35),
         ship: -1.25, plane: -1.35, car: -.4, truck: -.4})
    cue("vivid", {"paint": 1.}, {car: 2.1, truck: 1.65, bird: 1.0,
                                deer: -.9, cat: -.65, horse: -.5, frog: -.4})
    cue("neutral_white", {"pale": 1.},
        {plane: (1.05, .55), ship: (1.65, -.6), car: (.15, -.40),
         truck: (.95, -.7), dog: .55, frog: -.95, deer: -.6})
    cue("neutral_black", {"ink": 1.},
        {car: (.4, 1.55), truck: (-.5, 1.0), cat: .65, frog: .55,
         plane: -.65, ship: (.1, -.65), deer: -.45, horse: (.1, .55)})
    cue("yellow", {"yellow": 1.}, {deer: .65, frog: 1.1, cat: .42,
                                   dog: .45, plane: -.6, ship: -.65})
    for name, sign in (("light", 1), ("shade", -1)):
        vote(channel(name, {name: 1.}),
             {plane: (.36 * sign, .43 * sign), ship: (.58 * sign, -.30 * sign),
              bird: (.04 * sign, .14 * sign), frog: -.46 * sign,
              truck: (.33 * sign, -.23 * sign), horse: (.20 * sign, .03 * sign)})

    # Smooth regions and texture, including their interaction with color.
    fine = {"fine_" + a: .25 for a in directions}
    coarse_mean = coarse(.25, .25, .25, .25)

    def combine(*parts):
        result = {}
        for factor, terms in parts:
            for name, value in terms.items():
                if np.isscalar(value):
                    value = value * point
                result[name] = result.get(name, 0.) + factor * value
        return result

    cue("open_sky", combine((1., {"light": .47, "shade": -.30, "blue": .72,
                                  "leaf": -.8, "earth": -.8}),
                            (-.86, fine), (-.76, coarse_mean)),
        {plane: (1.45, 2.00), ship: (1.55, .08), bird: (.36, .1),
         truck: (.53, -.1), deer: -.35, cat: -.50, dog: -.30, frog: -.6}, .20)
    # Lower-field horizontal texture receives a base vote even on gray water.
    # Coincident blue adds a bounded bonus: for b >= 0,
    # ReLU(z) - ReLU(z-b) = min(ReLU(z), b).
    ripple = {"oriented_h": 1.45, "oriented_v": -.90, **coarse(.73, -.75)}
    cue("ripples", ripple, {ship: (.24, 3.60)}, -.03)
    cue("ripples_without_blue", {**ripple, "blue": -1.35},
        {ship: (-.04, -2.00)}, -.03)
    cue("smooth_field", combine((-.90, fine), (-.65, coarse_mean)),
        {plane: (1.00, 1.3), bird: (1.05, .95), horse: (.30, .05),
         frog: -.42}, .245)
    cue("fine_foliage", combine((1., {"leaf": 1.1, "yellow": .15}),
                                (.8, fine), (.25, coarse_mean)),
        {deer: (.76, 1.1), frog: (.92, .7), horse: (.05, .7), bird: (.75, .25),
         plane: -.5, ship: -.65}, -.22)
    cue("smooth_foliage", combine((1., {"leaf": 1.05, "yellow": .18}),
                                  (-.60, fine), (-.22, coarse_mean)),
        {bird: (2.7, 1.25), deer: 1.2, horse: (0., 1.25), frog: .30}, -.03)
    cue("warm_fine_detail", combine((1., {"earth": .42, "yellow": .12,
                                         "chroma": -.12}), (1.25, fine),
                                    (-.35, coarse_mean)),
        {cat: 2.2, frog: 1.4, dog: 1.35, deer: .8, ship: -.8,
         car: -.55, plane: -.7}, -.115)
    cue("warm_smooth", combine((1., {"earth": 1., "paint": -.85}),
                               (-.68, fine), (-.15, coarse_mean)),
        {dog: 1.85, horse: 1.25, deer: .55, cat: .35}, -.04)
    cue("fine_disorder", combine((1.55, fine), (-.72, coarse_mean),
                                 (-.7, {"oriented_h": 1., "oriented_v": 1.})),
        {cat: 3.1, dog: 1.25, frog: 2.7, bird: .6, ship: -.7,
         car: -.9, truck: -.75}, -.025)
    cue("grain", {"grain": 1.}, {cat: 2.15, frog: 1.25, deer: .6,
                                  plane: -1.05, ship: -.65, dog: .5})
    cue("broad_boundary", combine((1.42, coarse_mean), (-1.20, fine)),
        {horse: 1.80, car: 1.10, truck: .78, dog: 1.30, deer: -.30,
         bird: .2, frog: -.55}, -.07)

    for axis, perp, scores in (
        ("h", "v", {ship: (.80, 2.15), car: (1.05, 2.15), truck: (.95, 1.55),
                    plane: .75, frog: -.65, cat: -.55}),
        ("v", "h", {truck: (1.85, 1.25), horse: (.15, 2.), car: .8,
                    deer: (.75, .55), ship: -.5, plane: -.55, dog: .45}),
        ("d", "a", {bird: 1.0, plane: .70, cat: .9, dog: .50, truck: -.6}),
        ("a", "d", {bird: 1.0, plane: .70, cat: .9, dog: .50, truck: -.6}),
    ):
        terms = {"coarse_" + axis + s: 1. for s in ("+", "-")}
        terms.update({"coarse_" + perp + s: -1.38 for s in ("+", "-")})
        terms["oriented_" + axis] = .80
        cue("dominant_" + axis, terms, scores, -.045)

    for axis, perp, line, scores in (
        ("h", "v", horizontal_line, {ship: 2.05, car: 1.70, truck: 1.95, plane: .50}),
        ("v", "h", vertical_line, {truck: 2.75, car: .8, horse: (.1, 1.5),
                                   deer: (.7, .35)}),
    ):
        for s, opposite in (("+", "-"), ("-", "+")):
            # Same-polarity collinear responses along a contour, with a veto
            # from polarity reversals and from perpendicular edges.
            terms = {"coarse_" + axis + s: line,
                     "coarse_" + axis + opposite: -1.05 * line,
                     "oriented_" + perp: -1.35 * line,
                     "oriented_" + axis: .38 * line}
            cue("line_" + axis + s, terms, scores, -.13)

    skyline = tap(-1, 0) - tap(1, 0)
    cue("light_over_dark", {"light": skyline, "shade": -skyline,
                            "oriented_h": .85, "oriented_v": -.7},
        {ship: (1.1, .35), truck: (.45, .85), car: (.50, 1.10),
         plane: .20, horse: (.5, .1)}, -.20, True)
    cue("bright_below_edge", {"light": -skyline, "shade": skyline,
                              "oriented_h": .55, "oriented_v": -.75},
        {ship: (.2, 1.35), car: (.1, .95), truck: (.25, .50)}, -.22, True)
    cue("ground_under_sky", {"leaf": 1.28 * tap(1, 0) - .65 * tap(-1, 0),
                             "light": .50 * tap(-1, 0), "blue": .65 * tap(-1, 0),
                             "earth": -.35 * tap(-1, 0)},
        {horse: (.85, 1.90), deer: (.30, .90), plane: -.40, frog: -.40,
         dog: -.60, cat: -.75},
        -.145, True)
    cue("dark_hull", {"ink": 1.2, "shade": .22, "pale": .70 * tap(-1, 0),
                      "blue": .85 * tap(1, 0), "oriented_h": .8,
                      "oriented_v": -.60, "leaf": -.60, "earth": -.50},
        {ship: (1.1, 1.6), car: (.3, .6), plane: .20}, -.20, True)
    cue("dark_underbody", {"dark_band": 1.1 * horizontal_line,
                           "ink": .88 * horizontal_line,
                           "pale": .72 * tap(-1, 0), "leaf": -.60,
                           "oriented_h": .60, "oriented_v": -.55},
        {car: (.40, 2.4), truck: (.15, 1.65), ship: (.15, .7)}, -.155, True)
    legs = {"dark_post": 1.68 * vertical_line,
            "oriented_v": 1.08 * vertical_line, "leaf": .75,
            "earth": .30, "oriented_h": -.8}
    cue("legs_against_ground", legs,
        {horse: (.05, 3.6), deer: (.2, 1.3), truck: (.5, .1)}, -.14, True)
    cue("light_panel", {"pale": .90, "chroma": -.20, "oriented_v": .75,
                        "ink": .68 * (tap(0, -1) + tap(0, 1)),
                        "grain": -.9},
        {truck: (2.9, 1.4), car: (.75, .65), dog: .4}, -.16, True)
    cue("two_dark_patches", {"ink": .85 * (tap(0, -1) + tap(0, 1)) - .7 * point,
                             "dot": .95 * horizontal_line, "oriented_h": .65,
                             "leaf": -.65, "earth": -.35},
        {car: (.2, 2.45), truck: (.1, 1.15), cat: (.4, .1)}, -.14, True)
    cue("paint_and_trim", {"paint": 1.2, "ink": .64 * ring, "oriented_h": .85,
                           "leaf": -.65, "grain": -.55},
        {car: 2.25, truck: 1.35, bird: .5}, -.16, True)
    cue("dark_muzzle", {"dot": 1.45, "shade": point - ring,
                        "earth": .73 * ring, "pale": .40 * ring,
                        "oriented_h": -.48}, {dog: 2.9, cat: 1.05, bird: .42},
        -.165, True)
    cue("fur_stripes", {"dark_post": 1.25, "dark_band": .55, "grain": 1.05,
                        "chroma": -.26, "earth": .45,
                        "glint": .90 * ring}, {cat: 3.15, dog: .75, frog: .65},
        -.11, True)
    cue("mottling", {"dot": .95, "glint": .85, "grain": 1.1, "leaf": .45,
                     "yellow": .46, "oriented_h": -.68, "oriented_v": -.68},
        {frog: 2.45, deer: 1.10, cat: .45, dog: .55}, -.12)
    cue("dark_in_leaves", {"shade": .62, "leaf": 1.0 * ring, "earth": .5,
                           "blue": -.60, "pale": -.50},
        {frog: 1.80, deer: 1.25, bird: .55, plane: -.35}, -.14)
    cue("smooth_colored_subject", combine((1., {"earth": 1., "paint": -.95,
                                               "leaf": .70 * ring}),
                                          (-.70, fine)),
        {horse: 1.35, dog: 1.30, deer: 1.05}, -.075, True)
    cue("bright_subject_detail", {"pale": .9, "shade": .72 * ring,
                                  "grain": .8, "oriented_v": -.64},
        {dog: 1.8, cat: 1.1, bird: .65}, -.165, True)

    # Compact high-contrast markings in a quiet local surround, in both
    # polarities. The signed center-surround term rejects uniform areas.
    surround_detail = {"fine_" + axis: -.24 * ring for axis in directions}
    for polarity, tag in ((1., "light"), (-1., "dark")):
        contrast = polarity * (point - ring)
        cue("isolated_" + tag, {"light": contrast, "shade": -contrast,
                               **surround_detail},
            {bird: 2.8, plane: 1.45, dog: .70, horse: .55}, -.07, True)

    # A dark lower contour with a lighter, weakly colored region below it.
    below = tap(1, 0)
    edge_to_ground = .72 * (below - point)
    cue("road_under_body", {"light": edge_to_ground, "shade": -edge_to_ground,
                            "ink": .60, "dark_band": .55, "oriented_h": .56,
                            "grain": -.95 * below, "chroma": -.80 * below,
                            "blue": -.65 * below},
        {car: (.15, 1.60), truck: (.10, 1.35)}, -.14, True)

    # A shift toward the image midline on each side over-counts the inner
    # two columns and drops the outer two. Subtracting an unshifted vote
    # isolates their difference exactly. The same construction works by row.
    def middle_contrast(name, mix, axis, scores, base_channels=None):
        if base_channels is None:
            channel(name + "_base", mix)
            base_channels = {name + "_base": 1.}
        offsets = [(0, 1), (0, -1)] if axis == "x" else [(1, 0), (-1, 0)]
        for base_name, factor in base_channels.items():
            vote(third[base_name], {k: -4 * factor * val for k, val in scores.items()})
        for side, (dy, dx) in enumerate(offsets):
            i = channel(name + str(side), {k: val * tap(dy, dx) for k, val in mix.items()})
            for label, val in scores.items():
                if axis == "x":
                    head[classes.index(label), i, :, side] += val
                else:
                    head[classes.index(label), i, side, :] += val

    middle_contrast("central_shade", {"shade": 1.}, "x",
                    {bird: .36, deer: .45, horse: .75, plane: .44, ship: .28,
                     frog: -.16, car: .22, dog: .15}, {"shade": 1.})
    middle_contrast("central_plant", {"leaf": 1.}, "x",
                    {bird: -.7, deer: -1.02, horse: -1.05, frog: .64,
                     car: -.32, dog: -.25}, {"leaf": 1.})
    middle_contrast("central_warmth", {"earth": 1.}, "x",
                    {horse: 1.25, deer: 1.12, dog: 1.02, bird: .65, frog: .32},
                    {"earth": 1.})
    middle_contrast("middle_band", {"shade": .85, "ink": .35}, "y",
                    {plane: 1.12, ship: 1.22, car: .55, horse: .47, bird: .40,
                     truck: .14, frog: -.21}, {"shade": .85, "neutral_black": .35})
    middle_contrast("concentrated_contours", fine, "x",
                    {bird: 2.7, cat: 1.85, dog: 1.65, horse: .80,
                     deer: .68, frog: -.45, truck: -.55})
    middle_contrast("middle_contours", fine, "y",
                    {plane: 1.75, ship: 1.5, car: 1.15, bird: .85,
                     truck: .15, frog: -.50}, {"concentrated_contours_base": 1.})

    # Compare upper and lower edge density using the existing fine-edge
    # channel. A more textured upper field supports an automobile on a road.
    vote(third["concentrated_contours_base"],
         {car: (.75, -.75), truck: (.35, -.35), ship: (-.65, .65)})

    # Opposite diagonal slopes on the two flanks of a roof or a head.
    # The second slope gets the mirror-image weights. A uniform diagonal
    # texture therefore has zero net contribution to this vote.
    for label, upper, lower in ((car, 1.80, .25), (truck, -.65, 0.),
                                (cat, .45, 1.50), (dog, 1.10, .80),
                                (bird, .50, .55)):
        flanks = np.array([[upper, -upper], [-lower, lower]], dtype=np.float32) / 2
        row = classes.index(label)
        head[row, third["dominant_d"]] += flanks
        head[row, third["dominant_a"]] -= flanks

    # Start with the third submission's complete readout, biases included.
    bias = {plane: .23, car: -.075, bird: .405, cat: .245, deer: .075,
            dog: .175, frog: -.295, horse: .165, ship: -.295, truck: -.07}
    for idx, label in enumerate(classes):
        state["fc.bias"][idx] = bias[label]

    # Compile the following hand-written score combinations into the affine
    # head. Each row here contains only weights and its bias. All references
    # on the right use the same frozen starting rows.
    initial = np.column_stack((state["fc.weight"], state["fc.bias"])).astype(np.float64)
    base = dict(zip(classes, initial))
    revised = {
        plane: base[plane] + .04 * (base[bird] - base[truck]),
        car: base[car] + .065 * (base[truck] - base[plane]),
        bird: base[bird],
        cat: (.40 * base[cat] + .60 * base[dog] + .06 * (base[car] - base[truck])
              + .04 * (base[car] - base[ship]) + .06 * (base[dog] - base[deer])),
        deer: base[deer] + .075 * (base[bird] - base[dog]),
        dog: base[dog],
        frog: base[frog],
        horse: base[horse] + .10 * (base[deer] - base[bird]) + .07 * (base[cat] - base[frog]),
        ship: base[ship],
        truck: base[truck] + .12 * (base[car] - base[dog]),
    }
    offsets = {plane: .035, car: .025, bird: .070, cat: .045, deer: .015,
               dog: .025, frog: .060, horse: .045, ship: .010, truck: .035}
    for idx, label in enumerate(classes):
        state["fc.weight"][idx] = revised[label][:-1]
        state["fc.bias"][idx] = revised[label][-1] + offsets[label]

    # Reduce the pet vote where dark or finely textured vegetation is present.
    vote(third["fine_foliage"], {cat: -.40})
    vote(third["dark_in_leaves"], {cat: -.65})
    vote(third["mottling"], {frog: .55})
    vote(third["grain"], {frog: 1.8})
    cue("grain_without_ground_color", {"grain": 1., "yellow": -.95,
                                      "leaf": -.55, "earth": -.27}, {frog: -1.8})

    left, right = tap(0, -1), tap(0, 1)
    above, below = tap(-1, 0), tap(1, 0)
    body = {"oriented_h": 1.45 * above, "earth": .78 * above,
            "shade": .40 * above, "pale": .34 * above}
    vote(third["legs_against_ground"], {horse: (.15, 1.90), deer: (.06, .60)})
    cue("unbacked_strokes", combine((1., legs), (-1., body)),
        {horse: (-.15, -1.75), deer: (-.06, -.60)}, -.14, True)

    # Share the vehicle vote between the original underbody cues and a dark
    # patch bounded on both axes. The difference of the two hinges caps
    # the horizontal response by its nonnegative vertical support.
    sides = (left + right) / 2
    across = .52 * (sides - point)
    wheel_x = {"light": across, "shade": -across, "dark_post": 1.05,
               "coarse_v-": .67 * left - .43 * right,
               "coarse_v+": .67 * right - .43 * left, "leaf": -.42, "earth": -.22}
    wheel_y = {"dark_band": 1.20, "coarse_h-": .78 * above, "coarse_h+": .78 * below}
    wheel_votes = {car: (.15, 2.30), truck: (.07, 1.55), ship: (0., -.32)}
    cue("wheel_across", wheel_x, wheel_votes, -.095, True)
    cue("wheel_across_only", combine((1., wheel_x), (-1., wheel_y)),
        {k: (-t, -b) for k, (t, b) in wheel_votes.items()}, -.095, True)
    vote(third["two_dark_patches"], {car: (-.10, -1.18), truck: (-.04, -.55)})
    vote(third["road_under_body"], {car: (-.07, -.78), truck: (-.04, -.65)})

    # Horizontal structure close to the side margins, relative to its
    # full-field mean. Three of the sixteen cells in each quadrant contribute.
    horizontal = {"coarse_h+": 1., "coarse_h-": 1., "coarse_v+": -1.38,
                  "coarse_v-": -1.38, "oriented_h": .80}
    side_terms = {k: v * (left + right) for k, v in horizontal.items()}
    side_terms["one"] = 16 * (above + below - left - right)
    margin = {ship: (1.65, 3.40), car: (-.66, -2.15),
              plane: (-.99, -1.55), truck: (-.44, -1.20)}
    cue("lateral_horizontal", side_terms, margin, -16.045)
    vote(third["dominant_h"], {k: (-t * 3 / 16, -b * 3 / 16) for k, (t, b) in margin.items()})
    for label, strength in ((truck, 1.30), (car, -.70)):
        upper_flanks = np.array([strength, -strength], dtype=np.float32) / 2
        row = classes.index(label)
        head[row, third["line_v+"], 0] += upper_flanks
        head[row, third["line_v-"], 0] -= upper_flanks

    # Keep submission 9's cat row. Start the dog and horse rows from
    # opposite sides of their previous boundary before adding local cues.
    # The destination indices follow the exact class order in inference.py.
    cat_row, dog_row, horse_row = map(classes.index, (cat, dog, horse))
    destination = [cat_row, dog_row, horse_row]
    source = [dog_row, horse_row, cat_row]
    for parameter in ("fc.weight", "fc.bias"):
        rows = state[parameter]
        rows[destination] = rows[source]

    # Favor horses when lower vertical strokes meet a contrasting body and
    # the vegetation is concentrated below. The matched hinge pair gives
    # the same bounded body/stroke measurement used above.
    vote(third["legs_against_ground"], {horse: (0., 1.20), dog: (0., -.40)})
    vote(third["unbacked_strokes"], {horse: (0., -1.20), dog: (0., .40)})
    vote(third["ground_under_sky"], {horse: (.20, .52), dog: (-.06, -.22)})
    vote(third["leaf"], {horse: (-.32, .70), dog: (.04, -.25)})
    vote(third["dark_muzzle"], {dog: (.25, .60)})
    vote(third["bright_subject_detail"], {dog: .30})
    state["fc.bias"][horse_row] += .045
    state["fc.bias"][dog_row] += .015

    # Give birds a small additional vote for isolated contrast against a
    # bright or smoothly colored field. Dense mottling offsets that vote.
    vote(third["smooth_foliage"], {bird: (.48, .12)})
    vote(third["isolated_dark"], {bird: .38})
    vote(third["isolated_light"], {bird: .38})
    vote(third["light"], {bird: (.18, .05)})
    vote(third["shade"], {bird: (-.18, -.05)})
    vote(third["mottling"], {bird: -.32})

    assert len(third) <= 64
    assert all(np.isfinite(x).all() for x in state.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, default=Path("init_zero.pt"))
    parser.add_argument("--out", type=Path, default=Path("programmed.pt"))
    args = parser.parse_args()
    if args.init.resolve() == args.out.resolve():
        parser.error("--out must be different from --init")
    state, members = read_state(args.init)
    build(state)
    write_state(args.init, args.out, members, state)
    restored, _ = read_state(args.out)
    assert restored.keys() == state.keys()
    for key in state:
        assert np.array_equal(state[key], restored[key])


if __name__ == "__main__":
    main()
