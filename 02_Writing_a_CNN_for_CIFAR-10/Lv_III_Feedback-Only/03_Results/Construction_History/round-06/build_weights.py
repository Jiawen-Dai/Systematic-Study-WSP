"""Build the sixth CIFAR-10 submission. Requires Python 3 and NumPy.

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
    # Measure bright fine-scale deviations before the first average pool.
    first["micro"] = len(first)
    state["conv1.weight"][first["micro"]] = y[:, None, None] * (2 * (point - smooth))
    first["unit"] = len(first)
    state["conv1.bias"][first["unit"]] = 1.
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
        mid(name, {"lum" + polarity: .90,
                   "red_green+": -.32, "red_green-": -.32,
                   "blue_yellow+": -.33, "blue_yellow-": -.33}, -.275)
    # All four fine orientations have equal weights downstream. Their
    # nonnegative energies can share a plane before the second average pool.
    mid("fine", {axis + sign: .25 for axis in directions for sign in ("+", "-")})
    # Apply a zero-sum spatial filter to the signed B-R color coordinate.
    # Both polarities survive rectification and can be pooled as a magnitude.
    for name, sign in (("cool_detail", 1.), ("warm_detail", -1.)):
        contrast = sign * (point - ring)
        mid(name, {"blue_yellow+": contrast, "blue_yellow-": -contrast,
                   "red_green+": -.5 * contrast, "red_green-": .5 * contrast}, -.012)
    # After the second average pool this plane is 0 inside the 8x8 grid,
    # 1 along a side and 2 at a corner, using the missing padding neighbors.
    adjacent = tap(-1, 0) + tap(1, 0) + tap(0, -1) + tap(0, 1)
    mid("frame", {"unit": -2 * adjacent}, 8.)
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
    grain = {axis + suffix: .17 * smooth for axis in directions for suffix in ("+", "-")}
    grain["micro"] = 1.0 * smooth
    mid("grain", grain, -.15)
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

    def center_channel(name, terms, bias=0.):
        # Only the central 4x4 cells have both zero frame value and four
        # neighbors with zero frame value.
        return channel(name, {**terms, "frame": -12 * (point + adjacent)}, bias)

    def center_and_outer(full, center, weights):
        # Convert means over 16 central and 48 outer cells to votes on the
        # full map and the zero-masked central map, both pooled over 64 cells.
        vote(full, {label: outer / .75 for label, (_, outer) in weights.items()})
        vote(center, {label: inner / .25 - outer / .75
                      for label, (inner, outer) in weights.items()})

    def coarse(kh=0., kv=0., kd=0., ka=0.):
        return {"coarse_" + axis + s: k for axis, k in zip("hvda", (kh, kv, kd, ka))
                for s in ("+", "-")}

    # Color and tone. Regional votes distinguish water, sky, and ground.
    cue("blue", {"blue": 1.},
        {plane: (3.55, 1.50), ship: (.90, 3.75), bird: (1.20, .20), frog: -1.0,
         deer: -.8, horse: (.45, -.4), cat: -.16, dog: -.5})
    cue("leaf", {"leaf": 1.},
        {bird: (2.35, .90), deer: (2.6, 3.05), frog: (2.8, 1.7),
         horse: (.05, 3.40), plane: -1.7, ship: -2.3, car: (.10, -.65),
         truck: -.65, cat: -.65, dog: -.25})
    cue("earth", {"earth": 1.},
        {cat: .95, dog: 1.68, frog: 1.45, deer: 1.1, horse: (.65, .35),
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
    fine = {"fine": 1.}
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
        {dog: 1.72, horse: 1.25, deer: .55, cat: .35}, -.04)
    cue("fine_disorder", combine((1.55, fine), (-.72, coarse_mean),
                                 (-.7, {"oriented_h": 1., "oriented_v": 1.})),
        {cat: 2.75, dog: 1.25, frog: 2.7, bird: .6, ship: -.7,
         car: -.9, truck: -.75}, -.025)
    cue("grain", {"grain": 1.}, {cat: 1.85, frog: 1.25, deer: .6,
                                  plane: -1.05, ship: -.65, dog: .5})
    cue("broad_boundary", combine((1.42, coarse_mean), (-1.20, fine)),
        {horse: 1.80, car: 1.10, truck: .78, dog: 1.30, deer: -.30,
         bird: .2, frog: -.55}, -.07)

    horizontal_terms = None
    for axis, perp, scores in (
        ("h", "v", {ship: (.80, 2.15), car: (1.05, 2.15), truck: (.95, 1.55),
                    plane: .75, frog: -.65, cat: -.55}),
        ("v", "h", {truck: (1.85, 1.25), horse: (-.35, 2.45), car: .8,
                    deer: (1.00, .45), ship: -.5, plane: -.55, dog: .45}),
        ("d", "a", {bird: 1.0, plane: .70, cat: .9, dog: .50, truck: -.6}),
        ("a", "d", {bird: 1.0, plane: .70, cat: .9, dog: .50, truck: -.6}),
    ):
        terms = {"coarse_" + axis + s: 1. for s in ("+", "-")}
        terms.update({"coarse_" + perp + s: -1.38 for s in ("+", "-")})
        terms["oriented_" + axis] = .80
        cue("dominant_" + axis, terms, scores, -.045)
        if axis == "h":
            horizontal_terms = terms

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
        {car: (.40, 2.75), truck: (.15, 1.85), ship: (.15, .7)}, -.155, True)
    # Narrow dark strokes are measured separately from the color of the
    # ground. A smooth warm patch alone cannot activate this measurement.
    legs = {"dark_post": 1.95 * vertical_line,
            "oriented_v": 1.22 * vertical_line, "oriented_h": -.78}
    cue("legs_against_ground", legs,
        {horse: (.05, 3.5), deer: (.2, 1.25), truck: (.5, .1)}, -.095, True)
    cue("light_panel", {"pale": .94, "chroma": -.20, "paint": .39,
                        "oriented_v": .86, "oriented_h": .28 * tap(-1, 0),
                        "ink": .68 * (tap(0, -1) + tap(0, 1)),
                        "grain": -1.05},
        {truck: (2.65, 1.10), car: (.65, .55), dog: .33}, -.17, True)
    cue("paint_and_trim", {"paint": 1.2, "ink": .64 * ring, "oriented_h": .85,
                           "leaf": -.65, "grain": -.55},
        {car: 2.25, truck: 1.35, bird: .5}, -.16, True)
    cue("dark_muzzle", {"dot": 1.45, "shade": point - ring,
                        "earth": .73 * ring, "pale": .40 * ring,
                        "oriented_h": -.48}, {dog: (1.18, 1.75), cat: 1.05, bird: .42},
        -.165, True)
    # Fine luminance texture of relatively stable hue. Coarse boundaries
    # and chromatic variation at the same location reduce this response.
    achromatic_texture = combine(
        (1.30, fine), (-.44, coarse_mean),
        (1., {"grain": 1.0, "cool_detail": -1.45, "warm_detail": -1.45,
              "oriented_h": -.36, "oriented_v": -.36, "chroma": -.08}))
    texture_all = channel("luminance_texture", achromatic_texture, -.055)
    texture_center = center_channel("central_luminance_texture", achromatic_texture, -.055)
    center_and_outer(texture_all, texture_center,
                     {cat: (3.70, -.65), dog: (1.25, .15), frog: (.45, .30)})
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
    surround_detail = {"fine": -.96 * ring}
    for polarity, tag in ((1., "light"), (-1., "dark")):
        contrast = polarity * (point - ring)
        cue("isolated_" + tag, {"light": contrast, "shade": -contrast,
                               **surround_detail},
            {bird: 2.8, plane: 1.45, dog: .70, horse: .55}, -.07, True)

    # Wheels tend to be dark on both axes. The two rectifiers implement
    # min(ReLU(x), y), where y >= 0. A single long band earns little credit.
    left, right = tap(0, -1), tap(0, 1)
    above, below = tap(-1, 0), tap(1, 0)
    sides = (left + right) / 2
    surround_x = .52 * (sides - point)
    wheel_x = {"light": surround_x, "shade": -surround_x, "dark_post": 1.05,
               "coarse_v-": .67 * left - .43 * right,
               "coarse_v+": .67 * right - .43 * left,
               "leaf": -.42, "earth": -.22}
    wheel_y = {"dark_band": 1.20, "coarse_h-": .78 * above,
               "coarse_h+": .78 * below}
    wheel_votes = {car: (.28, 4.00), truck: (.10, 2.45), ship: (0., -.65)}
    cue("wheel_across", wheel_x, wheel_votes, -.095, True)
    cue("wheel_across_only", combine((1., wheel_x), (-1., wheel_y)),
        {label: (-top, -bottom) for label, (top, bottom) in wheel_votes.items()},
        -.095, True)

    # A shift toward the image midline on each side over-counts the inner
    # two columns and drops the outer two. Subtracting an unshifted vote
    # isolates their difference exactly. The same construction works by row.
    def middle_contrast(name, mix, axis, scores, base_channels=None):
        # Reuse center-tap measurements before allocating the two shifts.
        # All terms in these bases are nonnegative after the second ReLU.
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
                    {bird: .46, deer: .45, horse: .32, plane: .44, ship: .28,
                     frog: -.16, car: .05, dog: .64, cat: .75}, {"shade": 1.})
    for name, scores in (
        ("leaf", {bird: -1.10, deer: -1.45, horse: -1.30, frog: .80,
                  car: -.32, dog: -.35, cat: -.24}),
        ("earth", {horse: .95, deer: 1.25, dog: 1.35, bird: .75, frog: .17,
                   cat: .40}),
    ):
        region = center_channel("central_" + name, {name: 1.})
        center_and_outer(third[name], region, {k: (v, -v) for k, v in scores.items()})
    color_change = {"cool_detail": 1., "warm_detail": 1.}
    change_all = channel("color_change", color_change)
    change_center = center_channel("central_color_change", color_change)
    center_and_outer(change_all, change_center,
                     {bird: (2.35, -.80), deer: (.20, .70), frog: (-.45, .20),
                      cat: (-.70, -.20), dog: (.30, -.30)})
    middle_contrast("middle_band", {"shade": .85, "ink": .35}, "y",
                    {plane: 1.12, ship: 1.22, car: .66, horse: .86, bird: .40,
                     truck: .14, frog: -.21, cat: -.26, dog: -.18},
                    {"shade": .85, "neutral_black": .35})
    middle_contrast("concentrated_contours", fine, "x",
                    {bird: 2.7, cat: 1.85, dog: 1.65, horse: .80,
                     deer: .68, frog: -.45, truck: -.55})
    middle_contrast("middle_contours", fine, "y",
                    {plane: 1.75, ship: 1.5, car: 1.15, bird: 1.10,
                     cat: .45, truck: .15, frog: -.50}, {"concentrated_contours_base": 1.})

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

    # Compare horizontal structure near the sides with its image-wide mean.
    # The mask selects the two outside columns, excluding the four corners.
    # From each selected cell only the inward neighbor contributes, so
    # the measured response is one cell in from the padding on each side.
    side_structure = {k: coeff * (left + right) for k, coeff in horizontal_terms.items()}
    side_structure["one"] = 16 * (above + below - left - right)
    border_votes = {ship: (3.0, 6.2), car: (-1.2, -3.9),
                    plane: (-1.8, -2.8), truck: (-.8, -2.2)}
    cue("lateral_horizontal", side_structure, border_votes, -16.045)
    # Each quadrant contributes three margin cells to its 4-by-4 average.
    vote(third["dominant_h"], {label: (-top * 3/16, -bottom * 3/16)
                               for label, (top, bottom) in border_votes.items()})

    # Signed vertical flanks in the upper half: a light cargo panel and a
    # dark windshield have opposite edge polarities when centrally framed.
    for label, strength in ((truck, 1.45), (car, -.85)):
        row = classes.index(label)
        flank_votes = np.array([strength, -strength], dtype=np.float32) / 2
        head[row, third["line_v+"], 0] += flank_votes
        head[row, third["line_v-"], 0] -= flank_votes

    # A bounded bonus for narrow lower strokes with vegetation nearby or
    # evidence of a contrasting body above them.
    # The same interior mask and threshold are applied to both hinges.
    leg_context = {"leaf": 1.40 * (.5 * below + .5 * sides),
                   "oriented_h": 1.10 * above, "earth": .31 * above,
                   "shade": .25 * above, "pale": .22 * above}
    vote(third["legs_against_ground"], {horse: (.25, 4.0), deer: (.10, 1.65)})
    cue("unbacked_strokes", combine((1., legs), (-1., leg_context)),
        {horse: (-.25, -4.0), deer: (-.10, -1.65)}, -.095, True)

    # Count fine texture locally only to the extent that warm/olive color is
    # present. Adding the grain plane cancels the unmatched part exactly.
    vote(third["grain"], {frog: 3.2, deer: .55})
    cue("grain_without_ground_color", {"grain": 1., "yellow": -.95,
                                      "leaf": -.55, "earth": -.27},
        {frog: -3.2, deer: -.55})

    # The interior is 36 out of 64 cells. Removing this fraction of the
    # full-field vote makes spatially uniform coloration contribute zero.
    focal_color = {"paint": 1., "earth": .25}
    color_votes = {bird: 2.65, car: 2.75, truck: 1.45, ship: -.75}
    cue("interior_color", focal_color, color_votes, interior=True)
    vote(third["vivid"], {k: -v * 36 / 64 for k, v in color_votes.items()})
    vote(third["earth"], {k: -v * .25 * 36 / 64 for k, v in color_votes.items()})

    bias = {plane: .25, car: -.08, bird: .445, cat: .29, deer: .10,
            dog: .18, frog: -.28, horse: .22, ship: -.345, truck: -.045}
    for idx, label in enumerate(classes):
        state["fc.bias"][idx] = bias[label]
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
