"""Build the supplied CIFAR-10 CNN state_dict offline.

Run: python build_weights.py
Requires NumPy. The only input is init_zero.pt. All image-dependent computation
is deferred to the evaluator. The arrays below are filter and readout weights.
"""

import argparse
import io
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np


SHAPES = {
    "conv1.weight": (16, 3, 3, 3), "conv1.bias": (16,),
    "conv2.weight": (32, 16, 3, 3), "conv2.bias": (32,),
    "conv3.weight": (64, 32, 3, 3), "conv3.bias": (64,),
    "fc.weight": (10, 256), "fc.bias": (10,),
}
# Spatial kernels use PyTorch cross-correlation order (row, column).
P = np.zeros((3, 3))
P[1, 1] = 1
BOX = np.full((3, 3), 1 / 9)
BLUR = np.outer([1, 2, 1], [1, 2, 1]) / 16
ROW = np.zeros((3, 3))
ROW[1] = [0.25, 0.5, 0.25]
COL = ROW.T
SLASH = np.fliplr(np.diag([0.25, 0.5, 0.25]))
BACK = np.diag([0.25, 0.5, 0.25])
UP, DOWN = np.roll(ROW, -1, axis=0), np.roll(ROW, 1, axis=0)
LEFT, RIGHT = np.roll(COL, -1, axis=1), np.roll(COL, 1, axis=1)
SOBEL_X = (RIGHT - LEFT)
SOBEL_Y = SOBEL_X.T
SOBEL_D = np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]]) / 4


class Filters:
    """Write spatial coefficients into named input and output channels."""

    def __init__(self, state, layer, inputs):
        self.w = state[layer + ".weight"]
        self.b = state[layer + ".bias"]
        self.inputs = tuple(inputs)
        self.names = []

    def add(self, name, bias=0, terms=()):
        if name in self.names:
            raise ValueError(name)
        i = len(self.names)
        self.names.append(name)
        self.b[i] = bias
        for source, kernel in terms:
            if np.ndim(kernel) == 0:
                kernel = float(kernel) * P
            self.w[i, self.inputs.index(source)] += kernel
        return name


def first_stage(state):
    f = Filters(state, "conv1", ("r", "g", "b"))
    rgb = f.inputs
    luma = np.array([0.299, 0.587, 0.114])

    def add(name, color, kernel=P, bias=0):
        # Input is 2 * RGB - 1. Filters are specified in unit RGB coordinates.
        f.add(name, bias, [(c, k * 0.5 * kernel) for c, k in zip(rgb, color)])

    add("y", luma, bias=0.5)
    for name, axis in (("rg", np.array([1., -1., 0.])),
                       ("by", np.array([-0.55, -0.45, 1.]))):
        add(name + "+", axis)
        add(name + "-", -axis)
    for name, kernel in (("x", SOBEL_X), ("y", SOBEL_Y),
                         ("d", SOBEL_D), ("a", np.fliplr(SOBEL_D))):
        add(name + "+", luma, kernel)
        add(name + "-", luma, -kernel)
    center_surround = (P - BLUR) / 0.75
    add("spot+", luma, center_surround)
    add("spot-", luma, -center_surround)
    add("iy", -luma, bias=0.5)
    return f.names


def second_stage(state, names):
    f = Filters(state, "conv2", names)

    def energy(axis, kernel):
        return [(axis + "+", kernel), (axis + "-", kernel)]

    def contrast(kernel):
        # y - iy is centered at mid-gray even across zero-padded boundaries.
        return [("y", 0.5 * kernel), ("iy", -0.5 * kernel)]

    def chroma(rg, by):
        return [("rg+", rg), ("rg-", -rg), ("by+", by), ("by-", -by)]

    f.add("lum", 0, [("y", 1)])
    f.add("ink", -1.80, [("iy", 2.90)])       # below about 0.38
    f.add("light", -1.60, [("y", 2.50)])      # above 0.64
    f.add("cool", -0.055, chroma(-0.62, 3.45))
    f.add("leaf", -0.040, chroma(-3.85, -0.83))
    f.add("ochre", -0.045, [("by-", 2.85), ("by+", -2.0),
                            ("rg+", -0.85), ("rg-", -1.20)])
    f.add("rust", -0.065, [("rg+", 2.50), ("rg-", -1.50),
                           ("by-", 0.55), ("by+", -1.45)])
    f.add("paint", -0.36, chroma(4.5, 0.60))
    f.add("gray", 0.72, [(s, -3.1) for s in ("rg+", "rg-", "by+", "by-")])
    f.add("open", 0.71, energy("x", -2.35 * BLUR) + energy("y", -2.35 * BLUR)
          + energy("spot", -1.10 * BLUR))

    for name, axis, kernel in (("h", "y", ROW), ("v", "x", COL),
                               ("slash", "a", SLASH), ("back", "d", BACK)):
        f.add(name, 0, energy(axis, 2.60 * kernel))
    f.add("fine", 0, energy("spot", 7.2 * BLUR))
    f.add("busy", -0.25, energy("x", 2.15 * BLUR) + energy("y", 2.15 * BLUR)
          + energy("spot", 1.5 * BLUR))

    for name, kernel in (("right_light", SOBEL_X), ("left_light", -SOBEL_X),
                         ("down_light", SOBEL_Y), ("up_light", -SOBEL_Y)):
        f.add(name, -0.035, contrast(2.75 * kernel))
    for name, kernel in (("dark_row", (UP + DOWN) / 2 - ROW),
                         ("dark_col", (LEFT + RIGHT) / 2 - COL)):
        f.add(name, -0.035, contrast(3.15 * kernel))
        f.add(name.replace("dark", "white"), -0.035, contrast(-3.15 * kernel))

    for name, axis, against, kernel in (
        ("hrule", "y", "x", ROW), ("vrule", "x", "y", COL),
        ("srule", "a", "d", SLASH), ("brule", "d", "a", BACK),
    ):
        f.add(name, -0.055, energy(axis, 3.70 * kernel)
              + energy(against, -2.05 * kernel))
    f.add("cream", -1.15, [("y", 1.80), ("by-", 1.05), ("by+", -2.25),
                            ("rg+", -1.0), ("rg-", -1.35)])
    f.add("umber", -0.66, [("iy", 1.08), ("rg+", 1.12), ("by-", 0.65),
                            ("rg-", -0.68), ("by+", -1.50)])
    f.add("grass", -0.28, chroma(-4.55, -1.35))
    f.add("one", 1)
    return f.names


# Each tuple of ten numbers below gives votes in the official class order:
# airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.
class Readout:
    def __init__(self, state, names):
        self.filters = Filters(state, "conv3", names)
        self.w = state["fc.weight"].reshape(10, 64, 2, 2)
        self.b = state["fc.bias"]

    def feature(self, name, terms, bias=0, interior=False):
        if interior:
            # The constant channel marks valid cells. A missing diagonal
            # neighbor suppresses the outermost row or column before pooling.
            corners = np.array([[1., 0., 1.], [0., 0., 0.], [1., 0., 1.]])
            terms = list(terms) + [("one", 16 * corners)]
            bias -= 64
        self.filters.add(name, bias, terms)
        return len(self.filters.names) - 1

    def mean(self, channel, weights, origin=0):
        w = np.asarray(weights)
        self.w[:, channel] += w[:, None, None] / 4
        self.b -= origin * w

    def vertical(self, channel, weights):
        # Signed top-half mean minus bottom-half mean.
        w = np.asarray(weights) / 2
        self.w[:, channel, 0, :] += w[:, None]
        self.w[:, channel, 1, :] -= w[:, None]

    def focus(self, inner, whole, weights):
        # On the 8x8 lattice the interior has 36 cells and the rim has 28.
        # This implements mean(interior) - mean(rim) exactly.
        w = np.asarray(weights)
        self.mean(inner, w * (64 / 36 + 64 / 28))
        self.mean(whole, -w * (64 / 28))


def final_stages(state, inputs):
    r = Readout(state, inputs)
    raw = {}

    def basic(name, origin, weights, vertical=None):
        idx = r.feature(name, [(name, 1)])
        raw[name] = idx
        r.mean(idx, weights, origin)
        if vertical is not None:
            r.vertical(idx, vertical)

    # Spatial color and material. The offsets are fixed design pivots in the
    # units of each detector; no example measurements enter this construction.
    basic("cool", .10, (2.30,.12,.32,-.65,-1.35,-.55,-1.55,-.90,2.18,.32),
          (.28,.20,-.05,-.10,.14,.04,-.04,.33,-1.10,.55))
    basic("leaf", .09, (-.70,-.42,1.05,-1.00,2.05,.16,1.62,1.12,-1.0,-.40),
          (-.18,.15,-.28,.02,-.32,-.22,.14,-.65,-.15,.22))
    basic("ochre", .22, (-1.25,-.78,.36,1.05,1.00,.76,1.22,.54,-1.32,-.66),
          (0,.08,-.10,.10,-.08,.05,.06,.10,.04,-.03))
    basic("rust", .14, (-.43,.26,-.12,.28,-.08,.18,.01,.94,-.55,.25))
    basic("paint", .025, (.12,1.7,.20,-.23,-.70,-.26,-.45,-.38,-.05,1.54))
    basic("gray", .30, (.58,.58,-.10,.00,-.54,-.20,-.38,-.15,.76,.60),
          (-.08,-.25,-.04,.07,.12,-.03,.03,.13,.10,.08))
    basic("ink", .15, (-.74,.49,-.16,.25,-.10,.28,.53,.20,-.42,.17),
          (-.10,-.98,-.17,.14,.0,.02,.16,-.18,-.33,-.51))
    basic("light", .15, (.92,.15,.20,-.15,-.40,.44,-1.10,.08,.70,.50),
          (-.22,.03,-.14,-.12,.23,-.06,-.04,.40,.62,.37))
    basic("lum", .49, (.70,.06,.14,-.06,-.18,-.06,-.80,.10,.54,.22),
          (-.42,.09,-.12,-.04,.12,.02,.02,.26,.72,.30))
    basic("open", .34, (1.20,.06,.86,-.37,-.12,-.10,-1.28,-.05,.85,-.18),
          (-.03,.04,-.02,.01,.16,.0,.03,.08,-.12,.12))
    basic("fine", .18, (-1.15,-.25,-.16,1.18,.43,.53,1.48,.04,-.65,-.14))
    basic("hrule", .15, (.21,1.55,-.80,-.32,-.65,-.62,-.47,.20,1.69,1.36),
          (-.05,-.50,-.06,.0,.02,.0,.03,.04,-.38,.05))
    basic("vrule", .15, (-.54,.16,.03,.02,.30,-.25,-.37,.49,-.43,1.36),
          (-.05,-.30,.0,.02,-.30,.01,.03,-.49,.18,.45))
    diag = r.feature("oblique", [("srule", .50), ("brule", .50)])
    r.mean(diag, (.54,-.81,.81,.33,.32,.32,.18,.13,-.52,-1.30), .15)
    basic("cream", .12, (.10,-.15,.27,.53,.04,.88,-.70,.17,-.18,.12))
    basic("umber", .13, (-.76,-.42,.15,.56,.50,.62,1.01,.68,-.85,-.35))
    basic("grass", .05, (-.35,-.16,.18,-.57,.30,.06,.30,1.02,-.44,-.32),
          (-.10,.14,-.03,0,-.20,-.09,.10,-.62,.04,.10))

    # Contrast between the central subject and the narrow background rim.
    for name, votes in (
        ("cool", (-.73,.49,-.50,.08,-.10,.02,.01,-.10,-1.03,.35)),
        ("leaf", (-.04,.12,-.63,.23,-.86,-.45,1.05,-.76,-.04,.07)),
        ("ochre", (-.05,-.52,.25,.58,.20,.35,.14,.34,-.05,-.22)),
        ("rust", (.06,.44,.18,.17,.09,.17,-.13,.75,-.31,.37)),
        ("ink", (.20,.80,.57,-.27,.21,.21,-.20,.55,.34,.20)),
        ("light", (-.14,.28,-.40,.11,-.05,.66,-.31,-.18,-.04,.40)),
        ("open", (-.65,-.29,-1.12,-.06,-.02,-.32,.23,-.10,-.25,-.14)),
        ("fine", (.03,-.14,.48,.58,-.25,.30,-.14,-.26,-.12,-.04)),
        ("gray", (.17,-.05,-.23,.04,-.07,.05,-.11,-.31,.15,.35)),
        ("hrule", (.18,.72,-.25,-.24,-.15,-.24,-.21,.20,.52,.42)),
        ("vrule", (-.22,.10,.15,-.02,.02,.04,-.23,.07,-.17,.64)),
    ):
        inner = r.feature("inner_" + name, [(name, 1)], interior=True)
        r.focus(inner, raw[name], votes)

    def cue(name, terms, bias, origin, votes, vertical=None, inner=False):
        idx = r.feature(name, terms, bias, interior=inner)
        r.mean(idx, votes, origin)
        if vertical is not None:
            r.vertical(idx, vertical)
        return idx

    # Blue sky and water, pale overcast sky, paved ground and glossy paint.
    cue("clear_blue", [("cool", .95), ("open", .82), ("fine", -.55)],
        -.41,.095,(1.95,-.36,.53,-.30,-.33,-.29,-.45,-.21,1.12,-.12),
        (.30,.10,-.18,0,.18,.04,-.05,.33,-1.10,.38))
    cue("open_pale", [("light", .88), ("gray", .44), ("open", .65),
                      ("fine", -.45)], -.58,.074,
        (1.03,-.16,.33,-.24,-.15,.23,-.47,-.02,.60,.31),
        (-.32,.05,-.04,-.08,.18,-.03,0,.12,.57,.18))
    cue("waterlines", [("cool", .85*BLUR), ("hrule", .85*ROW),
                       ("vrule", -.40*ROW), ("open", .29*DOWN)],
        -.27,.057,(.07,-.24,-.18,-.20,-.22,-.22,-.28,-.22,2.63,-.14),
        (.12,0,0,0,0,0,0,0,-1.35,.03))
    cue("road", [("gray", .82), ("open", .73), ("leaf", -.57),
                 ("cool", -.54), ("light", -.32), ("ochre", -.52)],
        -.52,.061,(-.08,.98,-.18,-.10,-.40,-.18,-.37,-.19,.10,.86),
        (.02,-1.00,.06,0,.09,0,0,.06,-.05,-.80))
    cue("gloss", [("white_row", 1.06), ("ink", .59*DOWN),
                  ("light", .37*UP), ("fine", -.46), ("leaf", -.48)],
        -.26,.059,(-.03,2.10,-.40,-.03,-.27,.17,-.29,.02,.39,1.05),
        (.03,-.34,0,0,0,0,0,-.05,-.12,-.10))
    cue("metal_color", [("paint", 1), ("cool", .32), ("hrule", .62*ROW),
                        ("ink", .44*DOWN), ("fine", -.32)], -.36,.040,
        (.05,1.60,.05,-.22,-.23,-.24,-.29,-.13,-.07,1.18))

    # Long contours and shape fragments. Directional maps retain polarity,
    # allowing a dark stripe to require opposite transitions on its two sides.
    cue("beam", [("hrule", 1.04*ROW), ("h", .50*ROW),
                 ("v", -.60*ROW), ("fine", -.26*ROW)],
        -.16,.068,(.35,1.33,-.66,-.63,-.40,-.52,-.64,.41,1.83,1.21),
        (.03,-.55,0,.02,.02,.02,0,-.06,-.45,.12))
    cue("pillar", [("vrule", 1.04*COL), ("v", .50*COL),
                   ("h", -.60*COL), ("fine", -.26*COL)],
        -.16,.066,(-.51,-.03,-.03,-.22,.38,-.29,-.44,.70,-.29,1.50),
        (0,-.10,0,0,-.43,0,0,-.60,.13,.49))
    for label, s, other, axis in (("lean_l", "srule", "brule", SLASH),
                                  ("lean_r", "brule", "srule", BACK)):
        cue(label, [(s, 1.23*axis), (other, -.45*axis), ("fine", -.27*axis)],
            -.14,.051,(.63,-.26,.65,.16,.15,.10,-.12,.08,-.26,-.49))
    cue("belt", [("up_light", .87*UP), ("down_light", .87*DOWN),
                 ("dark_row", .82*ROW), ("vrule", -.43*ROW)],
        -.26,.075,(.16,1.70,-.28,-.30,-.17,-.32,-.30,.26,1.32,1.03),
        (-.03,-.85,0,0,0,0,0,-.10,-.40,-.37))
    cue("hull", [("ink", .65*ROW), ("cool", .83*DOWN), ("open", .36*DOWN),
                 ("hrule", .60*ROW), ("vrule", -.40*ROW), ("leaf", -.70*DOWN)],
        -.43,.054,(.05,.07,-.25,-.22,-.16,-.22,-.27,-.08,2.75,.01),
        (0,-.01,0,0,0,0,0,0,-.79,.02))
    cue("wing", [("brule", .58*BACK), ("srule", .58*SLASH),
                 ("open", .55*(UP+DOWN)), ("cool", .43*BLUR),
                 ("fine", -.53), ("vrule", -.39)],
        -.53,.058,(1.93,-.32,.71,-.19,-.17,-.12,-.32,-.08,.14,-.47))
    cue("axle", [("ink", 1.20), ("lum", .47*(LEFT+RIGHT)/2 + .52*DOWN-.99*P),
                 ("dark_col", .53), ("hrule", .32*UP), ("fine", -.25)],
        -.27,.075,(-.36,1.86,-.17,-.20,-.12,.03,-.23,.30,-.19,1.10),
        (-.06,-1.15,.03,0,0,0,0,-.28,0,-.76), inner=True)
    cue("box_side", [("gray", .54), ("open", .64), ("light", .24),
                     ("vrule", .49*(LEFT+RIGHT)), ("hrule", .34*UP),
                     ("ochre", -.44), ("fine", -.42)],
        -.62,.060,(-.13,.31,-.22,-.30,-.14,-.16,-.31,-.11,.31,2.05),
        (.04,-.22,0,0,0,0,0,0,.06,.63))
    cue("windscreen", [("gray", .38), ("cool", .49), ("open", .44),
                       ("white_row", .65*DOWN), ("ink", .42*UP),
                       ("srule", .34*LEFT), ("brule", .34*RIGHT),
                       ("fine", -.38)], -.50,.051,
        (.04,1.56,-.20,-.17,-.25,-.17,-.31,-.14,.13,.82), inner=True)

    # Natural surfaces, foreground/background contrast and animal parts.
    cue("rough_earth", [("ochre", .95), ("fine", 1.18), ("busy", .50*BLUR),
                        ("open", -.52), ("light", -.40)], -.34,.10,
        (-.45,-.55,.02,.39,.53,.18,1.76,-.01,-.51,-.41))
    cue("moss", [("leaf", 1.03), ("umber", .80), ("fine", .74*BLUR),
                 ("open", -.44), ("light", -.30)], -.33,.072,
        (-.40,-.55,.12,-.11,.55,.02,1.86,.01,-.37,-.44))
    cue("grassland", [("leaf", .88), ("ochre", .47), ("lum", .63),
                      ("fine", -.28), ("ink", -.38)], -.48,.093,
        (-.30,-.37,.21,-.47,1.02,.07,.04,1.17,-.30,-.29),
        (0,.02,-.07,0,-.55,-.13,.14,-.82,.03,.04))
    cue("coat_grass", [("umber", .84), ("rust", .42),
                       ("leaf", .75*DOWN+.22*(LEFT+RIGHT)), ("hrule", .26*UP),
                       ("fine", -.40), ("cool", -.38)], -.29,.087,
        (-.30,-.36,.08,-.29,1.14,.19,.08,1.70,-.44,-.31), inner=True)
    cue("leg", [("dark_col", .99*COL), ("vrule", .74*COL),
                ("umber", .43*UP), ("leaf", .40*(LEFT+RIGHT)/2),
                ("hrule", -.39*COL), ("fine", -.44)], -.27,.054,
        (-.28,.04,-.10,-.10,1.23,-.03,-.40,1.59,-.33,.31),
        (0,0,0,0,-.83,0,0,-1.12,0,.14))
    cue("warm_hide", [("umber", .96), ("rust", .55), ("open", .72),
                      ("fine", -.51), ("cool", -.47)], -.40,.067,
        (-.24,-.24,.25,.35,.68,.51,-.18,1.12,-.31,-.17), inner=True)
    cue("fur", [("fine", 1.35), ("cream", .50), ("ochre", .40),
                ("hrule", -.38), ("vrule", -.38), ("cool", -.38)],
        -.22,.093,(-.44,-.46,.19,1.62,.16,.93,.52,-.26,-.48,-.42), inner=True)
    cue("pale_patch", [("cream", .95), ("light", .50), ("ink", .59*BLUR),
                       ("cool", -.46), ("hrule", -.38), ("vrule", -.20)],
        -.29,.078,(-.24,-.15,.18,.65,-.21,1.60,-.58,.04,-.22,-.14), inner=True)
    cue("muzzle", [("ink", .94), ("cream", .56*(LEFT+RIGHT)),
                   ("umber", .34*UP), ("dark_col", .38),
                   ("leaf", -.38), ("hrule", -.26)], -.33,.058,
        (-.23,-.11,.08,.60,-.14,1.41,-.25,-.12,-.24,-.11), inner=True)
    cue("whisker_texture", [("fine", .91), ("dark_row", .42),
                            ("white_row", .42), ("ochre", .45),
                            ("leaf", -.67), ("cool", -.55), ("open", -.17)],
        -.24,.082,(-.18,-.20,.12,1.24,.03,.48,.42,-.20,-.21,-.14), inner=True)
    cue("perched", [("open", .56*(LEFT+RIGHT)), ("busy", .73),
                    ("srule", .41), ("brule", .41), ("vrule", -.31),
                    ("fine", -.20)], -.53,.067,
        (.41,-.35,1.65,.10,.04,.19,-.14,-.13,-.20,-.46), inner=True)
    cue("forest", [("leaf", .65*BLUR), ("ochre", .51*BLUR),
                   ("vrule", .48*COL), ("busy", .53), ("light", -.32),
                   ("cool", -.53)], -.29,.096,
        (-.42,-.31,.33,-.08,1.02,-.10,.63,.16,-.38,-.25))
    cue("dapple", [("busy", .79), ("fine", .97), ("ink", .48),
                   ("hrule", -.56), ("vrule", -.56), ("light", -.26)],
        -.21,.073,(-.53,-.42,.04,.45,.35,.24,1.28,-.20,-.50,-.49))
    cue("colored_plumage", [("paint", .84), ("cool", .58), ("leaf", .45*BLUR),
                            ("open", .55*(LEFT+RIGHT)/2), ("hrule", -.64),
                            ("vrule", -.42)], -.45,.025,
        (.19,.04,1.73,-.18,-.15,-.16,-.09,-.14,-.14,-.04), inner=True)

    # The remaining channels read the middle two eighths versus the extreme
    # top/bottom eighths. Moving one row inward on each half and subtracting
    # its original sum cancels all intervening rows exactly.
    for source, votes in (
        ("ink", (.49,.94,.62,-.13,.23,.16,-.23,.62,.73,.38)),
        ("open", (-.47,-.46,-.94,-.12,-.04,-.26,.24,-.21,-.54,-.33)),
        ("hrule", (.27,1.02,-.30,-.12,-.14,-.21,-.17,.47,.93,.55)),
    ):
        idx_down = r.feature(source + "_from_below", [(source, np.roll(P, 1, 0))])
        idx_up = r.feature(source + "_from_above", [(source, np.roll(P, -1, 0))])
        votes = np.asarray(votes)
        r.w[:, idx_down, 0, :] += votes[:, None]
        r.w[:, idx_up, 1, :] += votes[:, None]
        r.mean(raw[source], -4 * votes)

    assert len(r.filters.names) == 64, r.filters.names


# Each storage in the supplied PyTorch ZIP already has its canonical key,
# dtype, shape and stride in data.pkl. Reusing that metadata permits an
# offline NumPy-only build, including on machines without PyTorch.
FLOAT_STORAGE = object()


def tensor_metadata(storage, offset, shape, strides, requires_grad, hooks):
    count, key = storage
    shape, strides = tuple(shape), tuple(strides)
    contiguous = tuple(int(np.prod(shape[i+1:], dtype=np.int64)) for i in range(len(shape)))
    if offset != 0 or count != int(np.prod(shape)) or strides != contiguous:
        raise ValueError("Expected a complete contiguous storage for each parameter")
    return key, shape


class MetadataReader(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {("torch", "FloatStorage"): FLOAT_STORAGE,
                   ("torch._utils", "_rebuild_tensor_v2"): tensor_metadata,
                   ("collections", "OrderedDict"): OrderedDict}
        if (module, name) not in allowed:
            raise ValueError(f"Unexpected checkpoint metadata: {module}.{name}")
        return allowed[module, name]

    def persistent_load(self, record):
        kind, dtype, key, location, count = record
        if kind != "storage" or dtype is not FLOAT_STORAGE or location != "cpu":
            raise ValueError("Expected a CPU float32 storage")
        return count, key


def read_checkpoint(path):
    with zipfile.ZipFile(path) as z:
        pkl, = (n for n in z.namelist() if n.endswith("/data.pkl"))
        prefix = pkl[:-len("data.pkl")]
        metadata = z.read(pkl)
        desc = MetadataReader(io.BytesIO(metadata)).load()
        if {n: s for n, (_, s) in desc.items()} != SHAPES:
            raise ValueError("Unexpected keys or tensor shapes")
        if len({key for key, _ in desc.values()}) != len(SHAPES):
            raise ValueError("Expected eight independent storages")
        if z.read(prefix + "byteorder") != b"little":
            raise ValueError("Expected the supplied little-endian checkpoint")
        state = {
            n: np.frombuffer(z.read(prefix + "data/" + k), dtype="<f4").reshape(s).copy()
            for n, (k, s) in desc.items()
        }
        version = z.read(prefix + "version")
    return state, desc, metadata, version


def save_checkpoint(path, state, desc, metadata, version):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        def put(name, content):
            z.writestr(zipfile.ZipInfo("programmed/" + name), content)
        put("data.pkl", metadata)
        put("byteorder", b"little")
        for name, (key, _) in desc.items():
            put("data/" + key, state[name].astype("<f4", copy=False).tobytes())
        put("version", version)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, default=Path("init_zero.pt"))
    parser.add_argument("--out", type=Path, default=Path("programmed.pt"))
    args = parser.parse_args()
    if args.init.resolve() == args.out.resolve():
        parser.error("--out must be a separate file")
    state, desc, metadata, version = read_checkpoint(args.init)
    if any(np.any(v) for v in state.values()):
        raise ValueError("Expected the all-zero initializer")
    first = first_stage(state)
    second = second_stage(state, first)
    assert len(first) == 16 and len(second) == 32
    final_stages(state, second)
    for n, v in state.items():
        if v.shape != SHAPES[n] or v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError(f"Invalid parameter tensor: {n}")
    save_checkpoint(args.out, state, desc, metadata, version)
    restored, *_ = read_checkpoint(args.out)
    if not all(np.array_equal(state[n], restored[n]) for n in state):
        raise RuntimeError("Checkpoint round trip changed tensor values")


if __name__ == "__main__":
    main()
