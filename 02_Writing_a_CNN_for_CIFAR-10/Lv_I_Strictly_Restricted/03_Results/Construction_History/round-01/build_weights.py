#!/usr/bin/env python3
"""Build the strict-blind CIFAR-10 checkpoint. Requires only NumPy.

Run beside init_zero.pt: python build_weights.py
Alternatively: python build_weights.py --init path/to/init_zero.pt --out programmed.pt

All spatial arrays below are convolution *kernel coefficients*. The builder
never imports inference.py, constructs an input, or evaluates a layer.
"""

import argparse
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
import pickle
import struct
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np


SHAPES = {
    "conv1.weight": (16, 3, 3, 3), "conv1.bias": (16,),
    "conv2.weight": (32, 16, 3, 3), "conv2.bias": (32,),
    "conv3.weight": (64, 32, 3, 3), "conv3.bias": (64,),
    "fc.weight": (10, 256), "fc.bias": (10,),
}
CLASSES = "airplane automobile bird cat deer dog frog horse ship truck".split()
F32 = np.dtype("<f4")


def basis(names):
    """Unit coefficient along each input-channel axis of a convolution."""
    return dict(zip(names, np.eye(len(names), dtype=np.float64)[:, :, None, None]))


def tap(row, col):
    kernel = np.zeros((3, 3))
    kernel[1 + row, 1 + col] = 1
    return kernel


O = tap(0, 0)
N, S, W, E = tap(-1, 0), tap(1, 0), tap(0, -1), tap(0, 1)
NW, NE, SW, SE = tap(-1, -1), tap(-1, 1), tap(1, -1), tap(1, 1)
ROW = (W + 2*O + E) / 4
COL = ROW.T
CROSS = N + S + E + W
RING = (2*CROSS + NW + NE + SW + SE) / 12
BLUR = (RING + O) / 2
# Each side of a derivative stencil has unit mass. H responds to a
# horizontal boundary, V to a vertical one.
H = (SW + 2*S + SE - NW - 2*N - NE) / 4
V = H.T
D1 = (2*SE + E + S - 2*NW - W - N) / 4
D2 = np.fliplr(D1)


def first_layer(state):
    c = basis(["R", "G", "B"])
    # Input is 2*RGB-1. These factors put luminance differences and chroma
    # back into units of full RGB range, with gray at zero luminance.
    y = .5 * (.299*c["R"] + .587*c["G"] + .114*c["B"])
    rg, gb = .5*(c["R"]-c["G"]), .5*(c["G"]-c["B"])
    filters = {}
    for name, kernel in [("l", y*O), ("rg", rg*O), ("gb", gb*O),
                         ("h", y*H), ("v", y*V), ("d1", y*D1), ("d2", y*D2)]:
        filters[name+"+"] = kernel
        filters[name+"-"] = -kernel
    filters["pit"] = y*(RING-O)
    filters["one"] = np.zeros_like(y*O)
    state["conv1.weight"][:] = np.stack(list(filters.values()))
    state["conv1.bias"][-1] = 1
    return basis(list(filters))


def second_layer(state, c):
    filters, offsets = {}, []

    def put(name, weights, bias=0.0):
        filters[name] = weights
        offsets.append(bias)

    y = c["l+"]-c["l-"]
    rg, gr, gb, bg = (c[k] for k in ["rg+", "rg-", "gb+", "gb-"])
    chroma = rg+gr+gb+bg
    ah, av = c["h+"]+c["h-"], c["v+"]+c["v-"]
    detail = (ah+av)/2
    put("light", c["l+"]*O)
    put("shade", c["l-"]*O)
    put("blue", (bg + .38*gr - .62*gb - .45*rg)*BLUR, -.012)
    put("green", (.96*gr + .36*gb - 1.02*bg - .78*rg)*BLUR, -.012)
    put("earth", (.80*rg + .38*gb - .80*bg - .58*gr)*BLUR, -.025)
    put("paint", (rg - .65*gb + .22*bg)*O, -.12)
    put("white", (y - .80*chroma - .30*detail)*BLUR, -.075)
    put("black", (-y - .55*chroma)*BLUR, -.12)

    orientations = [("h", H, av), ("v", V, ah), ("d1", D1, c["d2+"]+c["d2-"]),
                    ("d2", D2, c["d1+"]+c["d1-"])]
    for name, stencil, transverse in orientations:
        signed = c[name+"+"]-c[name+"-"]
        ridge = .72*y*stencil + .28*signed*BLUR
        for suffix, sign in [("+", 1), ("-", -1)]:
            put(name+suffix, sign*ridge-.36*transverse*BLUR, -.014)

    put("fine_h", ah*BLUR)
    put("fine_v", av*BLUR)
    put("grain", (2.20*c["pit"] + .17*detail)*BLUR, -.016)
    put("flat", -detail*BLUR, .09)
    put("spot", y*(RING-O), -.024)
    put("fleck", y*(O-RING), -.024)
    put("stripe", y*((N+S)/2-O) - .20*av*O, -.018)
    put("stem", y*((W+E)/2-O) - .20*ah*O, -.018)
    put("olive", (.68*gb+.34*gr-.66*rg-1.30*bg-.42*c["l+"])*BLUR, -.019)
    put("gold", (gb-.72*(rg+gr)-.80*bg)*BLUR, -.038)
    put("sky", (.46*y+.94*bg+.38*gr-.70*gb-.75*rg-.90*detail)*BLUR, .063)
    put("grayflat", (-.41*(c["l+"]+c["l-"])-1.12*chroma-.85*detail)*BLUR, .175)
    put("warm_grain", (1.35*c["pit"]+.37*detail+.48*rg+.14*gb-.55*gr-.68*bg)*BLUR, -.041)
    put("deep", (-y-.24*detail)*BLUR, -.045)
    put("ink", (-y - .65*chroma)*O + .82*y*RING, -.020)
    # After the next average pool this is 1 in the interior, 1/2 on
    # a straight boundary and 1/4 in a corner.
    put("support", c["one"]*CROSS, -3)
    assert len(filters) == 32
    state["conv2.weight"][:] = np.stack(list(filters.values()))
    state["conv2.bias"][:] = offsets
    return basis(list(filters))


def third_layer(state, c):
    filters, offsets, coverage = {}, [], {}

    def put(name, weights, bias=0.0, region="all"):
        # Padding of the constant channel creates a position reference.
        # At the 8x8 stage, the two gates select 6x6 and 4x4 interiors.
        # Coefficients and thresholds are folded into this convolution.
        if region == "inner":
            weights = weights + 4*c["support"]*O
            bias -= 4
        elif region == "core":
            weights = weights + 4*c["support"]*CROSS
            bias -= 16
        coverage[name] = {"all": 1, "inner": 36/64, "core": 16/64}[region]
        filters[name] = weights
        offsets.append(bias)

    y = c["light"]-c["shade"]
    eh, ev = c["h+"]+c["h-"], c["v+"]+c["v-"]
    ed1, ed2 = c["d1+"]+c["d1-"], c["d2+"]+c["d2-"]
    ed = (ed1+ed2)/2
    coarse = (eh+ev)/2
    fine = (c["fine_h"]+c["fine_v"])/2

    for key in ("blue", "green", "earth", "paint", "white", "black", "olive", "sky",
                "grayflat", "flat", "grain", "light", "shade"):
        put(key, c[key]*O)
    for key in ("blue", "green", "earth", "paint", "white", "black", "grain", "flat"):
        put("center_"+key, c[key]*O, region="core")

    # Pool parallel edges with consistent polarity along their tangent.
    for sign, opposite in [("+", "-"), ("-", "+")]:
        put("rail_h"+sign, (c["h"+sign]-.55*c["h"+opposite]-.40*ev)*ROW, -.012)
        put("rail_v"+sign, (c["v"+sign]-.55*c["v"+opposite]-.40*eh)*COL, -.012)
    for k, spine, cross in [("d1", NE+O+SW, ed2), ("d2", NW+O+SE, ed1)]:
        put("slant_"+k, ((c[k+"+"]+c[k+"-"])-.43*cross)*spine/3, -.014)

    # Competing directional energies, across two spatial scales.
    put("axis", (.52*(eh+ev)-.54*(ed1+ed2))*BLUR +
        .19*(c["stripe"]+c["stem"])*O, -.003)
    put("weave", (fine-.66*coarse+.85*c["grain"])*BLUR, -.033)
    put("ripple", ((c["fine_h"]-.90*c["fine_v"])*ROW +
                   .36*c["blue"]*O-.26*c["green"]*O), -.026)
    put("waterline", ((eh-.48*ev)*ROW + .53*c["blue"]*S +
                      .24*c["sky"]*N-.48*c["green"]*S), -.053, "inner")

    dark_band = y*((NW+2*N+NE+SW+2*S+SE)/8-ROW)
    put("dark_band", dark_band-.21*ev*ROW, -.025, "inner")
    put("bright_band", -dark_band-.21*ev*ROW, -.025, "inner")
    put("broadside", (eh-.75*ev)*ROW+.55*c["stripe"]*ROW-.34*c["grain"]*O, -.024, "core")
    put("panel", (.66*c["white"]+.31*c["flat"])*O + .60*ev*(W+E)/2 +
        .38*eh*(N+S)/2-.56*c["grain"]*O, -.095, "inner")
    put("axle", (.82*c["spot"]+.35*c["black"]+.36*c["ink"])*(W+E)/2
        - (.50*c["spot"]+.24*c["black"])*O + .34*eh*N, -.044, "inner")
    put("glass", .65*c["black"]*O+.55*y*((N+S)/2-O)+.25*eh*ROW
        -.50*(c["earth"]+c["green"])*O, -.083, "inner")
    put("chrome", (c["white"]*N+c["black"]*S)/2+.43*eh*ROW
        -.55*(c["earth"]+c["green"])*O, -.062, "inner")
    put("box", (.65*ev*(W+E)/2+.63*eh*(N+S)/2-.36*ed*BLUR
                -.34*c["grain"]*BLUR), -.035, "inner")
    put("wheel_road", .76*c["spot"]*O+.42*c["black"]*O+.65*c["grayflat"]*S
        -.45*c["green"]*S+.28*eh*N, -.075, "inner")

    # Wing and hull evidence uses the orientation or color on the two
    # sides of an object. Reversing a slant must preserve its class vote.
    put("wing", (ed1*W+ed2*E)/2 + .60*c["flat"]*(N+S)/2
        -.42*ev*ROW-.30*c["grain"]*O, -.038, "inner")
    put("wing_flip", (ed2*W+ed1*E)/2 + .60*c["flat"]*(N+S)/2
        -.42*ev*ROW-.30*c["grain"]*O, -.038, "inner")
    put("hull", .67*dark_band+.57*eh*ROW+.46*c["blue"]*S
        -.36*ev*ROW-.47*c["green"]*S, -.043, "inner")
    put("mast", .57*(ev+c["stem"])*COL + .47*eh*S
        + .37*c["sky"]*N-.36*c["green"]*O, -.065, "inner")

    put("leg", .75*c["stem"]*COL+.50*ev*COL+.63*c["green"]*S
        +.33*c["earth"]*N-.41*eh*COL, -.055, "inner")
    put("belly", .59*eh*ROW+.70*(c["green"]-c["blue"])*S
        +.57*c["earth"]*N-.37*c["green"]*N, -.059, "inner")
    put("field_subject", .74*(c["green"]+ .30*c["gold"])*(W+E+S)/3
        -.82*c["green"]*O+.59*c["earth"]*O+.27*coarse*O, -.030, "core")
    put("dapple", (.87*c["grain"]+.42*c["spot"]+.73*c["olive"]
                   -.49*c["sky"]-.34*c["white"])*BLUR, -.035)
    put("thicket", (.42*ev+.48*ed+.48*c["olive"]+.34*c["earth"]
                    -.54*c["flat"]-.30*eh)*BLUR, -.045)
    put("fur", (c["warm_grain"]+.46*c["grain"]-.48*c["green"]
                -.35*c["blue"]-.33*coarse)*BLUR, -.012)
    put("tufts", (.64*ed+.72*c["grain"]-.49*eh-.35*ev)*BLUR, -.020, "inner")
    put("eyes", (c["ink"]+.51*c["spot"])*(NW+NE)/2+.34*c["fleck"]*O
        -.34*c["ink"]*N-.27*eh*ROW, -.027, "core")
    put("muzzle", .56*c["deep"]*S+.57*y*(O-S)+.28*(c["earth"]+c["white"])*O
        -.36*c["green"]*O, -.068, "core")
    put("blaze", .65*y*(COL-(W+E)/2)+.47*c["white"]*O+.21*c["black"]*S
        -.33*c["blue"]*O, -.056, "core")
    put("face_marks", (c["stripe"]+.50*c["ink"]+.35*c["grain"]-.38*ev)*BLUR,
        -.020, "core")
    put("coat", (.80*c["earth"]+.31*c["white"]+.33*c["flat"]-.46*c["olive"]
                 -.38*c["grain"])*BLUR, -.043, "core")
    put("flecked", (.73*c["fleck"]+.76*c["spot"]+.51*c["grain"]
                    -.35*coarse)*BLUR, -.021, "core")
    put("olive_core", (c["olive"]+.42*c["grain"]-.44*c["sky"])*BLUR, -.015, "core")

    # Localized salience in relatively quiet or cool surroundings.
    put("island", .8*y*(RING-O) + .53*c["flat"]*RING+.28*ed*O
        -.33*coarse*RING, -.048, "core")
    put("island_light", .8*y*(O-RING) + .53*c["flat"]*RING+.28*ed*O
        -.33*coarse*RING, -.048, "core")
    put("perch", .55*(ed+c["stem"])*S+.52*c["flat"]*N+
        .24*(c["earth"]+c["black"])*O-.49*eh*ROW, -.035, "inner")
    put("fine_subject", ((c["grain"]+.50*fine)*O-(c["grain"]+.50*fine)*RING)
        + .33*c["flat"]*RING, -.026, "core")
    put("open_diagonal", (.73*ed-.48*eh-.35*ev)*O + .72*c["sky"]*RING
        -.44*c["grain"]*RING, -.071, "inner")
    put("cool_surround", (c["blue"]+.36*c["sky"])*(RING-O)
        + .43*c["flat"]*RING+.25*ed*O, -.032, "core")
    assert len(filters) == 64, len(filters)
    state["conv3.weight"][:] = np.stack(list(filters.values()))
    state["conv3.bias"][:] = offsets
    return list(filters), coverage


def readout(state, names, coverage):
    fc = state["fc.weight"].reshape(10, len(names), 4)
    index = {name: i for i, name in enumerate(names)}
    # Each kernel vote is for a spatial mean. Compensate for the area of
    # gated kernels and for the fact that the FC input contains four means.
    quadrants = {"all": (.25, .25, .25, .25), "top": (.5, .5, 0, 0),
                 "bottom": (0, 0, .5, .5)}

    def add(labels, region="all", part="whole", **terms):
        for label in labels.split():
            row = fc[CLASSES.index(label)]
            for name, weight in terms.items():
                # The ring excludes the central 4x4 cells. A positive
                # contrast vote means more evidence centrally than outside.
                if part == "rim":
                    pieces = [(name, 4/3), ("center_"+name, -1/3)]
                elif part == "contrast":
                    pieces = [("center_"+name, 4/3), (name, -4/3)]
                elif part == "center":
                    pieces = [("center_"+name, 1)]
                else:
                    pieces = [(name, 1)]
                for key, fraction in pieces:
                    q = np.asarray(quadrants[region])
                    row[index[key]] += (weight*fraction/coverage[key])*q

    vehicles = "airplane automobile ship truck"
    ground = "automobile truck"
    pets = "cat dog"

    # Evidence shared within broad families. Most tests combine excitatory
    # and inhibitory terms so busy scenery alone gives little shape evidence.
    add(vehicles, axis=3.4, box=1.4, chrome=.64, grayflat=.46, paint=.34,
        weave=-1.24, grain=-.55, fur=-.91, dapple=-.56, green=-.84, earth=-.57,
        **{"rail_h+": .87, "rail_h-": .87})
    add(ground, "bottom", grayflat=1.72, green=-1.1, blue=-1.4, ripple=-.75)
    add(ground, wheel_road=2.1, axle=1.35, box=1.1, wing=-.46, wing_flip=-.46)
    add(ground, part="center", paint=.70)
    add(pets, fur=1.8, eyes=1.05, grain=.73, grayflat=-.74, sky=-.91, olive=-.59)
    add(pets, part="rim", green=-.93, blue=-.84)
    add("deer horse", "bottom", green=1.18, earth=.28, blue=-.66)
    add("deer horse", field_subject=1.9, leg=1.65, dapple=.30)
    add("deer horse", part="contrast", earth=.53, green=-.48)

    # Aircraft can occupy a narrow diagonal region stretching across a
    # smooth field. Allow a runway or grass in the lower half.
    add("airplane", sky=.92, wing=1.35, wing_flip=1.35, cool_surround=1.34,
        open_diagonal=2.05, panel=-.86, hull=-.62, weave=-.77, mast=-.44)
    add("airplane", "top", blue=2.45, green=-.52)
    add("airplane", "bottom", light=.77, shade=-.64, ripple=-1.28)
    add("airplane", part="rim", flat=1.33)
    add("airplane", part="contrast", flat=-.76)

    # Reflections, windows and wheels matter most near the center and below
    # the midline. Cars get a stronger curved/slanted contour vote than trucks.
    add("automobile", glass=2.55, chrome=1.00, broadside=1.16, dark_band=.68,
        slant_d1=.80, slant_d2=.80, panel=-1.05, mast=-.75, leg=-.65)
    add("automobile", "bottom", axle=1.55, wheel_road=1.00, grayflat=.52)
    add("automobile", "top", sky=-.47)
    add("automobile", part="center", paint=1.85, black=.57)
    add("automobile", part="contrast", black=.65)

    # A compact, salient subject against a quieter surround, including a
    # perch or foliage. Compare center and ring so a uniformly busy canopy
    # does not win merely from color.
    add("bird", island=1.65, island_light=1.46, fine_subject=2.5, perch=2.0,
        cool_surround=.66, broadside=-1.18, box=-1.03, waterline=-.75)
    add("bird", part="rim", flat=2.15, green=1.13, blue=1.00)
    add("bird", part="center", paint=1.02)
    add("bird", part="contrast", grain=.90, flat=-1.35, earth=.30)
    add("bird", "bottom", light=.35, shade=-.30)

    # Fine facial markings and paired small dark spots. A low-chroma subject
    # retains its texture vote even when no warm-color filter responds.
    add("cat", face_marks=2.10, tufts=1.45, eyes=1.63, flecked=.99, weave=.94,
        muzzle=-.66, thicket=-1.04, grayflat=.30, leg=-.64)
    add("cat", part="center", earth=-.42, green=-.56)
    add("cat", "top", shade=.32, sky=-.22)

    # Understory gives a mixture of slanted stalks and mottling. A deer
    # can blend into those colors without a strong outline.
    add("deer", thicket=2.28, olive=.83, leg=.63, belly=.65, fur=.34,
        open_diagonal=-1.04, grayflat=-.99, sky=-.50, flecked=-.35)
    add("deer", part="rim", green=1.55, earth=.75)
    add("deer", part="contrast", green=-.38)
    add("deer", "top", green=.57, shade=.31)

    # A broad coat region can be warm, white or both. Lower-center contrast
    # supplies muzzle evidence and tolerates a solid dark coat.
    add("dog", muzzle=2.10, blaze=1.27, coat=1.13, fur=.48, eyes=.55,
        thicket=-.73, axis=-1.03, panel=-.76, face_marks=-.52)
    add("dog", part="center", earth=.73, white=.40)
    add("dog", part="contrast", earth=.60, white=.49)

    # Give green or olive foreground more weight than a green frame.
    # Local mottling and low illumination supply a second route for brown frogs.
    add("frog", dapple=2.50, olive_core=1.83, flecked=1.24, weave=.63,
        sky=-1.36, grayflat=-.97, leg=-1.08, box=-1.18, white=-.66)
    add("frog", part="center", green=1.31)
    add("frog", part="contrast", green=.79)
    add("frog", shade=.82, light=-.55, thicket=.35)

    # A larger contrasting body above grass, a horizontal belly contour
    # and upright legs. Sky in the upper field can coexist with a dark coat.
    add("horse", belly=2.10, leg=1.32, field_subject=.64, thicket=-.86, eyes=-.79,
        broadside=.60, coat=.44, waterline=-.74, olive_core=-.77)
    add("horse", "top", sky=.65, light=.36)
    add("horse", "bottom", green=.82, **{"rail_v+": .64, "rail_v-": .64})
    add("horse", part="contrast", black=.54, earth=.50)

    # Favor a blue, horizontally structured lower field below a hull or
    # superstructure. A pale top and darker bottom also work in gray scenes.
    add("ship", hull=2.0, waterline=2.02, mast=1.12, broadside=.94,
        dark_band=.44, bright_band=.44, leg=-.86, axle=-.86)
    add("ship", "top", sky=.68, light=.63, blue=-.40)
    add("ship", "bottom", blue=2.78, ripple=2.35, shade=.58, green=-1.13, light=-.34)

    # Tall straight boundaries and pale or painted panels above a dark
    # undercarriage distinguish a truck from a low body with curved glass.
    add("truck", panel=2.53, box=1.80, wheel_road=.62, broadside=.60,
        slant_d1=-.45, slant_d2=-.45, chrome=.69, **{"rail_v+": 1.06, "rail_v-": 1.06})
    add("truck", "top", sky=.57, light=.25, panel=.65)
    add("truck", "bottom", axle=.76)
    add("truck", part="center", paint=.81, white=.75)
    add("truck", part="contrast", white=.56)

    # Hand-set intercepts balance broad positive-only detectors against the
    # more selective conjunctions. Equal intercepts would favor the former.
    state["fc.bias"][:] = [-.25, -.20, -.24, -.13, -.24,
                           -.12, -.14, -.21, -.23, -.28]


# The input is a PyTorch ZIP checkpoint. Reuse its state dictionary metadata
# verbatim and change the float32 storages. This also works offline on hosts
# which have NumPy but do not have the PyTorch runtime.
class StateMetadata(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("torch", "FloatStorage"):
            return "float32"
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return tensor_layout
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        raise ValueError(f"Unexpected metadata type: {module}.{name}")

    def persistent_load(self, storage):
        kind, dtype, key, device, count = storage
        if (kind, dtype, device) != ("storage", "float32", "cpu"):
            raise ValueError("Expected CPU float32 storage")
        return key, count


def tensor_layout(storage, offset, shape, stride, requires_grad, hooks):
    key, count = storage
    expected_stride = 1
    for size, step in reversed(list(zip(shape, stride))):
        if step != expected_stride:
            raise ValueError("Expected contiguous weights")
        expected_stride *= size
    if offset != 0 or count != expected_stride or requires_grad or hooks:
        raise ValueError("Unexpected tensor metadata")
    return key, tuple(shape)


def read_checkpoint(path):
    with ZipFile(path) as archive:
        meta, = [n for n in archive.namelist() if n.endswith("/data.pkl")]
        root = meta[:-len("data.pkl")]
        if archive.read(root+"byteorder") != b"little":
            raise ValueError("Expected a little-endian checkpoint")
        metadata = StateMetadata(BytesIO(archive.read(meta))).load()
        if set(metadata) != set(SHAPES):
            raise ValueError("Wrong state dictionary keys")
        arrays, paths = {}, {}
        for name, (key, shape) in metadata.items():
            if shape != SHAPES[name]:
                raise ValueError(f"Wrong shape for {name}: {shape}")
            entry = root+"data/"+key
            if entry in paths:
                raise ValueError("Expected independent parameter storages")
            arrays[name] = np.frombuffer(archive.read(entry), dtype=F32).reshape(shape).copy()
            paths[entry] = name
    return arrays, paths


def write_checkpoint(source, destination, arrays, paths):
    with ZipFile(source) as template, ZipFile(destination, "w", compression=ZIP_STORED) as out:
        for entry in template.namelist():
            if entry.endswith("/.data/serialization_id"):
                continue  # optional writer-specific ID belonged to the zero storages
            payload = arrays[paths[entry]].tobytes() if entry in paths else template.read(entry)
            name = "programmed/"+entry.split("/", 1)[1]
            record = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            if entry in paths:
                # Align raw tensor storage offsets as in a torch.save archive.
                base = out.fp.tell() + 30 + len(name.encode("ascii")) + 4
                padding = (-base) % 64
                record.extra = struct.pack("<HH", 0x4246, padding) + bytes(padding)
            out.writestr(record, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, default=Path("init_zero.pt"))
    parser.add_argument("--out", type=Path, default=Path("programmed.pt"))
    args = parser.parse_args()
    if args.init.resolve() == args.out.resolve():
        parser.error("--init and --out must refer to different files")
    state, paths = read_checkpoint(args.init)
    if any(np.count_nonzero(v) for v in state.values()):
        raise ValueError("Expected an all-zero initialization")

    first = first_layer(state)
    second = second_layer(state, first)
    names, coverage = third_layer(state, second)
    readout(state, names, coverage)
    for key, array in state.items():
        if array.shape != SHAPES[key] or array.dtype != F32 or not np.isfinite(array).all():
            raise ValueError(f"Invalid parameter: {key}")
    write_checkpoint(args.init, args.out, state, paths)

    restored, _ = read_checkpoint(args.out)
    if not all(np.array_equal(restored[k], v) for k, v in state.items()):
        raise ValueError("Checkpoint failed the tensor round-trip check")
    # When PyTorch is installed, additionally use the evaluator's native loader.
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
    else:
        native = torch.load(args.out, map_location="cpu", weights_only=True)
        if native.keys() != state.keys() or not all(
            native[k].dtype == torch.float32 and np.array_equal(native[k].numpy(), v)
            for k, v in state.items()
        ):
            raise ValueError("Native PyTorch load did not preserve the state dictionary")


if __name__ == "__main__":
    main()
