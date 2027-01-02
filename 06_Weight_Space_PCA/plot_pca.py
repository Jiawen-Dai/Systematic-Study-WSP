"""Reproduce Figure 8 with the checkpoints in the adjacent experiment folders.

    python -m pip install -r requirements.txt
    python plot_pca.py

Use --output PATH.pdf to select another destination. TeX Live's utmr8a
font is used when installed. The built-in Times-Roman face is the fallback.
"""

import argparse
from pathlib import Path
from shutil import which
from subprocess import check_output, CalledProcessError

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen.canvas import Canvas

from compute_pca import MATCH, compute

# Orthographic view. X points right, Y points up, Z points toward the viewer.
R = np.array([[1.0, 0.0, -1.0], [-1.0, 2.0, -1.0], [1.0, 1.0, 1.0]])
R /= np.linalg.norm(R, axis=1, keepdims=True)
WIDTH, KEY = 6.75 * 72, 85.0
GUTTER = 11.0
PITCH = (WIDTH - KEY) / 3
CELL = PITCH - GUTTER
S = CELL / 149.0
HEIGHT = 144.0 * S
HEAD = 20.0
PAGE = HEAD + 3 * (HEIGHT + GUTTER)
TEXT = "#000000"
COLS = (("Lv. IV", "#A53E71"), ("Lv. V", "#A91F38"), ("BP", TEXT))
ROWS = (
    ("CIFAR-10 CNN", "Conv3 kernels"),
    ("CIFAR-10 ViT", "Block 3 attention"),
    ("WikiText-103 LM", "Block 3 attention"),
)
PT = 72.0 / 72.27
CNN = ("#4B8CFF", "#F68737")
ATTN = ("#159EAD", "#3458B5", "#794BB5", "#B43F82")
ALPHA = 0.60
DEFAULT_PDF = Path(__file__).with_name("weight_pca_layer3.pdf")

# Pair adjustments in 1/1000 em for the labels in the paper.
KERN = {
    "v.": -76,
    "FA": -71,
    "R-": -52,
    "10": -54,
    "nv": -30,
    "ke": -19,
    "rn": 22,
    "th": 10,
    "Vi": -20,
    "iT": -28,
    "ck": -19,
    "ry": 22,
    "Ke": -19,
    "ey": -30,
    "Va": -88,
    "Wi": -13,
    "Te": -86,
    "ex": -35,
}


def paper_font():
    if which("kpsewhich"):
        try:
            afm, pfb = (
                check_output(["kpsewhich", "utmr8a" + ext], text=True).strip()
                for ext in [".afm", ".pfb"]
            )
        except CalledProcessError:
            return "Times-Roman"
        if Path(afm).is_file() and Path(pfb).is_file():
            face = pdfmetrics.EmbeddedType1Face(afm, pfb)
            pdfmetrics.registerTypeFace(face)
            pdfmetrics.registerFont(pdfmetrics.Font("TimesText", face.name, "WinAnsiEncoding"))
            return "TimesText"
    return "Times-Roman"


FONT = paper_font()


def text_width(s, size):
    return pdfmetrics.stringWidth(s, FONT, size) + size * 0.001 * sum(
        KERN.get(s[i : i + 2], 0) for i in range(len(s) - 1)
    )


def label(c, x, y, s, size=9.0, align="center", color=TEXT):
    size *= PT
    width = text_width(s, size)
    start = x - {"center": 0.5, "left": 0.0, "right": 1.0}[align] * width
    assert 0.0 <= start and start + width < WIDTH and 0.0 < y < PAGE
    assert s.isascii() and not any(t in s for t in ("(", ")", chr(92)))
    chunks = []
    pos = 0
    for i in range(1, len(s)):
        k = KERN.get(s[i - 1 : i + 1], 0)
        if k:
            chunks.extend(["(" + s[pos:i] + ")", str(-k)])
            pos = i
    chunks.append("(" + s[pos:] + ")")
    resource = (
        c.getInternalFontName(FONT)
        if hasattr(c, "getInternalFontName")
        else c._doc.getInternalFontName(FONT)
    )
    c.setFillColor(HexColor(color))
    c.addLiteral(
        f"BT {resource} {size:.5f} Tf {start:.5f} {y-.33*size:.5f} Td ["
        + " ".join(chunks)
        + "] TJ ET"
    )


def axes(c, x, y):
    c.setLineWidth(0.40)
    c.setStrokeColor(HexColor("#BBBBBB"))
    for unit in R[:2].T:
        dx, dy = unit / np.linalg.norm(unit) * 65.0 * S
        c.line(x - dx, y - dy, x + dx, y + dy)


def axis_key(c):
    """Show the positive direction of each PC in the shared camera view."""
    center = np.array([43.0, PAGE - 30.85])
    rays = R[:2].T.copy()
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    c.saveState()
    c.setLineCap(1)
    c.setLineWidth(0.40)
    c.setStrokeColor(HexColor("#B9BCC0"))
    for u in rays:
        c.line(*center, *(center - 15.5 * u))
    c.setStrokeColor(HexColor("#777B80"))
    c.setFillColor(HexColor("#777B80"))
    c.setLineWidth(0.57)
    for u in rays:
        c.line(*center, *(center + 13.8425 * u))
        base = center + 12.95 * u
        side = 0.9945 * np.array([u[1], -u[0]])
        path = c.beginPath()
        path.moveTo(*(center + 15.5 * u))
        path.lineTo(*(base + side))
        path.lineTo(*(base - side))
        path.close()
        c.drawPath(path, stroke=0, fill=1)
    for i, (dx, dy, align) in enumerate(
        [(2.3, -2.9, "left"), (0, 5.35, "center"), (-2.3, -2.9, "right")]
    ):
        x, y = center + 15.5 * rays[i]
        label(c, x + dx, y + dy, f"PC{i+1}", 7.0, align, "#393B3F")
    c.restoreState()


def row_label(c, i, cy, palette):
    x = 6.0
    label(c, x, cy + 20.0, ROWS[i][0], 9.5, align="left")
    label(c, x, cy + 7.8, ROWS[i][1], 9.0, align="left")
    if i == 0:
        items = (("Same-sign kernels", 1), ("Other kernels", 0))
    else:
        items = tuple((s, j) for j, s in enumerate(("Query", "Key", "Value", "Output")))
    for j, (s, index) in enumerate(items):
        row, col = divmod(j, 2 if i else 1)
        xx, yy = x + 39.8 * col, cy - 8.0 - 12.0 * row
        assert xx + 8.6 + text_width(s, 9.0 * PT) < KEY
        c.setFillColor(HexColor(palette[index]))
        c.circle(xx + 2.5, yy, 2.4, stroke=0, fill=1)
        label(c, xx + 8.6, yy, s, 9.0, align="left")


def panel(c, i, points, lim, cx, cy, palette):
    # WikiText uses the same 6.5x central crop in all three panels.
    zoom = 6.5 if i == 2 else 1.0
    scale = (71.0, 80.0, 93.0)[i] * S * zoom / lim
    radius = (1.28, 2.28 * 0.65, 1.02)[i] * 0.8 * S
    colors = [HexColor(v) for v in palette]
    xyz = points[:, :3].dot(R.T)
    xy = xyz[:, :2] * scale
    hw, hh = (CELL / 2.0, HEIGHT / 2.0)
    visible = (np.abs(xy[:, 0]) < hw) & (np.abs(xy[:, 1]) < hh)
    if i < 2:
        assert visible.all()
    axes(c, cx, cy)
    c.saveState()
    clip = c.beginPath()
    clip.rect(cx - hw, cy - hh, hw * 2, hh * 2)
    c.clipPath(clip, stroke=0, fill=0)
    c.setFillAlpha(ALPHA)
    last = None
    for k in np.argsort(xyz[:, 2], kind="stable"):
        if not visible[k]:
            continue
        group = int(points[k, 3])
        if group != last:
            col = colors[group]
            c.setFillColorRGB(col.red, col.green, col.blue)
            last = group
        r = radius * (1.0 + (0.26 if not i else 0.12) * xyz[k, 2] / lim)
        c.circle(cx + xy[k, 0], cy + xy[k, 1], r, fill=1, stroke=0)
    c.restoreState()


def figure(out):
    rows = compute()
    c = Canvas(
        str(out),
        pagesize=(WIDTH, PAGE),
        initialFontName=FONT,
        initialFontSize=10.0,
        invariant=1,
        pdfVersion=(1, 4),
        pageCompression=1,
    )
    c.setTitle("Third-layer weight directions")
    c.setAuthor("")
    c.setCreator("Weight direction PCA")
    c.setSubject(
        "Figure 8. Shared PCA axes per row. CNN Conv3 kernels, ViT and WikiText-103 block 3 attention. "
        "BP epoch 92, epoch 14 and step 299. WikiText-103 uses a 6.5x central crop."
    )
    for j, (t, color) in enumerate(COLS):
        label(c, KEY + PITCH * (j + 0.5), PAGE - 10.0, t, 10.0, color=color)
    for i, name in enumerate(("cnn", "vit", "gpt")):
        lim, panels = rows[name]
        y = PAGE - HEAD - (HEIGHT + GUTTER) * (i + 0.5)
        palette = CNN if not i else ATTN
        row_label(c, i, y, palette)
        for j, key in enumerate(("IV", "V", MATCH[name])):
            panel(c, i, panels[key], lim, KEY + PITCH * (j + 0.5), y, palette)
    axis_key(c)
    c.showPage()
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_PDF)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".pdf":
        parser.error("--output must end in .pdf")
    figure(args.output)
