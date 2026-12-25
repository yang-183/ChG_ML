# -*- coding: utf-8 -*-
"""Rebuild Figure 5 (seven-panel parity plots) from outputs/<Prop>/plots/basic/pred_vs_true.jpg.

Layout: row 1 = (a) Density, (b) Microhardness, (c) Tg;
        row 2 = (d) CTE, (e) RefractiveIndex, (f) ShearModulus, (g) YM.

Run from any working directory::

    python scripts/make_figure5_model_performance.py
"""
import hashlib
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs"
OUT = ROOT / "figures" / "Figure5_model_performance_7properties_600dpi.png"

ORDER = [
    ("a", "Density293K"),
    ("b", "Microhardness"),
    ("c", "Tg"),
    ("d", "CTE"),
    ("e", "RefractiveIndex"),
    ("f", "ShearModulus"),
    ("g", "YM"),
]

Image.MAX_IMAGE_PIXELS = None


def bold_font(size):
    windir = os.environ.get("WINDIR", "")
    candidates = []
    if windir:
        candidates.append(Path(windir) / "Fonts" / "arialbd.ttf")
    candidates += [
        Path("/Library/Fonts/Arial Bold.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def load(prop):
    p = BASE / prop / "plots" / "basic" / "pred_vs_true.jpg"
    return Image.open(p).convert("RGB")


def main():
    CELL_W, PAD, LABEL_H, GAP = 1800, 90, 150, 60
    scaled = {}
    for lab, prop in ORDER:
        im = load(prop)
        w, h = im.size
        nh = int(round(h * CELL_W / w))
        scaled[lab] = im.resize((CELL_W, nh), Image.LANCZOS)

    row1_h = max(scaled[l].height for l in "abc")
    row2_h = max(scaled[l].height for l in "defg")
    row1_w = 3 * CELL_W + 2 * GAP
    row2_w = 4 * CELL_W + 3 * GAP
    W = max(row1_w, row2_w) + 2 * PAD
    H = 2 * LABEL_H + row1_h + row2_h + GAP + 2 * PAD

    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    font = bold_font(110)

    # Center each row relative to the full canvas so the 3-panel top row is
    # centered over the 4-panel bottom row rather than left-aligned.
    canvas_w = max(row1_w, row2_w)

    def place_row(labels, row_top, row_h):
        row_w = len(labels) * CELL_W + GAP * (len(labels) - 1)
        x = PAD + (canvas_w - row_w) // 2
        for lab in labels:
            draw.text((x, row_top), "(%s)" % lab, fill="black", font=font)
            im = scaled[lab]
            y = row_top + LABEL_H + (row_h - im.height) // 2
            canvas.paste(im, (x, y))
            x += CELL_W + GAP

    place_row("abc", PAD, row1_h)
    place_row("defg", PAD + LABEL_H + row1_h + GAP, row2_h)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT, "PNG", optimize=True)
    print("SAVED", OUT.name, canvas.size, hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
