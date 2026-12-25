# -*- coding: utf-8 -*-
"""Assemble Figure 10 three-panel external comparison from the three regression plots.

Panel order is fixed: (a) Density, (b) Tg, (c) Refractive Index. Panels are
bottom-baseline aligned without stretching and labelled (a)/(b)/(c).

Run from any working directory::

    python scripts/make_figure10_external_comparison.py
"""
import hashlib
from pathlib import Path

import matplotlib.font_manager as fm
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "Figure10_external_comparison_3panel.png"

SRC = [
    ("(a)", ROOT / "generalization_test" / "result" / "Density293K" / "regression_fit_combined.jpg"),
    ("(b)", ROOT / "generalization_test" / "result" / "Tg" / "regression_fit_combined.jpg"),
    ("(c)", ROOT / "generalization_test" / "result" / "RefractiveIndex" / "regression_fit_combined.jpg"),
]

Image.MAX_IMAGE_PIXELS = None


def main():
    imgs = []
    for lab, p in SRC:
        im = Image.open(p).convert("RGB")
        imgs.append((lab, im))
        print(lab, im.size)

    maxh = max(im.height for _, im in imgs)
    title_h, gap, margin, bot = 200, 60, 40, 40
    W = margin * 2 + sum(im.width for _, im in imgs) + gap * (len(imgs) - 1)
    H = title_h + maxh + bot
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    font_path = fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold"))
    font = ImageFont.truetype(font_path, 130)

    x = margin
    for lab, im in imgs:
        y = title_h + (maxh - im.height)  # bottom baseline align
        canvas.paste(im, (x, y))
        draw.text((x + 10, 20), lab, fill=(0, 0, 0), font=font)
        x += im.width + gap

    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT, "PNG", optimize=True)
    print("SAVED", OUT.name, canvas.size, hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
