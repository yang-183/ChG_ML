# -*- coding: utf-8 -*-
"""Redraw the seven SHAP element panels with fixed colorbar spacing, then assemble Figure 6.

The colorbar spacing fix lives in ``src.visualization.combined_plot``; this
script regenerates each ``outputs/<Prop>/plots/shap/elements/combined.jpg``
from the cached SHAP values and composes the 2/3/2 Figure 6 layout.

Run from any working directory::

    python scripts/make_figure6_shap.py
"""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.visualization.combined_plot import plot_all_elements_combined  # noqa: E402

CODE = ROOT / "outputs"
OUT = ROOT / "figures" / "Figure6_shap_7properties_600dpi.png"
PROPS = ["Density293K", "Microhardness", "Tg", "CTE", "RefractiveIndex", "ShearModulus", "YM"]
LABELS = ["a", "b", "c", "d", "e", "f", "g"]
ROWS = [["a", "b"], ["c", "d", "e"], ["f", "g"]]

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


def main():
    for prop in PROPS:
        d = np.load(CODE / prop / "plots" / "shap" / "data" / "shap_values.npz", allow_pickle=True)
        sv = d["shap_values"]
        fn = [str(x) for x in d["feature_names"]]
        imp = pd.read_csv(CODE / prop / "plots" / "shap" / "data" / "feature_importance.csv")
        test = pd.read_csv(ROOT / "data" / "processed" / prop / "test.csv")
        X = test[fn]
        outp = CODE / prop / "plots" / "shap" / "elements" / "combined.jpg"
        ok = plot_all_elements_combined(sv, X, imp, fn, fn, str(outp), property_name=prop)
        print("redraw", prop, ok)

    CELL_W, PAD, LABEL_H, GAP = 2400, 70, 130, 40
    scaled = {}
    for lab, prop in zip(LABELS, PROPS):
        im = Image.open(CODE / prop / "plots" / "shap" / "elements" / "combined.jpg").convert("RGB")
        nh = int(round(im.height * CELL_W / im.width))
        scaled[lab] = im.resize((CELL_W, nh), Image.LANCZOS)

    row_h = [max(scaled[l].height for l in r) for r in ROWS]
    max_w = max(len(r) * CELL_W + (len(r) - 1) * GAP for r in ROWS)
    W = max_w + 2 * PAD
    H = sum(row_h[i] + LABEL_H for i in range(len(ROWS))) + 2 * GAP + 2 * PAD
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    font = bold_font(90)
    y = PAD
    for ri, r in enumerate(ROWS):
        total_w = len(r) * CELL_W + (len(r) - 1) * GAP
        x = PAD + (max_w - total_w) // 2
        for lab in r:
            draw.text((x, y), "(%s)" % lab, fill="black", font=font)
            im = scaled[lab]
            canvas.paste(im, (x, y + LABEL_H + (row_h[ri] - im.height) // 2))
            x += CELL_W + GAP
        y += row_h[ri] + LABEL_H + GAP

    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT, "PNG", optimize=True)
    print("SAVED", OUT.name, canvas.size, hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
