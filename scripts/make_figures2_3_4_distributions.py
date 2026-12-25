# -*- coding: utf-8 -*-
"""Assemble Figures 2, 3 and 4 from the filtered-data analysis plots.

Figure 2: radial property summary + t-SNE side by side.
Figure 3: seven-panel histogram/KDE grid.
Figure 4: seven-panel log-distribution grid.

Run from any working directory::

    python scripts/make_figures2_3_4_distributions.py
"""
import hashlib
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
GRP = ROOT / "figures"
DA = ROOT / "data_analysis"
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


FONT = bold_font(105)


def label_canvas(canvas, x, y, lab):
    ImageDraw.Draw(canvas).text((x, y), "(%s)" % lab, fill="black", font=FONT)


def main():
    # ---------- Figure 2: radial + tSNE side by side ----------
    a = Image.open(DA / "data_complete" / "output" / "radial_property_summary.jpg").convert("RGB")
    b = Image.open(DA / "data_complete" / "output" / "tsne_visualization.jpg").convert("RGB")
    H = 4600

    def fit_h(im, H):
        w = int(round(im.width * H / im.height))
        return im.resize((w, H), Image.LANCZOS)

    a, b = fit_h(a, H), fit_h(b, H)
    PAD, LBL, GAP = 90, 150, 80
    W = a.width + b.width + GAP + 2 * PAD
    c2 = Image.new("RGB", (W, H + LBL + 2 * PAD), "white")
    label_canvas(c2, PAD, PAD, "a")
    label_canvas(c2, PAD + a.width + GAP, PAD, "b")
    c2.paste(a, (PAD, PAD + LBL))
    c2.paste(b, (PAD + a.width + GAP, PAD + LBL))
    f2 = GRP / "Figure2_dataset_overview_600dpi.png"
    c2.save(f2, "PNG", optimize=True)
    print("Figure2", c2.size, hashlib.sha256(f2.read_bytes()).hexdigest()[:12])

    # ---------- Figure 3 / Figure 4: 2/3/2 histogram grids ----------
    PROPS = ["Density293K", "Microhardness", "Tg", "CTE", "RefractiveIndex", "ShearModulus", "YoungModulus"]
    ROWS = [["a", "b"], ["c", "d", "e"], ["f", "g"]]
    LABELS = ["a", "b", "c", "d", "e", "f", "g"]

    def assemble(subname, outname):
        scaled = {}
        for lab, prop in zip(LABELS, PROPS):
            im = Image.open(DA / "data_split" / "output" / prop / subname).convert("RGB")
            nw = 2400
            nh = int(round(im.height * nw / im.width))
            scaled[lab] = im.resize((nw, nh), Image.LANCZOS)
        CELL_W, PAD, LBL, GAP = 2400, 70, 130, 40
        row_h = [max(scaled[l].height for l in r) for r in ROWS]
        max_w = max(len(r) * CELL_W + (len(r) - 1) * GAP for r in ROWS)
        CW = max_w + 2 * PAD
        CH = sum(row_h[i] + LBL for i in range(len(ROWS))) + 2 * GAP + 2 * PAD
        canvas = Image.new("RGB", (CW, CH), "white")
        y = PAD
        for ri, r in enumerate(ROWS):
            total_w = len(r) * CELL_W + (len(r) - 1) * GAP
            x = PAD + (max_w - total_w) // 2
            for lab in r:
                label_canvas(canvas, x, y, lab)
                im = scaled[lab]
                canvas.paste(im, (x, y + LBL + (row_h[ri] - im.height) // 2))
                x += CELL_W + GAP
            y += row_h[ri] + LBL + GAP
        out = GRP / outname
        canvas.save(out, "PNG", optimize=True)
        print(outname, canvas.size, hashlib.sha256(out.read_bytes()).hexdigest()[:12])

    assemble("01_histogram_kde.jpg", "Figure3_property_distributions_600dpi.png")
    assemble("04_log_distribution.jpg", "Figure4_log_distributions_600dpi.png")


if __name__ == "__main__":
    main()
