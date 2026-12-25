# -*- coding: utf-8 -*-
"""Draw Figure 1 workflow overview: real preprocessing order and four parallel analyses.

Run from any working directory::

    python scripts/make_figure1_workflow.py
"""
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "Figure1_workflow_overview_600dpi.png"
Image.MAX_IMAGE_PIXELS = None

plt.rcParams["font.family"] = "DejaVu Sans"
fig = plt.figure(figsize=(17.5, 9.8), dpi=300, facecolor="white")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

NAVY = "#1f4e79"; BLUE = "#2e75b6"; LBLUE = "#dbe9f6"
ORANGE = "#c55a11"; LORANGE = "#fce4d6"
GREEN = "#2e7d32"; LGREEN = "#e2f0d9"
RED = "#c00000"; LRED = "#fbe5e5"
GREY = "#595959"


def box(x, y, w, h, text, fc="white", ec=BLUE, fs=9.5, bold=True, lw=1.4, rad=0.012, tc="#111111"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.004,rounding_size={rad}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, zorder=3, linespacing=1.15)


def arrow(x1, y1, x2, y2, color=GREY, lw=1.6, style="-|>", ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls,
                                shrinkA=2, shrinkB=2), zorder=4)


def vlabel(x, y0, y1, text, color, fs=13):
    ax.text(x, (y0 + y1) / 2, text, ha="center", va="center", rotation=90,
            fontsize=fs, fontweight="bold", color=color)


# Section bands
ax.add_patch(plt.Rectangle((0.0, 0.735), 1.0, 0.245, facecolor="#f2f7fc", edgecolor="none", zorder=0))
ax.add_patch(plt.Rectangle((0.0, 0.435), 1.0, 0.290, facecolor="#fff8f0", edgecolor="none", zorder=0))
ax.add_patch(plt.Rectangle((0.0, 0.0), 1.0, 0.425, facecolor="#fdf5f5", edgecolor="none", zorder=0))
vlabel(0.028, 0.74, 0.97, "DATA PREPARATION", NAVY)
vlabel(0.028, 0.44, 0.72, "MODEL TRAINING", ORANGE)
vlabel(0.028, 0.01, 0.42, "EVALUATION & INTERPRETATION", RED)

# Row 1: real preprocessing pipeline (9 steps)
steps = [
    ("SciGlass\n29,668 records", LBLUE),
    ("Manual O/F\nremoval\nbefore export", "white"),
    ("Target validity\n(3 CTE removed)", "white"),
    ("Chalcogen filter\nS+Se+Te>10⁻¹²", LBLUE),
    ("Sum check\n0.99–1.01", "white"),
    ("Round to\n3 decimals", "white"),
    ("IQR outlier\nremoval", LBLUE),
    ("Dedup /\nmedian", "white"),
    ("Normalize,\nrare filter,\n80:20 split", LBLUE),
]
x0, y0, w, h, gap = 0.058, 0.795, 0.094, 0.130, 0.012
for i, (t, fc) in enumerate(steps):
    x = x0 + i * (w + gap)
    box(x, y0, w, h, t, fc=fc, ec=BLUE, fs=8.2)
    if i < len(steps) - 1:
        arrow(x + w, y0 + h / 2, x + w + gap, y0 + h / 2, color=BLUE, lw=1.4)
ax.text(0.54, 0.762, "Composition descriptors: elemental atomic fractions (all retained records contain at least one of S, Se or Te)",
        ha="center", va="center", fontsize=8.5, color=GREY, style="italic")

# Row 2: property datasets -> XGBoost -> Optuna -> Best models
props = [("Tg\n9,400", "#fde9d9"), ("CTE\n1,142", "#e8f1fb"), ("E\n486", "#e8f1fb"),
         ("G\n358", "#e8f1fb"), ("H\n3,248", "#e8f1fb"), ("n\n489", "#e8f1fb"), ("ρ\n7,097", "#e8f1fb")]
px0, py0, pw, ph, pgap = 0.055, 0.560, 0.042, 0.075, 0.005
for i, (t, fc) in enumerate(props):
    x = px0 + i * (pw + pgap)
    box(x, py0, pw, ph, t, fc=fc, ec="#8ab4d8", fs=7.5, bold=True, rad=0.005)
ax.text(px0 + (7 * pw + 6 * pgap) / 2, py0 + ph + 0.018,
        "Seven property-specific datasets (processed records)",
        ha="center", fontsize=8.5, fontweight="bold", color=NAVY)
arrow(px0 + 7 * pw + 6 * pgap, py0 + ph / 2, 0.408, py0 + ph / 2, color=ORANGE, lw=1.6)
box(0.410, 0.515, 0.205, 0.165,
    "XGBoost\nproperty-specific models\n\nquintile-stratified 5-fold CV\nheld-out test evaluation",
    fc="white", ec=GREEN, fs=9.5, lw=1.8)
arrow(0.615, 0.597, 0.640, 0.597, color=ORANGE, lw=1.6)
box(0.642, 0.520, 0.185, 0.155, "Optuna / TPE\nhyperparameter\noptimization\n(800 trials)",
    fc=LORANGE, ec=ORANGE, fs=9.2)
arrow(0.827, 0.597, 0.852, 0.597, color=ORANGE, lw=1.6)
box(0.854, 0.545, 0.100, 0.105, "Best\nmodels", fc="#f8cbad", ec=ORANGE, fs=10)
ax.plot([0.904, 0.904], [0.545, 0.400], color=ORANGE, lw=1.4, ls="--", zorder=1)
ax.plot([0.135, 0.904], [0.400, 0.400], color=ORANGE, lw=1.4, ls="--", zorder=1)
for cx in [0.135, 0.375, 0.615, 0.855]:
    arrow(cx, 0.400, cx, 0.375, color=ORANGE, lw=1.3, style="-|>", ls="--")

# Row 3: four PARALLEL analyses (no horizontal arrows)
cards = [
    ("Internal model\nevaluation", ROOT / "outputs" / "Density293K" / "plots" / "basic" / "pred_vs_true.jpg", NAVY),
    ("SHAP & third-order\nk-SII interpretation", ROOT / "outputs" / "Density293K" / "plots" / "shap" / "elements" / "combined.jpg", GREEN),
    ("Post hoc agreement\ncheck", ROOT / "figures" / "Figure10_external_comparison_3panel.png", ORANGE),
    ("Exploratory domain-\nconstrained screening", ROOT / "candidate_formulation_screening_ntg" / "output" / "figures" / "screening_overview.jpg", RED),
]
cw, ch, cgap, cx0, cy0 = 0.205, 0.335, 0.035, 0.055, 0.035
for i, (title, imgp, ec) in enumerate(cards):
    x = cx0 + i * (cw + cgap)
    p = FancyBboxPatch((x, cy0), cw, ch, boxstyle="round,pad=0.004,rounding_size=0.012",
                       facecolor="white", edgecolor=ec, linewidth=1.8, zorder=2)
    ax.add_patch(p)
    ax.text(x + cw / 2, cy0 + ch - 0.032, title, ha="center", va="center",
            fontsize=9.5, fontweight="bold", color=ec, zorder=3, linespacing=1.15)
    im = Image.open(imgp).convert("RGB")
    if "Figure10" in str(imgp):
        w, hh = im.size
        im = im.crop((0, 0, int(w / 3), hh))  # density panel
    iax = fig.add_axes([x + 0.012, cy0 + 0.018, cw - 0.024, ch - 0.088])
    iax.imshow(im); iax.axis("off")
    iax.set_zorder(3)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=300, facecolor="white")
plt.close(fig)
print("SAVED", OUT.name, hashlib.sha256(OUT.read_bytes()).hexdigest())
