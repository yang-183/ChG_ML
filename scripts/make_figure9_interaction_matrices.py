# -*- coding: utf-8 -*-
"""Draw Figure 9 from the final cross-property interaction presence matrices.

Reads the two binary presence CSVs produced by
``src/shap_analysis/interaction_presence_heatmaps.py`` (pairwise top-10 per
model and three-element top-5 per model, recurrence >= 3) and renders the
combined Selected / Not selected heatmap shown as Figure 9 in the manuscript.

Run from any working directory::

    python scripts/make_figure9_interaction_matrices.py
"""
import csv
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "outputs" / "interaction_presence_heatmaps"
OUT = ROOT / "figures" / "Figure9_cross_property_interactions_600dpi.png"


def read_matrix(filename):
    with open(DATA_DIR / filename, encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    cols = rows[0][1:]
    index = [x[0] for x in rows[1:]]
    data = np.array([[int(v) for v in x[1:]] for x in rows[1:]], dtype=int)
    return cols, index, data


def main():
    pc, rows, pd = read_matrix("pairwise_interaction_presence_matrix.csv")
    tc, rows2, td = read_matrix("triplet_shapiq_presence_matrix.csv")
    assert rows == rows2

    # Visual gap column between the two blocks
    gap = np.full((len(rows), 1), np.nan)
    mat = np.concatenate([pd, gap, td], axis=1)
    ncols = mat.shape[1]
    allcols = pc + [""] + tc

    sel = "#C44E78"
    not_sel = "#F2F2F2"
    cmap = ListedColormap([not_sel, sel])
    cmap.set_bad("white")

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(15.5, 5.4), dpi=600)
    X, Y = np.meshgrid(np.arange(ncols + 1), np.arange(len(rows) + 1))
    masked = np.ma.masked_invalid(mat)
    ax.pcolormesh(X, Y, masked, cmap=cmap, vmin=0, vmax=1,
                  edgecolors="white", linewidths=1.6, shading="flat")
    ax.set_xlim(0, ncols)
    ax.set_ylim(len(rows) + 0.35, -0.35)
    ax.set_xticks(np.arange(ncols) + 0.5)
    ax.set_xticklabels(allcols, rotation=45, ha="right", fontsize=11)
    ax.set_yticks(np.arange(len(rows)) + 0.5)
    ax.set_yticklabels(rows, fontsize=12)
    ax.tick_params(axis="both", length=0)

    ax.text(len(pc) / 2.0, -0.30, "Pairwise combinations (top 10 per model)",
            ha="center", va="bottom", fontsize=11.5, fontweight="bold")
    ax.text(len(pc) + 1 + len(tc) / 2.0, -0.30,
            "Three-element combinations (top 5 per model)",
            ha="center", va="bottom", fontsize=11.5, fontweight="bold")

    legend_handles = [
        Patch(facecolor=sel, edgecolor="white", label="Selected"),
        Patch(facecolor=not_sel, edgecolor="white", label="Not selected"),
    ]
    ax.legend(handles=legend_handles, loc="center left",
              bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=12,
              handlelength=1.4, handleheight=1.4, labelspacing=1.0)

    for sp in ax.spines.values():
        sp.set_visible(False)

    plt.subplots_adjust(left=0.145, right=0.84, top=0.82, bottom=0.24)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=600, facecolor="white")
    plt.close(fig)
    print("SAVED", OUT.name, hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
