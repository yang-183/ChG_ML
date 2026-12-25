"""Cross-property interaction presence heatmaps for SHAP and ShapIQ."""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

from src.utils.path_display import display_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "interaction_presence_heatmaps"

PROPERTIES = [
    ("Density293K", "Density"),
    ("Tg", "Tg"),
    ("Microhardness", "Hardness"),
    ("CTE", "CTE"),
    ("RefractiveIndex", "n"),
    ("YM", "Young's Modulus"),
    ("ShearModulus", "Shear Modulus"),
]

PAIR_TOP_K = 10
TRIPLET_TOP_K = 5
MIN_RECURRENCE = 3

ABSENT_COLOR = "#F2F2F2"
PRESENT_COLOR = "#C44E78"
GRID_COLOR = "#FFFFFF"


def parse_feature_tuple(raw: str) -> tuple[str, ...]:
    """Parse the tuple-like CSV field emitted by ShapIQ summaries."""
    value = ast.literal_eval(raw)
    if isinstance(value, str):
        return (value,)
    return tuple(str(x) for x in value)


def _pair_npz_path(property_name: str) -> Path:
    return (
        PROJECT_ROOT
        / "outputs"
        / property_name
        / "plots"
        / "shap"
        / "data"
        / "shap_interaction_values.npz"
    )


def _triplet_csv_path(property_name: str) -> Path:
    return (
        PROJECT_ROOT
        / "outputs"
        / property_name
        / "plots"
        / "shap"
        / "shapiq"
        / "order3_top5.csv"
    )


def _available_properties() -> list[tuple[str, str]]:
    """Keep only properties that already have both pairwise and triplet outputs."""
    available: list[tuple[str, str]] = []
    missing: list[str] = []

    for property_name, label in PROPERTIES:
        pair_path = _pair_npz_path(property_name)
        triplet_path = _triplet_csv_path(property_name)
        if pair_path.exists() and triplet_path.exists():
            available.append((property_name, label))
        else:
            missing.append(property_name)

    if missing:
        print(
            "[SHAP] Skipping missing properties for interaction presence heatmaps: "
            + ", ".join(missing)
        )
    return available


def load_top_pairs(
    property_name: str,
    top_k: int = PAIR_TOP_K,
) -> list[tuple[tuple[str, str], int, float]]:
    """Load the Top-K pairwise interactions for one property."""
    data = np.load(_pair_npz_path(property_name), allow_pickle=True)
    interaction_values = data["shap_interaction_values"]
    feature_names = [str(x) for x in data["feature_names"].tolist()]

    mean_abs = np.abs(interaction_values).mean(axis=0)
    scored_pairs: list[tuple[tuple[str, str], float]] = []

    for i in range(len(feature_names)):
        for j in range(i + 1, len(feature_names)):
            pair = tuple(sorted((feature_names[i], feature_names[j])))
            scored_pairs.append((pair, float(mean_abs[i, j])))

    ranked = sorted(scored_pairs, key=lambda x: x[1], reverse=True)[:top_k]
    return [(pair, rank, score) for rank, (pair, score) in enumerate(ranked, start=1)]


def load_top_triplets(
    property_name: str,
    top_k: int = TRIPLET_TOP_K,
) -> list[tuple[tuple[str, str, str], int]]:
    """Load the Top-K third-order interactions for one property."""
    df = pd.read_csv(_triplet_csv_path(property_name)).head(top_k)
    ranked_triplets: list[tuple[tuple[str, str, str], int]] = []

    for rank, raw in enumerate(df["features"], start=1):
        triplet = tuple(sorted(parse_feature_tuple(raw)))
        ranked_triplets.append((triplet, rank))

    return ranked_triplets


def build_pair_matrix(
    properties: list[tuple[str, str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the binary pairwise presence matrix across properties."""
    recurrence = Counter()
    ranks_by_pair: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    pair_presence: dict[str, set[tuple[str, str]]] = {}

    for property_name, _ in properties:
        ranked_pairs = load_top_pairs(property_name)
        top_pairs = set()
        for pair, rank, _score in ranked_pairs:
            recurrence[pair] += 1
            ranks_by_pair[pair].append(rank)
            top_pairs.add(pair)
        pair_presence[property_name] = top_pairs

    selected_pairs = [
        pair for pair, count in recurrence.items() if count >= MIN_RECURRENCE
    ]
    selected_pairs.sort(
        key=lambda pair: (-recurrence[pair], np.mean(ranks_by_pair[pair]), pair)
    )

    column_labels = [f"{a}-{b}" for a, b in selected_pairs]
    index_labels = [label for _, label in properties]
    matrix = pd.DataFrame(0, index=index_labels, columns=column_labels, dtype=int)

    for property_name, label in properties:
        for pair in selected_pairs:
            if pair in pair_presence[property_name]:
                matrix.loc[label, f"{pair[0]}-{pair[1]}"] = 1

    summary = pd.DataFrame(
        {
            "interaction": column_labels,
            "recurrence_count": [recurrence[pair] for pair in selected_pairs],
            "mean_rank_within_top10": [
                np.mean(ranks_by_pair[pair]) for pair in selected_pairs
            ],
        }
    )
    return matrix, summary


def build_triplet_matrix(
    properties: list[tuple[str, str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the binary third-order presence matrix across properties."""
    recurrence = Counter()
    ranks_by_triplet: defaultdict[tuple[str, str, str], list[int]] = defaultdict(list)
    triplet_presence: dict[str, set[tuple[str, str, str]]] = {}

    for property_name, _ in properties:
        ranked_triplets = load_top_triplets(property_name)
        top_triplets = set()
        for triplet, rank in ranked_triplets:
            recurrence[triplet] += 1
            ranks_by_triplet[triplet].append(rank)
            top_triplets.add(triplet)
        triplet_presence[property_name] = top_triplets

    selected_triplets = [
        triplet for triplet, count in recurrence.items() if count >= MIN_RECURRENCE
    ]
    selected_triplets.sort(
        key=lambda triplet: (
            -recurrence[triplet],
            np.mean(ranks_by_triplet[triplet]),
            triplet,
        )
    )

    column_labels = [f"{a}-{b}-{c}" for a, b, c in selected_triplets]
    index_labels = [label for _, label in properties]
    matrix = pd.DataFrame(0, index=index_labels, columns=column_labels, dtype=int)

    for property_name, label in properties:
        for triplet in selected_triplets:
            if triplet in triplet_presence[property_name]:
                matrix.loc[label, f"{triplet[0]}-{triplet[1]}-{triplet[2]}"] = 1

    summary = pd.DataFrame(
        {
            "interaction": column_labels,
            "recurrence_count": [recurrence[triplet] for triplet in selected_triplets],
            "mean_rank_within_top5": [
                np.mean(ranks_by_triplet[triplet]) for triplet in selected_triplets
            ],
        }
    )
    return matrix, summary


def draw_binary_heatmap(
    ax,
    matrix: pd.DataFrame,
    *,
    x_fontsize: float,
    y_fontsize: float,
    show_ylabels: bool = True,
) -> None:
    """Draw a binary presence/absence heatmap."""
    cmap = ListedColormap([ABSENT_COLOR, PRESENT_COLOR])
    ax.imshow(matrix.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns, rotation=35, ha="right", fontsize=x_fontsize)
    ax.set_yticks(range(len(matrix.index)))
    if show_ylabels:
        ax.set_yticklabels(matrix.index, fontsize=y_fontsize)
        ax.tick_params(axis="y", labelleft=True)
    else:
        ax.tick_params(axis="y", labelleft=False)

    ax.set_xticks(np.arange(-0.5, matrix.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, matrix.shape[0], 1), minor=True)
    ax.grid(which="minor", color=GRID_COLOR, linestyle="-", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="both", which="major", length=0, pad=6)

    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(False)


def plot_binary_heatmap(
    matrix: pd.DataFrame,
    summary: pd.DataFrame,
    png_name: str,
    pdf_name: str,
    output_dir: Path = DEFAULT_OUT_DIR,
) -> None:
    """Standalone single-panel export retained from the source script."""
    del summary

    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    fig_width = max(13.5, 1.15 * len(matrix.columns) + 6.2)
    fig_height = max(9.0, 0.95 * len(matrix.index) + 2.4)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=300)
    draw_binary_heatmap(ax, matrix, x_fontsize=22, y_fontsize=24)

    legend = [
        Patch(facecolor=PRESENT_COLOR, edgecolor="none", label="Selected"),
        Patch(
            facecolor=ABSENT_COLOR,
            edgecolor="#E2D2DA",
            linewidth=1.0,
            label="Not selected",
        ),
    ]
    ax.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=False,
        fontsize=30,
        handlelength=1.0,
        handleheight=1.0,
        borderaxespad=0.0,
        labelspacing=0.55,
    )

    fig.subplots_adjust(left=0.23, right=0.78, top=0.97, bottom=0.25)
    fig.savefig(output_dir / png_name, dpi=600, bbox_inches="tight")
    fig.savefig(output_dir / pdf_name, bbox_inches="tight")
    plt.close(fig)


def plot_combined_horizontal_figure(
    pair_matrix: pd.DataFrame,
    triplet_matrix: pd.DataFrame,
    output_dir: Path = DEFAULT_OUT_DIR,
) -> Path:
    """Render the final Figure 9 (Selected / Not selected) combined heatmap.

    The canonical manuscript Figure 9 layout (Selected / Not selected, no hatch,
    pairwise / three-element block titles) is produced by
    ``scripts/make_figure9_interaction_matrices.py`` from the two presence CSVs.
    Delegate to that single source of truth so this pipeline reproduces the
    delivered figure byte-for-byte; the legacy Appearance/Disappearance + hatch
    layout is retired.
    """
    del pair_matrix, triplet_matrix, output_dir
    import importlib.util

    script = PROJECT_ROOT / "scripts" / "make_figure9_interaction_matrices.py"
    spec = importlib.util.spec_from_file_location("make_figure9_interaction_matrices", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()
    return module.OUT


def generate_interaction_presence_heatmaps(
    output_dir: Path | None = None,
) -> dict[str, str] | None:
    """Generate cross-property pair/triplet presence summaries and figure."""
    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    properties = _available_properties()
    if len(properties) < MIN_RECURRENCE:
        print(
            "[SHAP] Not enough properties with complete SHAP/ShapIQ outputs to "
            "build interaction presence heatmaps."
        )
        return None

    pair_matrix, pair_summary = build_pair_matrix(properties)
    triplet_matrix, triplet_summary = build_triplet_matrix(properties)

    pair_matrix_path = out_dir / "pairwise_interaction_presence_matrix.csv"
    pair_summary_path = out_dir / "pairwise_interaction_selection_summary.csv"
    triplet_matrix_path = out_dir / "triplet_shapiq_presence_matrix.csv"
    triplet_summary_path = out_dir / "triplet_shapiq_selection_summary.csv"

    pair_matrix.to_csv(pair_matrix_path, encoding="utf-8-sig")
    pair_summary.to_csv(pair_summary_path, index=False, encoding="utf-8-sig")
    triplet_matrix.to_csv(triplet_matrix_path, encoding="utf-8-sig")
    triplet_summary.to_csv(triplet_summary_path, index=False, encoding="utf-8-sig")

    figure_path: Path | None = None
    if len(pair_matrix.columns) == 0 or len(triplet_matrix.columns) == 0:
        print(
            "[SHAP] Interaction presence CSVs were generated, but no recurring "
            "pair/triplet columns met the plotting threshold."
        )
    else:
        figure_path = plot_combined_horizontal_figure(
            pair_matrix,
            triplet_matrix,
            out_dir,
        )
        print(
            "[SHAP] Cross-property interaction presence heatmap saved: "
            f"{display_path(figure_path)}"
        )

    return {
        "pair_matrix_csv": display_path(pair_matrix_path),
        "pair_summary_csv": display_path(pair_summary_path),
        "triplet_matrix_csv": display_path(triplet_matrix_path),
        "triplet_summary_csv": display_path(triplet_summary_path),
        "figure": display_path(figure_path) if figure_path is not None else "",
    }


def main() -> None:
    generate_interaction_presence_heatmaps()


if __name__ == "__main__":
    main()
