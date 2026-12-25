# -*- coding: utf-8 -*-
"""Strict-ternary candidate-formulation screening for n and Tg."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull

from generate_candidate_snapshots import ordered_columns, sha256, validate_snapshot
from screening_settings import (
    COMPOSITION_DECIMALS,
    FAMILIES,
    GRID_STEP,
    HULL_MEMBERSHIP_TOLERANCE,
    HULL_RANK_TOLERANCE,
    K_NEIGHBORS,
    KNN_PERCENTILE,
    KNN_QUANTILE_METHOD,
    PROPERTIES,
    ZERO_TOLERANCE,
)

PROPERTY_LABELS = {"RefractiveIndex": "n", "Tg": "Tg"}
MANIFEST_METHOD = "strict_ternary_ntg_candidate_snapshot"
FIGURE_DPI = 600
COLORS = {
    "As-Se-Tl": "#2563eb",
    "As-Ge-Se": "#dc2626",
    "Ge-S-Se": "#059669",
    "As-Ge-S": "#7c3aed",
}


def configure_plot_style() -> None:
    """Apply the manuscript figure typography."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "savefig.dpi": FIGURE_DPI,
        }
    )


def project_relative(path: Path, project_root: Path) -> str:
    """Return a portable project-relative path."""
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"Path must be inside the project root: {path}") from exc


def validate_generation_manifest(
    project_root: Path,
    candidate_dir: Path,
) -> dict[str, object]:
    """Validate the generated candidate snapshot set and its provenance."""
    manifest_path = candidate_dir / "generation_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing generation manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    expected_contract = {
        "method": MANIFEST_METHOD,
        "families": list(FAMILIES),
        "properties": list(PROPERTIES),
        "candidate_grid": {
            "step": GRID_STEP,
            "minimum_component": GRID_STEP,
            "rows_per_family": 1176,
        },
        "training_support": {
            "scope": "binary_and_ternary_train_compositions_within_parent_family",
            "composition_grouping_decimals": COMPOSITION_DECIMALS,
            "zero_tolerance": ZERO_TOLERANCE,
        },
    }
    for key, expected in expected_contract.items():
        if manifest.get(key) != expected:
            raise ValueError(
                f"Generation manifest field {key!r} does not match the formal settings."
            )

    expected_knn = {
        "k": K_NEIGHBORS,
        "percentile": KNN_PERCENTILE,
        "quantile_method": KNN_QUANTILE_METHOD,
        "distance": "euclidean_raw_atomic_fraction",
    }
    if manifest.get("knn") != expected_knn:
        raise ValueError("Generation manifest kNN settings do not match.")
    expected_hull = {
        "coordinate_system": "first_two_parent_family_atomic_fractions",
        "rank_tolerance": HULL_RANK_TOLERANCE,
        "membership_tolerance": HULL_MEMBERSHIP_TOLERANCE,
    }
    if manifest.get("hull") != expected_hull:
        raise ValueError("Generation manifest convex-hull settings do not match.")

    family_metadata = manifest.get("family_property_metadata")
    if not isinstance(family_metadata, dict) or set(family_metadata) != set(FAMILIES):
        raise ValueError("Generation manifest family metadata is incomplete.")
    for family_name in FAMILIES:
        property_metadata = family_metadata[family_name]
        if not isinstance(property_metadata, dict) or set(property_metadata) != set(
            PROPERTIES
        ):
            raise ValueError(f"Incomplete property metadata for {family_name}.")
        for prop in PROPERTIES:
            values = property_metadata[prop]
            unique = int(values["unique_support_compositions"])
            binary = int(values["binary_support_compositions"])
            ternary = int(values["ternary_support_compositions"])
            selected = int(values["selected_training_rows"])
            valid = (
                unique == binary + ternary
                and selected >= unique
                and int(values["knn_k"]) == K_NEIGHBORS
                and float(values["knn_percentile"]) == KNN_PERCENTILE
                and float(values["knn_threshold"]) > 0.0
                and int(values["hull_vertex_count"]) >= 3
            )
            if not valid:
                raise ValueError(
                    f"Invalid support metadata for {family_name}/{prop}."
                )

    module_root = Path(__file__).resolve().parent
    code_paths = (
        module_root / "screening_settings.py",
        module_root / "candidate_domain.py",
        module_root / "generate_candidate_snapshots.py",
        project_root / "environment.yml",
    )
    expected_code = {
        project_relative(path, project_root): sha256(path) for path in code_paths
    }
    if manifest.get("code") != expected_code:
        raise ValueError("Generation manifest code hashes do not match the current module.")

    expected_sources = {}
    for prop in PROPERTIES:
        train_path = data_path(project_root, prop, "train")
        trained_model_path = model_path(project_root, prop)
        expected_sources[prop] = {
            "train": {
                "path": project_relative(train_path, project_root),
                "sha256": sha256(train_path),
            },
            "model": {
                "path": project_relative(trained_model_path, project_root),
                "sha256": sha256(trained_model_path),
            },
        }
    if manifest.get("sources") != expected_sources:
        raise ValueError("Generation manifest data or model hashes do not match.")

    expected_snapshots = {}
    for family_name in FAMILIES:
        path = candidate_dir / f"candidates_{family_name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing candidate snapshot: {path}")
        expected_snapshots[family_name] = {
            "path": project_relative(path, project_root),
            "sha256": sha256(path),
        }
    if manifest.get("snapshots") != expected_snapshots:
        raise ValueError("Generation manifest snapshot hashes do not match.")

    return {
        "method": manifest["method"],
        "manifest": {
            "path": project_relative(manifest_path, project_root),
            "sha256": sha256(manifest_path),
        },
        "snapshots": expected_snapshots,
    }


def data_path(project_root: Path, prop: str, split: str) -> Path:
    """Return a property split from the main project's processed-data tree."""
    path = project_root / "data" / "processed" / prop / f"{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing project dataset: {path}")
    return path


def model_path(project_root: Path, prop: str) -> Path:
    """Return a trained model from the main project's output tree."""
    path = project_root / "outputs" / prop / "models" / f"{prop}_model.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing project model: {path}")
    return path


def read_elements(project_root: Path) -> list[str]:
    elements: list[str] = []
    for prop in PROPERTIES:
        for split in ("train", "test"):
            columns = pd.read_csv(
                data_path(project_root, prop, split), nrows=0
            ).columns
            for column in columns:
                if column != prop and column not in elements:
                    elements.append(column)
    return elements


def load_model(
    project_root: Path, prop: str
) -> tuple[xgb.XGBRegressor, list[str]]:
    target = prop
    train = pd.read_csv(data_path(project_root, prop, "train"), nrows=0)
    features = [column for column in train.columns if column != target]
    model = xgb.XGBRegressor()
    model.load_model(str(model_path(project_root, prop)))
    model_features = tuple(model.get_booster().feature_names or ())
    if model_features != tuple(features):
        raise ValueError(f"{prop} model features do not match its training table.")
    return model, features


def align_features(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    aligned = pd.DataFrame(index=frame.index)
    for feature in features:
        if feature in frame.columns:
            aligned[feature] = frame[feature].astype(float)
        else:
            aligned[feature] = 0.0
    return aligned


def strict_family_mask(
    frame: pd.DataFrame, family: tuple[str, ...], elements: list[str]
) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    for element in family:
        if element not in frame.columns:
            return pd.Series(False, index=frame.index)
        mask &= frame[element].astype(float).gt(ZERO_TOLERANCE)
    for element in elements:
        if element not in family and element in frame.columns:
            mask &= frame[element].astype(float).abs().le(ZERO_TOLERANCE)
    return mask


def composition_key(
    values: dict[str, float] | pd.Series, elements: list[str]
) -> tuple[float, ...]:
    """Normalize atomic fractions and create the project's 0.001-resolution key."""
    raw = np.array([float(values.get(element, 0.0)) for element in elements])
    if not np.isfinite(raw).all():
        raise ValueError("A composition key cannot contain non-finite values.")
    total = float(raw.sum())
    if total <= 0.0:
        return tuple(0.0 for _ in elements)
    normalized = raw / total
    return tuple(np.round(normalized, COMPOSITION_DECIMALS))


def parse_formula(formula: str, elements: list[str]) -> tuple[float, ...]:
    values = {element: 0.0 for element in elements}
    for element, number in re.findall(
        r"([A-Z][a-z]?)(\d+(?:\.\d+)?)", str(formula)
    ):
        if element in values:
            values[element] = float(number)
    return composition_key(values, elements)


def build_known_index(
    project_root: Path, elements: list[str]
) -> dict[tuple[float, ...], set[str]]:
    known: dict[tuple[float, ...], set[str]] = {}
    for prop in PROPERTIES:
        label = PROPERTY_LABELS[prop]
        for split in ("train", "test"):
            frame = pd.read_csv(data_path(project_root, prop, split))
            for _, row in frame.iterrows():
                key = composition_key(row, elements)
                known.setdefault(key, set()).add(f"{label}:{split}")
    return known


def pareto_mask(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    keep = np.ones(len(values), dtype=bool)
    for index in range(len(values)):
        dominated = (
            np.all(values >= values[index], axis=1)
            & np.any(values > values[index], axis=1)
        )
        if np.any(dominated):
            keep[index] = False
    return keep


def require_boolean_column(frame: pd.DataFrame, column: str) -> pd.Series:
    """Parse an exact Boolean column without truth-testing arbitrary strings."""
    series = frame[column]
    if series.isna().any():
        raise ValueError(f"Candidate column {column} contains missing values.")
    if pd.api.types.is_bool_dtype(series.dtype):
        return series
    if pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(
        series.dtype
    ):
        values = set(series.astype(str).unique())
        if values.issubset({"True", "False"}):
            return series.astype(str).map({"True": True, "False": False})
    raise ValueError(
        f"Candidate column {column} must contain only Boolean True/False values."
    )


def load_candidates(
    candidate_dir: Path,
) -> dict[str, pd.DataFrame]:
    domain_supported_frames: list[pd.DataFrame] = []
    candidate_frames: list[pd.DataFrame] = []

    for family_name, family in FAMILIES.items():
        path = candidate_dir / f"candidates_{family_name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing candidate input: {path}")
        frame = pd.read_csv(path)
        expected_columns = ordered_columns(family)
        if list(frame.columns) != expected_columns:
            raise ValueError(
                f"Unexpected candidate schema for {family_name}: "
                f"expected {expected_columns}, found {list(frame.columns)}."
            )
        validate_snapshot(frame, family)
        candidate_frame = frame.copy()
        candidate_frame["family"] = family_name
        candidate_frames.append(candidate_frame)

        domain = (
            require_boolean_column(frame, "inside_RefractiveIndex_ad")
            & require_boolean_column(frame, "inside_RefractiveIndex_hull")
            & require_boolean_column(frame, "inside_Tg_ad")
            & require_boolean_column(frame, "inside_Tg_hull")
        )
        supported = frame.loc[domain].copy()
        supported["family"] = family_name
        supported["n"] = supported["pred_RefractiveIndex"].astype(float)
        supported["Tg"] = supported["pred_Tg"].astype(float)
        supported["ad_ratio_n"] = supported[
            "RefractiveIndex_knn_distance_ratio"
        ].astype(float)
        supported["ad_ratio_Tg"] = supported["Tg_knn_distance_ratio"].astype(float)
        supported["ad_ratio_max"] = supported[
            ["ad_ratio_n", "ad_ratio_Tg"]
        ].max(axis=1)
        supported["hull_margin_n"] = -supported[
            "RefractiveIndex_hull_max_violation"
        ].astype(float)
        supported["hull_margin_Tg"] = -supported[
            "Tg_hull_max_violation"
        ].astype(float)
        supported["hull_margin_min"] = supported[
            ["hull_margin_n", "hull_margin_Tg"]
        ].min(axis=1)
        domain_supported_frames.append(supported)

    domain_supported = pd.concat(domain_supported_frames, ignore_index=True)
    candidates = pd.concat(candidate_frames, ignore_index=True)
    family_fronts: list[pd.DataFrame] = []
    for family in FAMILIES:
        group = domain_supported[domain_supported["family"].eq(family)].copy()
        if group.empty:
            continue
        front = group.loc[
            pareto_mask(group[["n", "Tg"]].to_numpy(dtype=float))
        ].copy()
        front["family_pareto"] = True
        family_fronts.append(front)

    family_front = pd.concat(family_fronts, ignore_index=True)
    global_front = domain_supported.loc[
        pareto_mask(domain_supported[["n", "Tg"]].to_numpy(dtype=float))
    ].copy()
    global_keys = set(zip(global_front["family"], global_front["formula"]))
    family_front["global_pareto"] = family_front.apply(
        lambda row: (row["family"], row["formula"]) in global_keys,
        axis=1,
    )
    domain_supported["global_pareto"] = domain_supported.apply(
        lambda row: (row["family"], row["formula"]) in global_keys,
        axis=1,
    )
    return {
        "candidates": candidates,
        "domain_supported": domain_supported,
        "family_front": family_front,
        "global_front": global_front,
    }


def annotate_ntg_overlap(
    datasets: dict[str, pd.DataFrame],
    known: dict[tuple[float, ...], set[str]],
    elements: list[str],
) -> None:
    """Annotate n/Tg database overlap after all screening decisions are complete."""
    unmatched = (
        "no_exact_match_in_n_or_Tg_datasets@"
        f"{10 ** (-COMPOSITION_DECIMALS):g}"
    )

    def label(row: pd.Series) -> str:
        matches = sorted(known.get(parse_formula(row["formula"], elements), set()))
        return ";".join(matches) if matches else unmatched

    for frame_name in ("domain_supported", "family_front", "global_front"):
        frame = datasets[frame_name].copy()
        frame["ntg_overlap"] = frame.apply(label, axis=1)
        datasets[frame_name] = frame


def completed_projection(
    project_root: Path,
    models: dict[str, tuple[xgb.XGBRegressor, list[str]]],
    elements: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    n_model, n_features = models["RefractiveIndex"]
    tg_model, tg_features = models["Tg"]

    for family_name, family in FAMILIES.items():
        for prop in PROPERTIES:
            label = PROPERTY_LABELS[prop]
            for split in ("train", "test"):
                frame = pd.read_csv(data_path(project_root, prop, split))
                mask = strict_family_mask(frame, family, elements)
                subset = frame.loc[mask].copy()
                if subset.empty:
                    continue
                if prop == "RefractiveIndex":
                    n_values = subset["RefractiveIndex"].astype(float).to_numpy()
                    tg_values = tg_model.predict(
                        align_features(subset, tg_features)
                    )
                else:
                    n_values = n_model.predict(
                        align_features(subset, n_features)
                    )
                    tg_values = subset["Tg"].astype(float).to_numpy()
                for (_, row), n_value, tg_value in zip(
                    subset.iterrows(), n_values, tg_values, strict=True
                ):
                    key = composition_key(row, elements)
                    keyed = dict(zip(elements, key, strict=True))
                    formula = "".join(
                        f"{element}{keyed[element] * 100.0:g}" for element in family
                    )
                    rows.append(
                        {
                            "family": family_name,
                            "formula": formula,
                            "measured_property": label,
                            "split": split,
                            "n": float(n_value),
                            "Tg": float(tg_value),
                        }
                    )
    return pd.DataFrame(
        rows,
        columns=("family", "formula", "measured_property", "split", "n", "Tg"),
    )


def hull_polygon(points: np.ndarray) -> np.ndarray | None:
    points = np.asarray(points, dtype=float)
    if not np.isfinite(points).all():
        raise ValueError("Predicted-space envelope contains non-finite coordinates.")
    points = np.unique(points, axis=0)
    if len(points) < 3:
        return None
    if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
        return None
    hull = ConvexHull(points)
    polygon = points[hull.vertices]
    center = polygon.mean(axis=0)
    angles = np.arctan2(
        polygon[:, 1] - center[1], polygon[:, 0] - center[0]
    )
    return polygon[np.argsort(angles)]


TERNARY_HEIGHT = float(np.sqrt(3.0) / 2.0)


def ternary_to_xy(
    first: np.ndarray, second: np.ndarray, third: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map barycentric atomic fractions to 2D triangle coordinates.

    The first family element sits at the bottom-left vertex, the second at the
    bottom-right vertex and the third at the apex.
    """
    second = np.asarray(second, dtype=float)
    third = np.asarray(third, dtype=float)
    x = second + 0.5 * third
    y = TERNARY_HEIGHT * third
    return x, y


def _ternary_line(
    ax, start: tuple[float, float, float], end: tuple[float, float, float]
) -> None:
    xs, ys = ternary_to_xy(
        np.array([start[0], end[0]]),
        np.array([start[1], end[1]]),
        np.array([start[2], end[2]]),
    )
    ax.plot(xs, ys, color="#cbd5e1", linewidth=0.5, alpha=0.8, zorder=1)


def draw_ternary_axes(ax, family: tuple[str, ...]) -> None:
    """Draw an empty labelled ternary frame for one glass family."""
    outline = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, TERNARY_HEIGHT], [0.0, 0.0]])
    ax.plot(outline[:, 0], outline[:, 1], color="#334155", linewidth=1.2, zorder=2)
    for grid in (0.2, 0.4, 0.6, 0.8):
        _ternary_line(ax, (1 - grid, 0.0, grid), (0.0, 1 - grid, grid))
        _ternary_line(ax, (1 - grid, grid, 0.0), (0.0, grid, 1 - grid))
        _ternary_line(ax, (grid, 1 - grid, 0.0), (grid, 0.0, 1 - grid))
    ax.text(0.0, -0.04, family[0], ha="center", va="top", fontsize=12, fontweight="bold")
    ax.text(1.0, -0.04, family[1], ha="center", va="top", fontsize=12, fontweight="bold")
    ax.text(
        0.5,
        TERNARY_HEIGHT + 0.025,
        family[2],
        ha="center",
        va="bottom",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlim(-0.055, 1.055)
    ax.set_ylim(-0.075, TERNARY_HEIGHT + 0.065)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_panel_a(ax, domain_supported: pd.DataFrame, family_front: pd.DataFrame) -> None:
    """Draw predicted candidate envelopes and Pareto fronts."""
    for family in FAMILIES:
        color = COLORS[family]
        group = domain_supported[domain_supported["family"].eq(family)]
        polygon = hull_polygon(group[["Tg", "n"]].to_numpy(dtype=float))
        if polygon is not None:
            closed = np.vstack([polygon, polygon[0]])
            ax.fill(polygon[:, 0], polygon[:, 1], color=color, alpha=0.08, zorder=0)
            ax.plot(
                closed[:, 0],
                closed[:, 1],
                color=color,
                linewidth=0.9,
                alpha=0.55,
                zorder=1,
            )
        ax.scatter(
            group["Tg"],
            group["n"],
            s=10,
            color=color,
            alpha=0.16,
            edgecolors="none",
            zorder=2,
        )
        front = family_front[family_front["family"].eq(family)].sort_values("Tg")
        ax.plot(
            front["Tg"],
            front["n"],
            color=color,
            linewidth=1.6,
            alpha=0.9,
            zorder=3,
        )
        ax.scatter(
            front["Tg"],
            front["n"],
            s=42,
            color=color,
            edgecolors="white",
            linewidths=0.5,
            zorder=4,
        )
        global_points = front[front["global_pareto"]]
        ax.scatter(
            global_points["Tg"],
            global_points["n"],
            s=100,
            marker="*",
            facecolors="#111827",
            edgecolors="white",
            linewidths=0.8,
            zorder=5,
        )
    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[family],
            marker="o",
            markersize=5,
            linewidth=1.6,
            label=family,
        )
        for family in FAMILIES
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            marker="*",
            markerfacecolor="#111827",
            markeredgecolor="white",
            linestyle="none",
            markersize=10,
            label="Global Pareto",
        )
    )
    # Capped error bars on seven representative global-Pareto points:
    # +/- 1x the overall held-out test RMSE (Tg: 28.9 K; n: 0.108), a global
    # error-scale reference (not point-wise confidence or prediction intervals).
    tg_rmse = 28.9
    n_rmse = 0.108
    gfront = (
        family_front[family_front["global_pareto"]]
        .sort_values("Tg")
        .reset_index(drop=True)
    )
    nf = len(gfront)
    m = min(7, nf)
    if m >= 2:
        rep_idx = [int(round(k * (nf - 1) / (m - 1))) for k in range(m)]
    elif m == 1:
        rep_idx = [0]
    else:
        rep_idx = []
    if rep_idx:
        rep = gfront.iloc[rep_idx]
        ax.errorbar(
            rep["Tg"],
            rep["n"],
            xerr=tg_rmse,
            yerr=n_rmse,
            fmt="none",
            ecolor="#111827",
            elinewidth=1.4,
            capsize=3.5,
            capthick=1.2,
            alpha=0.85,
            zorder=6,
        )
        handles.append(
            Line2D(
                [0],
                [0],
                color="#111827",
                linewidth=1.4,
                label=r"$\pm1\times$ held-out test RMSE",
            )
        )
    ax.set_xlabel(r"Predicted $T_g$ (K)")
    ax.set_ylabel(r"Predicted refractive index, $n$")
    ax.set_title("Predicted candidate envelopes and Pareto fronts")
    ax.grid(True, alpha=0.18)
    ax.legend(handles=handles, prop={"size": 10, "weight": "bold"}, loc="best")


def draw_panel_b(
    fig,
    subplot_spec,
    domain_supported: pd.DataFrame,
    family_front: pd.DataFrame,
    *,
    vertical_shift: float = -0.040,
) -> tuple[object, list[object], object]:
    """Draw the four domain-supported ternary maps in one panel."""
    n_min = float(domain_supported["n"].min())
    n_max = float(domain_supported["n"].max())
    panel_axis = fig.add_subplot(subplot_spec, frame_on=False)
    panel_axis.set_xticks([])
    panel_axis.set_yticks([])
    panel_axis.set_title("Domain-supported ternary maps", loc="center")
    panel_axis.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                markerfacecolor="white",
                markeredgecolor="#111827",
                markeredgewidth=1.5,
                linestyle="none",
                markersize=8,
                label="Family Pareto",
            ),
            Line2D(
                [0],
                [0],
                marker="*",
                markerfacecolor="#111827",
                markeredgecolor="white",
                markeredgewidth=0.6,
                linestyle="none",
                markersize=11,
                label="Global Pareto",
            ),
        ],
        loc="upper right",
        bbox_to_anchor=(1.0, 0.985),
        ncol=2,
        frameon=False,
        prop={"size": 10, "weight": "bold"},
        borderaxespad=0.0,
        handletextpad=0.4,
        columnspacing=0.8,
    )
    inner = subplot_spec.subgridspec(
        2,
        3,
        width_ratios=(1.0, 1.0, 0.032),
        hspace=0.14,
        wspace=0.05,
    )
    scatter_for_bar = None
    ternary_axes = []
    for index, (family_name, family) in enumerate(FAMILIES.items()):
        axis = fig.add_subplot(inner[index // 2, index % 2])
        ternary_axes.append(axis)
        draw_ternary_axes(axis, family)
        group = domain_supported[domain_supported["family"].eq(family_name)]
        gx, gy = ternary_to_xy(
            group[family[0]].to_numpy(dtype=float),
            group[family[1]].to_numpy(dtype=float),
            group[family[2]].to_numpy(dtype=float),
        )
        scatter_for_bar = axis.scatter(
            gx,
            gy,
            c=group["n"].to_numpy(dtype=float),
            cmap="viridis",
            vmin=n_min,
            vmax=n_max,
            s=11,
            alpha=0.85,
            edgecolors="none",
            zorder=3,
        )
        front = family_front[family_front["family"].eq(family_name)]
        family_specific = front[~front["global_pareto"]]
        fx, fy = ternary_to_xy(
            family_specific[family[0]].to_numpy(dtype=float),
            family_specific[family[1]].to_numpy(dtype=float),
            family_specific[family[2]].to_numpy(dtype=float),
        )
        axis.scatter(
            fx,
            fy,
            s=72,
            facecolors="none",
            edgecolors="white",
            linewidths=3.0,
            zorder=4,
        )
        axis.scatter(
            fx,
            fy,
            s=54,
            facecolors="none",
            edgecolors="#111827",
            linewidths=1.35,
            zorder=5,
        )
        global_points = front[front["global_pareto"]]
        px, py = ternary_to_xy(
            global_points[family[0]].to_numpy(dtype=float),
            global_points[family[1]].to_numpy(dtype=float),
            global_points[family[2]].to_numpy(dtype=float),
        )
        axis.scatter(
            px,
            py,
            s=120,
            marker="*",
            facecolors="#111827",
            edgecolors="white",
            linewidths=0.65,
            zorder=6,
        )
        axis.text(
            0.5,
            -0.045,
            family_name,
            fontsize=13,
            fontweight="bold",
            ha="center",
            va="top",
            clip_on=False,
        )
    if scatter_for_bar is None:
        raise RuntimeError("Panel (b) contains no ternary-map data.")
    colorbar_axis = fig.add_subplot(inner[:, 2])
    colorbar = fig.colorbar(scatter_for_bar, cax=colorbar_axis)
    colorbar.set_label("Predicted $n$", fontsize=12, fontweight="bold")
    colorbar.ax.tick_params(labelsize=11)
    for label in colorbar.ax.get_yticklabels():
        label.set_fontweight("bold")
    for axis in (*ternary_axes, colorbar.ax):
        position = axis.get_position()
        axis.set_position(
            [position.x0, position.y0 + vertical_shift, position.width, position.height]
        )
    return panel_axis, ternary_axes, colorbar_axis


def draw_panel_c(ax, candidates: pd.DataFrame) -> None:
    """Draw the two-property 5-NN distance diagnostic."""
    for family in FAMILIES:
        group = candidates[candidates["family"].eq(family)]
        ax.scatter(
            group["Tg_knn_distance_ratio"],
            group["RefractiveIndex_knn_distance_ratio"],
            s=8,
            color=COLORS[family],
            alpha=0.28,
            edgecolors="none",
            zorder=2,
            label=family,
        )
    ax.axhline(1.0, color="#334155", linewidth=1.0, linestyle="--", zorder=3)
    ax.axvline(1.0, color="#334155", linewidth=1.0, linestyle="--", zorder=3)
    ax.set_xlabel(r"$T_g$ 5-NN distance ratio")
    ax.set_ylabel(r"$n$ 5-NN distance ratio")
    ax.set_title("5-NN distance diagnostic")
    ax.grid(True, alpha=0.18)
    ax.legend(
        prop={"size": 10, "weight": "bold"},
        loc="lower right",
        markerscale=1.6,
    )


def draw_panel_d(ax, summary: pd.DataFrame) -> None:
    """Draw family candidate counts across the three selection levels."""
    stages = [
        ("domain_supported_candidates", "#94a3b8", "Domain-supported"),
        ("family_pareto", "#2563eb", "Family Pareto"),
        ("global_pareto", "#0f172a", "Global Pareto"),
    ]
    positions = np.arange(len(FAMILIES), dtype=float)
    bar_width = 0.26
    for offset, (column, color, label) in enumerate(stages):
        values = summary[column].to_numpy(dtype=float)
        bars = ax.bar(
            positions + (offset - 1) * bar_width,
            values,
            width=bar_width,
            color=color,
            label=label,
            zorder=2,
        )
        ax.bar_label(bars, fmt="%d", fontsize=10, fontweight="bold", padding=1)
    ax.set_xticks(positions)
    ax.set_xticklabels(
        list(FAMILIES), rotation=15, ha="right", fontsize=11, fontweight="bold"
    )
    ax.set_ylabel("Candidate count")
    ax.set_title("Candidate counts by family and selection level")
    ax.set_yscale("log")
    ax.grid(True, axis="y", alpha=0.18)
    ax.legend(prop={"size": 10, "weight": "bold"}, loc="upper right")


def bold_tick_labels(*axes) -> None:
    for axis in axes:
        for label in [*axis.get_xticklabels(), *axis.get_yticklabels()]:
            label.set_fontweight("bold")


def add_panel_label(fig, letter: str, x: float, y: float, *, standalone: bool) -> None:
    fig.text(
        x,
        y,
        f"({letter})",
        fontsize=17,
        fontweight="bold",
        ha="left" if standalone else "right",
        va="top" if standalone else "bottom",
    )


def save_standalone_panels(
    output_dir: Path,
    domain_supported: pd.DataFrame,
    family_front: pd.DataFrame,
    candidates: pd.DataFrame,
    summary: pd.DataFrame,
) -> dict[str, Path]:
    """Render standalone panels with the same drawing functions as the composite."""
    figure_dir = output_dir / "figures"
    paths: dict[str, Path] = {}

    fig_a, ax_a = plt.subplots(figsize=(6.5, 5.5), dpi=FIGURE_DPI)
    fig_a.subplots_adjust(left=0.15, right=0.97, bottom=0.15, top=0.90)
    draw_panel_a(ax_a, domain_supported, family_front)
    bold_tick_labels(ax_a)
    add_panel_label(fig_a, "a", 0.015, 0.985, standalone=True)
    paths["a"] = figure_dir / "ntg_family_candidate_envelopes.jpg"
    fig_a.savefig(paths["a"], dpi=FIGURE_DPI, facecolor="white")
    plt.close(fig_a)

    fig_b = plt.figure(figsize=(6.5, 5.5), dpi=FIGURE_DPI)
    spec_b = fig_b.add_gridspec(
        1, 1, left=0.06, right=0.88, bottom=0.15, top=0.90
    )[0, 0]
    draw_panel_b(
        fig_b,
        spec_b,
        domain_supported,
        family_front,
        vertical_shift=-0.060,
    )
    add_panel_label(fig_b, "b", 0.015, 0.985, standalone=True)
    paths["b"] = figure_dir / "domain_supported_ternary_maps.jpg"
    fig_b.savefig(paths["b"], dpi=FIGURE_DPI, facecolor="white")
    plt.close(fig_b)

    fig_c, ax_c = plt.subplots(figsize=(6.5, 5.5), dpi=FIGURE_DPI)
    fig_c.subplots_adjust(left=0.15, right=0.97, bottom=0.15, top=0.90)
    draw_panel_c(ax_c, candidates)
    bold_tick_labels(ax_c)
    add_panel_label(fig_c, "c", 0.015, 0.985, standalone=True)
    paths["c"] = figure_dir / "knn_distance_diagnostic.jpg"
    fig_c.savefig(paths["c"], dpi=FIGURE_DPI, facecolor="white")
    plt.close(fig_c)

    fig_d, ax_d = plt.subplots(figsize=(6.5, 5.5), dpi=FIGURE_DPI)
    fig_d.subplots_adjust(left=0.15, right=0.97, bottom=0.17, top=0.90)
    draw_panel_d(ax_d, summary)
    bold_tick_labels(ax_d)
    add_panel_label(fig_d, "d", 0.015, 0.985, standalone=True)
    paths["d"] = figure_dir / "strict_family_summary.jpg"
    fig_d.savefig(paths["d"], dpi=FIGURE_DPI, facecolor="white")
    plt.close(fig_d)
    return paths


def plot_screening_overview(
    output_dir: Path, datasets: dict[str, pd.DataFrame]
) -> Path:
    """Render the manuscript overview with figure-specific typography."""
    with matplotlib.rc_context(
        {
            "font.size": 12,
            "font.weight": "bold",
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 14,
            "axes.labelweight": "bold",
            "legend.fontsize": 10,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
        }
    ):
        return _plot_screening_overview(output_dir, datasets)


def _plot_screening_overview(
    output_dir: Path, datasets: dict[str, pd.DataFrame]
) -> Path:
    """Composite 2x2 overview figure reusing already-computed screening data."""
    domain_supported = datasets["domain_supported"]
    family_front = datasets["family_front"]
    candidates = datasets["candidates"]
    summary = build_summary(datasets).set_index("family").loc[list(FAMILIES)]
    path = output_dir / "figures" / "screening_overview.jpg"

    fig = plt.figure(figsize=(13.0, 11.0), dpi=FIGURE_DPI)
    outer = fig.add_gridspec(2, 2, hspace=0.26, wspace=0.20)

    # Panel (a): predicted-space candidate envelopes and Pareto fronts.
    ax_a = fig.add_subplot(outer[0, 0])
    draw_panel_a(ax_a, domain_supported, family_front)

    # Panel (b): domain-supported ternary compositions, fill = predicted n.
    draw_panel_b(fig, outer[0, 1], domain_supported, family_front)

    # Panel (c): 5-NN distance diagnostic; hull membership is summarized only.
    ax_c = fig.add_subplot(outer[1, 0])
    draw_panel_c(ax_c, candidates)

    # Panel (d): family candidate counts across selection levels.
    ax_d = fig.add_subplot(outer[1, 1])
    draw_panel_d(ax_d, summary)

    bold_tick_labels(ax_a, ax_c, ax_d)

    left_label_x = ax_a.get_position().x0 - 0.025
    right_label_x = ax_d.get_position().x0 - 0.025
    top_label_y = ax_a.get_position().y1 + 0.025
    bottom_label_y = ax_c.get_position().y1 + 0.025
    for x, y, letter in (
        (left_label_x, top_label_y, "a"),
        (right_label_x, top_label_y, "b"),
        (left_label_x, bottom_label_y, "c"),
        (right_label_x, bottom_label_y, "d"),
    ):
        add_panel_label(fig, letter, x, y, standalone=False)

    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    save_standalone_panels(
        output_dir,
        domain_supported,
        family_front,
        candidates,
        summary,
    )
    return path


def build_summary(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    domain_supported = datasets["domain_supported"]
    family_front = datasets["family_front"]
    rows: list[dict[str, object]] = []
    for family in FAMILIES:
        group = domain_supported[domain_supported["family"].eq(family)]
        front = family_front[family_front["family"].eq(family)]
        rows.append(
            {
                "family": family,
                "domain_supported_candidates": int(len(group)),
                "family_pareto": int(len(front)),
                "global_pareto": int(front["global_pareto"].sum()),
                "front_n_min": float(front["n"].min()),
                "front_n_max": float(front["n"].max()),
                "front_Tg_min": float(front["Tg"].min()),
                "front_Tg_max": float(front["Tg"].max()),
            }
        )
    return pd.DataFrame(rows)


def write_outputs(
    project_root: Path,
    output_dir: Path,
    datasets: dict[str, pd.DataFrame],
    historical_projection: pd.DataFrame,
    candidate_source: dict[str, object],
    temporary_integration_audit: bool,
) -> dict[str, object]:
    result_dir = output_dir / "results"
    figure_dir = output_dir / "figures"
    result_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    domain_supported_cols = [
        "family",
        "formula",
        "n",
        "Tg",
        "ad_ratio_n",
        "ad_ratio_Tg",
        "ad_ratio_max",
        "hull_margin_n",
        "hull_margin_Tg",
        "hull_margin_min",
        "global_pareto",
        "ntg_overlap",
    ]
    front_cols = [
        "family",
        "formula",
        "n",
        "Tg",
        "ad_ratio_max",
        "hull_margin_min",
        "global_pareto",
        "ntg_overlap",
    ]
    global_cols = [
        "family",
        "formula",
        "n",
        "Tg",
        "ad_ratio_max",
        "hull_margin_min",
        "ntg_overlap",
    ]
    datasets["domain_supported"][domain_supported_cols].to_csv(
        result_dir / "strict_ntg_domain_supported_candidates.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )
    datasets["family_front"][front_cols].to_csv(
        result_dir / "strict_ntg_family_pareto.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )
    datasets["global_front"][global_cols].to_csv(
        result_dir / "strict_ntg_global_pareto.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )
    historical_projection.to_csv(
        result_dir / "model_completed_historical_ntg_projections.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )
    summary = build_summary(datasets)
    summary.to_csv(
        result_dir / "strict_family_summary.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )

    dataset_sources = {
        prop: {
            split: {
                "path": project_relative(
                    data_path(project_root, prop, split), project_root
                ),
                "sha256": sha256(data_path(project_root, prop, split)),
            }
            for split in ("train", "test")
        }
        for prop in PROPERTIES
    }
    runner_path = Path(__file__).resolve()
    unmatched_prefix = "no_exact_match_in_n_or_Tg_datasets@"
    global_overlap = datasets["global_front"]["ntg_overlap"].astype(str)
    matched_count = int((~global_overlap.str.startswith(unmatched_prefix)).sum())
    metadata = {
        "method": "strict_ternary_ntg_candidate_screening",
        "temporary_integration_audit": temporary_integration_audit,
        "families": {name: list(family) for name, family in FAMILIES.items()},
        "objectives": {"n": "maximize", "Tg": "maximize"},
        "units": {"n": "dimensionless", "Tg": "K"},
        "candidate_grid": {
            "step_atomic_fraction": GRID_STEP,
            "minimum_component_atomic_fraction": GRID_STEP,
            "strict_ternary": True,
        },
        "training_support": (
            "binary_and_ternary_train_compositions_within_parent_family"
        ),
        "composition_grouping_decimals": COMPOSITION_DECIMALS,
        "knn": {
            "k": K_NEIGHBORS,
            "threshold_percentile": KNN_PERCENTILE,
            "threshold_type": "empirical_training_distance_quantile",
        },
        "candidate_domain_rule": (
            "inside_n_knn_and_n_composition_hull_and_"
            "Tg_knn_and_Tg_composition_hull"
        ),
        "candidate_source": candidate_source,
        "formal_runner": {
            "path": project_relative(runner_path, project_root),
            "sha256": sha256(runner_path),
        },
        "n_Tg_dataset_sources": dataset_sources,
        "counts": {
            "domain_supported_candidates": int(
                len(datasets["domain_supported"])
            ),
            "family_pareto_points": int(len(datasets["family_front"])),
            "global_pareto_points": int(len(datasets["global_front"])),
        },
        "global_pareto_n_Tg_overlap": {
            "annotation_scope": "n_and_Tg_train_and_test_only",
            "applied_after_pareto_selection": True,
            "exact_match_count": matched_count,
            "no_exact_match_count": int(len(global_overlap) - matched_count),
            "composition_resolution": 10 ** (-COMPOSITION_DECIMALS),
        },
        "family_counts": {
            row["family"]: {
                "domain_supported_candidates": int(
                    row["domain_supported_candidates"]
                ),
                "family_pareto": int(row["family_pareto"]),
                "global_pareto": int(row["global_pareto"]),
            }
            for row in summary.to_dict("records")
        },
    }
    (result_dir / "run_summary.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return metadata


def validate_invariants(datasets: dict[str, pd.DataFrame]) -> None:
    """Validate method invariants that must hold for every valid run."""
    for frame_name in (
        "candidates",
        "domain_supported",
        "family_front",
        "global_front",
    ):
        frame = datasets[frame_name]
        if frame.empty:
            raise RuntimeError(f"{frame_name} is empty.")
    expected_candidates = 1176 * len(FAMILIES)
    if len(datasets["candidates"]) != expected_candidates:
        raise RuntimeError(
            f"Expected {expected_candidates} strict-ternary candidates, "
            f"found {len(datasets['candidates'])}."
        )
    for _, row in datasets["domain_supported"].iterrows():
        pairs = re.findall(
            r"([A-Z][a-z]?)(\d+(?:\.\d+)?)", str(row["formula"])
        )
        numbers = [float(number) for _, number in pairs]
        if not numbers:
            raise RuntimeError("A candidate formula could not be parsed.")
        minimum_at_percent = GRID_STEP * 100.0
        if (
            len(numbers) != 3
            or min(numbers) < minimum_at_percent - 1e-12
            or abs(sum(numbers) - 100.0) > 1e-6
        ):
            raise RuntimeError(
                "A domain-supported candidate violates strict ternary rules."
            )

    family_keys = set(
        zip(datasets["family_front"]["family"], datasets["family_front"]["formula"])
    )
    global_keys = set(
        zip(datasets["global_front"]["family"], datasets["global_front"]["formula"])
    )
    if not global_keys.issubset(family_keys):
        raise RuntimeError("The global Pareto front is not a subset of family fronts.")
    for frame_name in ("domain_supported", "family_front", "global_front"):
        values = datasets[frame_name][["n", "Tg"]].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise RuntimeError(f"{frame_name} contains non-finite predictions.")


def main() -> int:
    module_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        type=Path,
        default=module_root.parent,
        help="Main project root. Defaults to the parent of this module.",
    )
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        default=None,
        help=(
            "Generated candidate snapshot directory. Relative paths are resolved "
            "from the project root."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to this module's output directory.",
    )
    parser.add_argument(
        "--temporary-integration-audit",
        action="store_true",
        help="Mark run_summary.json as a temporary integration audit.",
    )
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    candidate_dir = args.candidate_dir
    if candidate_dir is None:
        candidate_dir = module_root / "output" / "generated_candidate_snapshots"
    elif not candidate_dir.is_absolute():
        candidate_dir = project_root / candidate_dir
    candidate_dir = candidate_dir.resolve()
    if not candidate_dir.is_dir():
        raise FileNotFoundError(
            f"Missing candidate snapshot directory: {candidate_dir}"
        )
    output_dir_arg = args.output_dir or module_root / "output"
    if not output_dir_arg.is_absolute():
        output_dir_arg = project_root / output_dir_arg
    output_dir = output_dir_arg.resolve()
    output_relative = project_relative(output_dir, project_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    elements = read_elements(project_root)
    candidate_source = validate_generation_manifest(project_root, candidate_dir)
    datasets = load_candidates(candidate_dir)
    known = build_known_index(project_root, elements)
    annotate_ntg_overlap(datasets, known, elements)
    validate_invariants(datasets)
    models = {
        prop: load_model(project_root, prop)
        for prop in PROPERTIES
    }
    historical_projection = completed_projection(project_root, models, elements)
    metadata = write_outputs(
        project_root,
        output_dir,
        datasets,
        historical_projection,
        candidate_source,
        args.temporary_integration_audit,
    )
    configure_plot_style()
    plot_screening_overview(output_dir, datasets)

    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"output={output_relative}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
