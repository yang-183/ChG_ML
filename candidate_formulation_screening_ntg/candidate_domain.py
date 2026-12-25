"""Composition-grid and data-domain calculations for candidate snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from sklearn.neighbors import NearestNeighbors


def strict_ternary_grid(family: Sequence[str], step: float) -> pd.DataFrame:
    """Generate all positive ternary compositions on an integer simplex grid."""
    if len(family) != 3:
        raise ValueError("A strict ternary grid requires exactly three elements.")
    units = round(1.0 / step)
    if not isclose(units * step, 1.0, abs_tol=1e-12):
        raise ValueError("The grid step must divide one exactly.")

    rows = [
        (first, second, units - first - second)
        for first in range(1, units - 1)
        for second in range(1, units - first)
    ]
    values = np.asarray(rows, dtype=float) / units
    return pd.DataFrame(values, columns=list(family)).round(12)


def format_formula(composition: pd.Series, family: Sequence[str]) -> str:
    """Format an atomic-fraction row as an integer at.% formula."""
    return "".join(
        f"{element}{int(round(float(composition[element]) * 100.0))}"
        for element in family
    )


def extract_family_support(
    train: pd.DataFrame,
    feature_columns: Sequence[str],
    family: Sequence[str],
    decimals: int,
    zero_tolerance: float,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Extract normalized binary and ternary support from one property train set."""
    family = tuple(family)
    missing = set(family).difference(feature_columns)
    if missing:
        raise ValueError(f"Family elements are absent from the model features: {sorted(missing)}")

    features = train.loc[:, list(feature_columns)].astype(float)
    values = features.to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Training compositions contain non-finite values.")
    if (values < -zero_tolerance).any():
        raise ValueError("Training compositions contain negative values.")

    active = np.abs(values) > zero_tolerance
    family_mask = np.asarray([column in family for column in feature_columns])
    inside_count = active[:, family_mask].sum(axis=1)
    outside_count = active[:, ~family_mask].sum(axis=1)
    selected = (outside_count == 0) & (inside_count >= 2) & (inside_count <= 3)

    support_rows = features.loc[selected, list(family)].copy()
    if support_rows.empty:
        raise ValueError(f"No binary or ternary training support was found for {family}.")
    sums = support_rows.sum(axis=1).to_numpy()
    if not np.allclose(sums, 1.0, atol=1e-8, rtol=0.0):
        raise ValueError("Training support compositions do not sum to one.")

    normalized = support_rows.div(sums, axis=0)
    key_columns = [f"_key_{element}" for element in family]
    grouped = normalized.copy()
    grouped[key_columns] = normalized.round(decimals).to_numpy()
    support = (
        grouped.groupby(key_columns, sort=True, as_index=False)[list(family)]
        .median()
        .loc[:, list(family)]
    )
    support = support.div(support.sum(axis=1), axis=0).reset_index(drop=True)
    active_counts = (support.to_numpy() > zero_tolerance).sum(axis=1)
    metadata = {
        "selected_training_rows": int(len(support_rows)),
        "unique_support_compositions": int(len(support)),
        "binary_support_compositions": int((active_counts == 2).sum()),
        "ternary_support_compositions": int((active_counts == 3).sum()),
    }
    return support, metadata


@dataclass(frozen=True)
class KNNApplicabilityDomain:
    support: np.ndarray
    k: int
    threshold: float
    training_mean_distances: np.ndarray

    @classmethod
    def fit(
        cls,
        support: pd.DataFrame,
        k: int,
        percentile: float,
        quantile_method: str,
    ) -> "KNNApplicabilityDomain":
        values = support.to_numpy(dtype=float)
        if len(values) < k + 1:
            raise ValueError(f"At least {k + 1} support compositions are required for k={k}.")

        neighbors = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(values)
        distances, indices = neighbors.kneighbors(values)
        non_self = [
            row_distances[row_indices != row_index][:k]
            for row_index, (row_distances, row_indices) in enumerate(
                zip(distances, indices, strict=True)
            )
        ]
        training_mean = np.vstack(non_self).mean(axis=1)
        threshold = float(np.quantile(training_mean, percentile, method=quantile_method))
        if threshold <= 0.0:
            raise ValueError("The kNN applicability-domain threshold must be positive.")
        return cls(values, k, threshold, training_mean)

    def evaluate(self, candidates: pd.DataFrame) -> pd.DataFrame:
        values = candidates.to_numpy(dtype=float)
        distances, _ = NearestNeighbors(
            n_neighbors=self.k,
            metric="euclidean",
        ).fit(self.support).kneighbors(values)
        mean_distance = distances.mean(axis=1)
        return pd.DataFrame(
            {
                "knn_mean_distance": mean_distance,
                "knn_threshold": self.threshold,
                "knn_distance_ratio": mean_distance / self.threshold,
                "inside_ad": mean_distance <= self.threshold,
            }
        )


@dataclass(frozen=True)
class CompositionHull:
    equations: np.ndarray
    vertex_count: int
    tolerance: float

    @classmethod
    def fit(
        cls,
        support: pd.DataFrame,
        rank_tolerance: float,
        membership_tolerance: float,
    ) -> "CompositionHull":
        coordinates = support.iloc[:, :2].to_numpy(dtype=float)
        rank = np.linalg.matrix_rank(
            coordinates - coordinates.mean(axis=0),
            tol=rank_tolerance,
        )
        if rank != 2:
            raise ValueError(f"The ternary support has affine rank {rank}; expected 2.")
        hull = ConvexHull(coordinates)
        return cls(hull.equations.copy(), int(len(hull.vertices)), membership_tolerance)

    def evaluate(self, candidates: pd.DataFrame) -> pd.DataFrame:
        coordinates = candidates.iloc[:, :2].to_numpy(dtype=float)
        halfspace_values = (
            coordinates @ self.equations[:, :-1].T + self.equations[:, -1]
        )
        max_violation = halfspace_values.max(axis=1)
        return pd.DataFrame(
            {
                "hull_max_violation": max_violation,
                "inside_hull": max_violation <= self.tolerance,
            }
        )
