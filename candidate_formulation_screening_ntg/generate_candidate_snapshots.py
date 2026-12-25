"""Generate strict-ternary n/Tg candidate snapshots from project data and models."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import xgboost as xgb

from candidate_domain import (
    CompositionHull,
    KNNApplicabilityDomain,
    extract_family_support,
    format_formula,
    strict_ternary_grid,
)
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


MODULE_ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class PropertyBundle:
    name: str
    train: pd.DataFrame
    feature_columns: tuple[str, ...]
    model: xgb.XGBRegressor
    data_path: Path
    model_path: Path

    @classmethod
    def load(cls, project_root: Path, name: str) -> "PropertyBundle":
        data_path = project_root / "data" / "processed" / name / "train.csv"
        model_path = project_root / "outputs" / name / "models" / f"{name}_model.json"
        if not data_path.is_file() or not model_path.is_file():
            raise FileNotFoundError(f"Missing training data or model for {name}.")

        train = pd.read_csv(data_path)
        feature_columns = tuple(column for column in train.columns if column != name)
        model = xgb.XGBRegressor()
        model.load_model(str(model_path))
        model_features = tuple(model.get_booster().feature_names or ())
        if model_features != feature_columns:
            raise ValueError(f"{name} model features do not match its training table.")
        return cls(name, train, feature_columns, model, data_path, model_path)

    def predict(self, candidates: pd.DataFrame, family: Sequence[str]) -> np.ndarray:
        missing = set(family).difference(self.feature_columns)
        if missing:
            raise ValueError(f"{self.name} model is missing family elements: {sorted(missing)}")
        aligned = pd.DataFrame(
            np.zeros((len(candidates), len(self.feature_columns))),
            columns=self.feature_columns,
        )
        aligned.loc[:, list(family)] = candidates.loc[:, list(family)].to_numpy()
        return self.model.predict(aligned).astype(float)


def ordered_columns(family: Sequence[str]) -> list[str]:
    columns = [*family, "formula", *(f"pred_{name}" for name in PROPERTIES)]
    for name in PROPERTIES:
        columns.extend(
            [
                f"{name}_knn_mean_distance",
                f"{name}_knn_threshold",
                f"{name}_knn_distance_ratio",
                f"inside_{name}_ad",
                f"{name}_hull_max_violation",
                f"inside_{name}_hull",
            ]
        )
    return columns


def validate_snapshot(frame: pd.DataFrame, family: Sequence[str]) -> None:
    compositions = frame.loc[:, list(family)].to_numpy(dtype=float)
    if len(frame) != 1176:
        raise ValueError(f"Expected 1176 strict-ternary candidates, found {len(frame)}.")
    if not np.isfinite(frame.select_dtypes(include=[np.number]).to_numpy()).all():
        raise ValueError("Candidate snapshot contains non-finite numeric values.")
    if not np.allclose(compositions.sum(axis=1), 1.0, atol=1e-12, rtol=0.0):
        raise ValueError("Candidate compositions do not sum to one.")
    if (compositions < GRID_STEP - 1e-12).any():
        raise ValueError("Candidate snapshot contains a non-strict ternary composition.")
    if frame.loc[:, list(family)].round(COMPOSITION_DECIMALS).duplicated().any():
        raise ValueError("Candidate snapshot contains duplicate compositions.")
    expected_formula = frame.apply(lambda row: format_formula(row, family), axis=1)
    if not expected_formula.equals(frame["formula"]):
        raise ValueError("Formula labels do not match the numeric compositions.")


def generate_family(
    family: Sequence[str],
    bundles: dict[str, PropertyBundle],
) -> tuple[pd.DataFrame, dict[str, dict[str, float | int]]]:
    candidates = strict_ternary_grid(family, GRID_STEP)
    candidates["formula"] = candidates.apply(
        lambda row: format_formula(row, family),
        axis=1,
    )
    metadata: dict[str, dict[str, float | int]] = {}

    for name, bundle in bundles.items():
        support, support_metadata = extract_family_support(
            train=bundle.train,
            feature_columns=bundle.feature_columns,
            family=family,
            decimals=COMPOSITION_DECIMALS,
            zero_tolerance=ZERO_TOLERANCE,
        )
        knn = KNNApplicabilityDomain.fit(
            support=support,
            k=K_NEIGHBORS,
            percentile=KNN_PERCENTILE,
            quantile_method=KNN_QUANTILE_METHOD,
        )
        hull = CompositionHull.fit(
            support=support,
            rank_tolerance=HULL_RANK_TOLERANCE,
            membership_tolerance=HULL_MEMBERSHIP_TOLERANCE,
        )
        candidates[f"pred_{name}"] = bundle.predict(candidates, family)

        knn_result = knn.evaluate(candidates.loc[:, list(family)])
        hull_result = hull.evaluate(candidates.loc[:, list(family)])
        for column in (
            "knn_mean_distance",
            "knn_threshold",
            "knn_distance_ratio",
        ):
            candidates[f"{name}_{column}"] = knn_result[column].to_numpy()
        candidates[f"inside_{name}_ad"] = knn_result["inside_ad"].to_numpy()
        candidates[f"{name}_hull_max_violation"] = hull_result[
            "hull_max_violation"
        ].to_numpy()
        candidates[f"inside_{name}_hull"] = hull_result["inside_hull"].to_numpy()

        metadata[name] = {
            **support_metadata,
            "knn_k": K_NEIGHBORS,
            "knn_percentile": KNN_PERCENTILE,
            "knn_threshold": knn.threshold,
            "hull_vertex_count": hull.vertex_count,
        }

    candidates = candidates.loc[:, ordered_columns(family)]
    validate_snapshot(candidates, family)
    return candidates, metadata


def project_relative(path: Path, project_root: Path) -> str:
    return path.resolve().relative_to(project_root.resolve()).as_posix()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=MODULE_ROOT.parent)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=MODULE_ROOT / "output" / "generated_candidate_snapshots",
        help="Output directory. Relative paths are resolved from the project root.",
    )
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir
    output_dir = output_dir.resolve()
    if not output_dir.is_relative_to(project_root):
        raise ValueError("The output directory must be inside the project root.")
    relative_output = project_relative(output_dir, project_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    bundles = {name: PropertyBundle.load(project_root, name) for name in PROPERTIES}
    family_metadata = {}
    snapshot_paths = {}
    for family_name, family in FAMILIES.items():
        snapshot, metadata = generate_family(family, bundles)
        path = output_dir / f"candidates_{family_name}.csv"
        snapshot.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
        family_metadata[family_name] = metadata
        snapshot_paths[family_name] = path

    source_hashes = {
        name: {
            "train": {
                "path": project_relative(bundle.data_path, project_root),
                "sha256": sha256(bundle.data_path),
            },
            "model": {
                "path": project_relative(bundle.model_path, project_root),
                "sha256": sha256(bundle.model_path),
            },
        }
        for name, bundle in bundles.items()
    }
    code_paths = [
        MODULE_ROOT / "screening_settings.py",
        MODULE_ROOT / "candidate_domain.py",
        Path(__file__),
        project_root / "environment.yml",
    ]
    manifest = {
        "method": "strict_ternary_ntg_candidate_snapshot",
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
        "knn": {
            "k": K_NEIGHBORS,
            "percentile": KNN_PERCENTILE,
            "quantile_method": KNN_QUANTILE_METHOD,
            "distance": "euclidean_raw_atomic_fraction",
        },
        "hull": {
            "coordinate_system": "first_two_parent_family_atomic_fractions",
            "rank_tolerance": HULL_RANK_TOLERANCE,
            "membership_tolerance": HULL_MEMBERSHIP_TOLERANCE,
        },
        "family_property_metadata": family_metadata,
        "sources": source_hashes,
        "code": {
            project_relative(path, project_root): sha256(path)
            for path in code_paths
        },
        "snapshots": {
            family: {
                "path": project_relative(path, project_root),
                "sha256": sha256(path),
            }
            for family, path in snapshot_paths.items()
        },
    }
    manifest_path = output_dir / "generation_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    result = {
        "output": relative_output,
        "families": list(FAMILIES),
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
