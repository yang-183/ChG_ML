"""Main preprocessing pipeline."""
import logging
import os
import pandas as pd
from .common import (basic_preprocessing, filter_chalcogen_containing,
                     filter_sum_to_one, round_composition,
                     normalize_composition, dedup_by_formula, assert_comp_sanity,
                     export_element_stats, export_element_whitelist)
from .iqr import iqr_filter
from .rare_elements import iterative_rare_filter
from .stratify import stratified_split


logger = logging.getLogger(__name__)


def _log_stage_count(stage, before, after):
    logger.info(f"[{stage}] {before} -> {after} samples")


def preprocess_property(data_path, target_col, iqr_k, iqr_space, training_space,
                        seed=2024, rare_min_count=10, output_dir=None):
    """Full preprocessing pipeline."""
    # Create output directory first before any file writes
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Load data
    df = pd.read_csv(data_path)
    comp_cols = [c for c in df.columns if c != target_col]
    _log_stage_count("load_data", len(df), len(df))

    # Step 1: Basic preprocessing
    df = basic_preprocessing(df, target_col, comp_cols)

    # Keep only chalcogen-containing compositions before downstream filtering
    before = len(df)
    df = filter_chalcogen_containing(df, comp_cols)
    _log_stage_count("chalcogen_filter", before, len(df))

    # Step 2: Check composition sanity
    before = len(df)
    assert_comp_sanity(df, comp_cols)
    _log_stage_count("comp_sanity", before, len(df))

    # Step 3: Filter sum to one
    df = filter_sum_to_one(df, comp_cols)

    # Step 4: Round composition
    before = len(df)
    df = round_composition(df, comp_cols, ndigits=3)
    _log_stage_count("round_composition", before, len(df))

    # Step 5: IQR filtering
    df = iqr_filter(df, target_col, k=iqr_k, space=iqr_space)

    # Step 6: Deduplication
    df = dedup_by_formula(df, comp_cols, target_col)

    # Step 7: Normalize composition
    before = len(df)
    df = normalize_composition(df, comp_cols)
    _log_stage_count("normalize_composition", before, len(df))

    # Step 8: Export element stats before rare filtering
    if output_dir:
        before = len(df)
        export_element_stats(df, comp_cols, os.path.join(output_dir, "element_stats_before_filter.csv"))
        _log_stage_count("export_element_stats", before, len(df))

    # Step 9: Rare element filtering
    before = len(df)
    df, comp_cols = iterative_rare_filter(df, comp_cols, min_count=rare_min_count)
    _log_stage_count("rare_filter", before, len(df))

    # Step 10: Export final whitelist
    if output_dir:
        before = len(df)
        export_element_whitelist(comp_cols, os.path.join(output_dir, "element_whitelist.csv"))
        _log_stage_count("export_whitelist", before, len(df))

    # Step 11: Train/test split
    before = len(df)
    df_train, df_test = stratified_split(df, target_col, training_space, seed)
    logger.info(
        f"[stratified_split] {before} -> {len(df_train)} train + "
        f"{len(df_test)} test samples"
    )

    # Export processed data
    if output_dir:
        # Export complete processed dataset (before split)
        df.to_csv(os.path.join(output_dir, "processed_complete.csv"), index=False)
        # Export train/test splits
        df_train.to_csv(os.path.join(output_dir, "train.csv"), index=False)
        df_test.to_csv(os.path.join(output_dir, "test.csv"), index=False)
        _log_stage_count("export_processed_csvs", len(df), len(df))

    return df_train, df_test, comp_cols
