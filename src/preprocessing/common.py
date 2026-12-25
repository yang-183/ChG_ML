"""Common preprocessing functions."""
import numpy as np
import pandas as pd
import logging

from src.utils.path_display import display_path


def basic_preprocessing(df, target_col, comp_cols):
    """Basic data cleaning."""
    logger = logging.getLogger(__name__)
    initial_count = len(df)

    df[comp_cols] = df[comp_cols].apply(pd.to_numeric, errors="coerce")
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df[comp_cols] = df[comp_cols].fillna(0.0)
    valid_mask = df[target_col].apply(lambda v: np.isfinite(v) and v > 0)
    df_clean = df[valid_mask].copy()

    logger.info(f"[basic_preprocessing] {initial_count} → {len(df_clean)} samples (dropped {initial_count - len(df_clean)})")
    return df_clean


def filter_chalcogen_containing(df, comp_cols, chalcogens=("S", "Se", "Te"), tol=1e-12):
    """Keep only rows containing at least one of S, Se, or Te."""
    logger = logging.getLogger(__name__)

    present = [el for el in chalcogens if el in comp_cols and el in df.columns]
    if not present:
        raise ValueError("None of the chalcogen columns S, Se, Te is present in the dataset.")

    chalcogen_sum = df[present].fillna(0.0).sum(axis=1)
    keep_mask = chalcogen_sum > tol
    filtered = df.loc[keep_mask].copy()
    logger.info(
        "[chalcogen_filter] %d -> %d samples (removed %d without S, Se or Te)",
        len(df),
        len(filtered),
        len(df) - len(filtered),
    )
    return filtered


def filter_sum_to_one(df, comp_cols, low=0.99, high=1.01):
    """Filter rows where composition sum is in [low, high]."""
    logger = logging.getLogger(__name__)
    comp_sum = df[comp_cols].sum(axis=1)
    mask = (comp_sum >= low) & (comp_sum <= high)
    df_filtered = df[mask].copy()

    ratio = len(df_filtered) / len(df) if len(df) > 0 else 0
    logger.info(f"[filter_sum_to_one] {len(df)} → {len(df_filtered)} samples ({ratio:.1%} kept, range=[{low},{high}])")
    return df_filtered


def round_composition(df, comp_cols, ndigits=3):
    """Round composition to n decimals."""
    logger = logging.getLogger(__name__)
    df_rounded = df.copy()
    df_rounded[comp_cols] = df_rounded[comp_cols].round(ndigits)
    logger.info(f"[round_composition] Rounded to {ndigits} decimals")
    return df_rounded


def normalize_composition(df, comp_cols):
    """Normalize composition to sum=1."""
    logger = logging.getLogger(__name__)
    comp_sum = df[comp_cols].sum(axis=1)
    comp_sum_safe = comp_sum.replace(0, np.nan)
    df[comp_cols] = df[comp_cols].div(comp_sum_safe, axis=0).fillna(0.0)

    # Check normalization quality
    new_sum = df[comp_cols].sum(axis=1)
    median_sum = new_sum.median()
    logger.info(f"[normalize_composition] Median sum after normalization: {median_sum:.6f}")
    return df


def dedup_by_formula(df, comp_cols, target_col):
    """Deduplicate by composition, taking median target."""
    logger = logging.getLogger(__name__)
    initial_count = len(df)
    df[comp_cols] = df[comp_cols].round(3)
    df_dedup = df.groupby(comp_cols, as_index=False)[target_col].median()
    logger.info(f"[dedup_by_formula] {initial_count} → {len(df_dedup)} samples (removed {initial_count - len(df_dedup)} duplicates)")
    return df_dedup


def assert_comp_sanity(df, comp_cols, low=0.99, high=1.01):
    """Check composition sum sanity."""
    logger = logging.getLogger(__name__)
    sums = df[comp_cols].sum(axis=1)
    ratio = float(((sums >= low) & (sums <= high)).mean())
    median_sum = float(sums.median())
    logger.info(f"[comp_sanity] Median sum={median_sum:.6f}, in_range={ratio:.2%} (range=[{low},{high}])")
    if ratio < 0.95:
        logger.warning(f"[comp_sanity] >5% samples out of range, please check data")


def export_element_stats(df, comp_cols, output_path):
    """Export element statistics."""
    logger = logging.getLogger(__name__)
    nonzero_counts = (df[comp_cols] > 0).sum(axis=0)
    stats = pd.DataFrame({
        'element': comp_cols,
        'nonzero_count': nonzero_counts.values,
        'mean': df[comp_cols].mean().values,
        'std': df[comp_cols].std().values
    }).sort_values('nonzero_count', ascending=False)

    stats.to_csv(output_path, index=False)
    logger.info(f"[export_element_stats] Saved to {display_path(output_path)}")


def export_element_whitelist(comp_cols, output_path):
    """Export final element whitelist."""
    logger = logging.getLogger(__name__)
    whitelist = pd.DataFrame({'element': comp_cols})
    whitelist.to_csv(output_path, index=False)
    logger.info(
        f"[export_whitelist] {len(comp_cols)} elements saved to "
        f"{display_path(output_path)}"
    )
