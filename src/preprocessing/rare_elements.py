"""Rare element filtering."""
import pandas as pd
import logging


def iterative_rare_filter(df, comp_cols, min_count=10):
    """Iteratively remove rare elements (count < min_count)."""
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info(f"[rare_filter] Starting iterative rare element filtering")
    logger.info(f"[rare_filter] Initial: {len(df)} samples, {len(comp_cols)} elements, min_count={min_count}")
    logger.info("=" * 60)

    iteration = 0
    while True:
        iteration += 1
        nonzero_count = (df[comp_cols] > 0).sum(axis=0)
        rare_cols = nonzero_count[nonzero_count < min_count].index.tolist()

        logger.info(f"[rare_filter] Iteration {iteration}: {len(df)} samples, {len(comp_cols)} elements")

        if not rare_cols:
            logger.info(f"[rare_filter] No rare elements found. Filtering complete.")
            break

        logger.info(f"[rare_filter] Found {len(rare_cols)} rare elements: {', '.join([f'{c}({int(nonzero_count[c])})' for c in rare_cols[:5]])}")

        # Remove rows containing any rare element
        mask = (df[rare_cols] <= 0).all(axis=1)
        df = df[mask].copy()

        # Drop rare element columns
        df = df.drop(columns=rare_cols)
        comp_cols = [c for c in comp_cols if c not in rare_cols]

    logger.info(f"[rare_filter] Final: {len(df)} samples, {len(comp_cols)} elements")
    logger.info("=" * 60)
    return df, comp_cols
