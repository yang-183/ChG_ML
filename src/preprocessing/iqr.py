"""IQR outlier filtering."""
import numpy as np
import pandas as pd
import logging


def iqr_filter(df, target_col, k, space, eps=1e-10):
    """IQR outlier removal in original or log10 space."""
    logger = logging.getLogger(__name__)
    initial_count = len(df)
    y = df[target_col].values

    if space == "log10":
        y_transform = np.log10(y + eps)
    else:
        y_transform = y

    q1, q3 = np.percentile(y_transform, [25, 75])
    iqr = q3 - q1
    low, high = q1 - k * iqr, q3 + k * iqr

    if space == "log10":
        mask = (y_transform >= low) & (y_transform <= high)
    else:
        mask = (y >= low) & (y <= high)

    df_filtered = df[mask].copy()
    removed = initial_count - len(df_filtered)

    logger.info(f"[iqr_filter] {initial_count} → {len(df_filtered)} samples (removed {removed} outliers, k={k}, space={space})")
    return df_filtered
