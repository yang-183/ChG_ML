"""Stratified train/test split."""
import numpy as np
import pandas as pd
import logging
from sklearn.model_selection import StratifiedShuffleSplit


def stratified_split(df, target_col, space, seed, eps=1e-10, test_size=0.2):
    """Q5 stratified split."""
    logger = logging.getLogger(__name__)
    y = df[target_col].values

    if space == "log10":
        y_strata = np.log10(y + eps)
    else:
        y_strata = y

    strata = pd.qcut(y_strata, q=5, labels=False, duplicates='drop')

    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(sss.split(df, strata))

    df_train = df.iloc[train_idx].copy()
    df_test = df.iloc[test_idx].copy()

    logger.info(f"[stratified_split] Train: {len(df_train)} samples, Test: {len(df_test)} samples (Q5 stratification, space={space})")
    return df_train, df_test
