"""Run preprocessing for a single property."""
import sys
import os
import logging
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils.path_display import install_relative_diagnostics

install_relative_diagnostics()

from src.preprocessing.pipeline import preprocess_property
from config.property_config import PROPERTY_CONFIGS
import argparse


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser()
    parser.add_argument("--property", required=True, choices=list(PROPERTY_CONFIGS.keys()))
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()

    cfg = PROPERTY_CONFIGS[args.property]
    data_path = os.path.join("data", "raw", cfg["data_filename"])
    output_dir = os.path.join("data", "processed", args.property)

    print(f"Preprocessing {args.property}...")
    df_train, df_test, comp_cols = preprocess_property(
        data_path=data_path,
        target_col=cfg["target_col"],
        iqr_k=cfg["iqr_k"],
        iqr_space=cfg["iqr_space"],
        training_space=cfg["training_space"],
        seed=args.seed,
        output_dir=output_dir
    )
    print(f"Train: {len(df_train)}, Test: {len(df_test)}, Features: {len(comp_cols)}")


if __name__ == "__main__":
    main()
