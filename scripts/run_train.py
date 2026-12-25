"""Run training for a single property."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils.path_display import display_path, install_relative_diagnostics

install_relative_diagnostics()

from src.training.trainer import XGBoostTrainer
from config.property_config import PROPERTY_CONFIGS
import pandas as pd
import argparse
import hashlib


def sha256_file(path):
    """Return the SHA-256 digest for a reproducibility-critical input."""
    digest = hashlib.sha256()
    with open(path, "rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--property", required=True, choices=list(PROPERTY_CONFIGS.keys()))
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--trials", type=int, default=800)
    args = parser.parse_args()

    cfg = PROPERTY_CONFIGS[args.property]
    data_dir = os.path.join("data", "processed", args.property)
    output_dir = os.path.join("outputs", args.property, "models")

    # Load preprocessed data
    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    target_col = cfg["target_col"]
    X_train = df_train.drop(columns=[target_col])
    y_train = df_train[target_col]
    X_test = df_test.drop(columns=[target_col])
    y_test = df_test[target_col]

    # Train
    trainer = XGBoostTrainer(
        args.property,
        cfg["training_space"],
        seed=args.seed,
        output_dir=output_dir,
    )
    print(f"Optimizing hyperparameters for {args.property}...")
    best_params, best_value, study = trainer.optimize_hyperparameters(X_train, y_train, args.trials)

    print(f"Evaluating CV stability...")
    cv_stability = trainer.evaluate_cv_stability(X_train, y_train, best_params)

    print(f"Training final model...")
    model, evals_result = trainer.train_final_model(X_train, y_train, best_params)

    print(f"Evaluating on train and test sets...")
    test_metrics = trainer.evaluate_model(model, X_train, y_train, X_test, y_test)

    input_hashes = {
        train_path.replace(os.sep, "/"): sha256_file(train_path),
        test_path.replace(os.sep, "/"): sha256_file(test_path),
        "environment.yml": sha256_file("environment.yml"),
    }
    trainer.save_model(
        model,
        study,
        output_dir,
        test_metrics,
        evals_result,
        cv_stability,
        input_hashes=input_hashes,
    )
    print(f"Model saved to {display_path(output_dir)}")


if __name__ == "__main__":
    main()
