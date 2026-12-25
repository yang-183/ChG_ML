"""Generate visualizations after training."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils.path_display import display_path, install_relative_diagnostics

install_relative_diagnostics()

from src.visualization import Visualizer
from config.property_config import PROPERTY_CONFIGS
import pandas as pd
import json
import pickle
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--property", required=True, choices=list(PROPERTY_CONFIGS.keys()))
    args = parser.parse_args()

    cfg = PROPERTY_CONFIGS[args.property]
    data_dir = os.path.join("data", "processed", args.property)
    model_dir = os.path.join("outputs", args.property, "models")

    # Load test data
    df_test = pd.read_csv(os.path.join(data_dir, "test.csv"))
    y_test = df_test[cfg["target_col"]]

    # Load predictions and metrics
    predictions = pd.read_csv(os.path.join(model_dir, "test_predictions.csv"))
    y_pred = predictions["predictions"].values

    with open(os.path.join(model_dir, "training_results.json"), "r") as f:
        results = json.load(f)
    metrics = results["test_metrics"]

    # Load evals_result if exists
    evals_result = None
    evals_path = os.path.join(model_dir, "evals_result.pkl")
    if os.path.exists(evals_path):
        with open(evals_path, "rb") as f:
            evals_result = pickle.load(f)

    # Create visualizer
    viz = Visualizer(output_dir=os.path.join("outputs", args.property))

    print(f"Generating visualizations for {args.property}...")

    # Generate plots
    viz.plot_target_distribution(y_test, args.property)
    print("Target distribution plot saved")

    viz.plot_prediction_vs_true(y_test.values, y_pred, args.property, metrics)
    print("Prediction vs true plot saved")

    if evals_result:
        viz.plot_training_curve(evals_result)
        print("Training curve plot saved")

    plot_dir = os.path.join("outputs", args.property, "plots")
    print(f"All visualizations saved to {display_path(plot_dir)}/")


if __name__ == "__main__":
    main()
