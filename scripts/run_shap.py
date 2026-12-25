"""Run SHAP analysis for a single property."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils.path_display import display_path, install_relative_diagnostics

install_relative_diagnostics()

from src.shap_analysis.analyzer import ShapAnalyzer
from config.property_config import PROPERTY_CONFIGS
import pandas as pd
import numpy as np
import xgboost as xgb
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--property", required=True, choices=list(PROPERTY_CONFIGS.keys()))
    parser.add_argument("--skip-shapiq", action="store_true", help="Skip ShapIQ analysis")
    parser.add_argument(
        "--shapiq-orders",
        nargs="+",
        type=int,
        default=[3],
        choices=[3],
        help="Paper-aligned SHAP-IQ interaction order. This release supports third-order analysis only.",
    )
    args = parser.parse_args()

    cfg = PROPERTY_CONFIGS[args.property]
    data_dir = os.path.join("data", "processed", args.property)
    model_dir = os.path.join("outputs", args.property, "models")
    output_dir = os.path.join("outputs", args.property)

    # Load test data and model
    df_test = pd.read_csv(os.path.join(data_dir, "test.csv"))
    X_test = df_test.drop(columns=[cfg["target_col"]])
    model = xgb.Booster()
    model.load_model(os.path.join(model_dir, f"{args.property}_model.json"))

    # Run SHAP analysis
    analyzer = ShapAnalyzer(model, X_test, args.property, output_dir)
    print(f"Running SHAP analysis for {args.property}...")
    shap_values, explainer = analyzer.run_shap_analysis()

    # Create shap_summary_df for network plot
    mean_abs = np.abs(shap_values).mean(axis=0)
    shap_summary_df = pd.DataFrame({
        'feature': X_test.columns.tolist(),
        'importance': mean_abs
    })

    print(f"Running SHAP interaction analysis...")
    shap_interaction_values = analyzer.run_shap_interaction_analysis()
    network_result = analyzer.plot_element_interaction_network(
        shap_interaction_values,
        shap_summary_df,
        top_k=20,
    )
    if not network_result:
        raise RuntimeError("Required pairwise SHAP network artifact was not created")

    # Plot interaction heatmaps
    print(f"Plotting interaction heatmaps...")
    comp_cols = X_test.columns.tolist()
    if not analyzer.plot_interaction_heatmaps(shap_interaction_values, comp_cols):
        raise RuntimeError("Required SHAP interaction heatmap artifacts were not created")

    # Plot combined SHAP visualization
    print(f"Plotting combined SHAP visualization...")
    if not analyzer.plot_combined_shap(shap_values, comp_cols):
        raise RuntimeError("Required combined SHAP artifact was not created")

    if not args.skip_shapiq:
        print(f"Running ShapIQ analysis...")
        analyzer.run_shapiq_analysis(
            orders=args.shapiq_orders,
            top_k=5,
            shap_summary_df=shap_summary_df,
            max_samples=300,
        )
    else:
        print(f"Skipping ShapIQ analysis (--skip-shapiq flag set)")

    print("Refreshing cross-property interaction presence heatmaps...")
    analyzer.refresh_cross_property_interaction_presence_heatmaps()

    print(f"Analysis complete. Results saved to {display_path(output_dir)}")


if __name__ == "__main__":
    main()
