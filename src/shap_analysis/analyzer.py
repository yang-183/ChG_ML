"""SHAP and ShapIQ analysis."""
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import networkx as nx
import os
import sys
from typing import Optional, Dict, Any, List, Tuple
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.utils.shapiq_compat import apply_shapiq_patches
from src.utils.path_display import display_path, sanitize_text


class ShapAnalyzer:
    def __init__(self, model, X_test, property_name, output_dir):
        self.model = model
        self.X_test = X_test
        self.property_name = property_name
        self.output_dir = output_dir
        self.dpi = 300
        self.img_format = 'jpg'

        # Set Arial font
        plt.rcParams['font.family'] = 'Arial'

    def run_shap_analysis(self):
        """Run SHAP global analysis."""
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(self.X_test)

        # Save SHAP values to plots/shap/data
        shap_data_dir = os.path.join(self.output_dir, "plots", "shap", "data")
        os.makedirs(shap_data_dir, exist_ok=True)
        np.savez(os.path.join(shap_data_dir, "shap_values.npz"),
                 shap_values=shap_values,
                 feature_names=self.X_test.columns.tolist(),
                 base_value=explainer.expected_value)

        # Feature importance
        mean_abs = np.abs(shap_values).mean(axis=0)
        df_imp = pd.DataFrame({"feature": self.X_test.columns, "importance": mean_abs})
        df_imp = df_imp.sort_values("importance", ascending=False)
        df_imp.to_csv(os.path.join(shap_data_dir, "feature_importance.csv"), index=False)

        return shap_values, explainer

    def plot_shap_summary(self, shap_values):
        """Legacy hook retained for compatibility.

        The project now uses the integrated `combined.jpg` figure as the
        primary SHAP visualization, so standalone bar/beeswarm plots are
        intentionally no longer generated here.
        """
        print("[SHAP] Skipping legacy standalone bar/beeswarm summary plots")

    def run_shap_interaction_analysis(self):
        """Run SHAP interaction analysis."""
        print("Computing SHAP interaction values...")
        explainer = shap.TreeExplainer(self.model)
        shap_interaction_values = explainer.shap_interaction_values(self.X_test)

        # Save interaction values to plots/shap/data
        interaction_dir = os.path.join(self.output_dir, "plots", "shap", "data")
        os.makedirs(interaction_dir, exist_ok=True)
        np.savez(os.path.join(interaction_dir, "shap_interaction_values.npz"),
                 shap_interaction_values=shap_interaction_values,
                 feature_names=self.X_test.columns.tolist())

        print(f"SHAP interaction values saved to {display_path(interaction_dir)}")
        return shap_interaction_values

    def plot_element_interaction_network(self, shap_interaction_values, shap_summary_df, top_k=20):
        """Plot element interaction network - wrapper for baseline function."""
        from src.shap_analysis.elements_network import plot_element_interaction_network_all

        # Calculate mean absolute interaction
        G_abs = np.abs(shap_interaction_values).mean(axis=0)
        feature_names = self.X_test.columns.tolist()
        comp_cols = feature_names  # All features are composition columns

        expected_path = os.path.join(
            self.output_dir,
            "plots",
            "shap",
            "interactions",
            "element_interaction_top20_network.jpg",
        )
        try:
            os.remove(expected_path)
        except FileNotFoundError:
            pass

        result = plot_element_interaction_network_all(
            G_abs=G_abs,
            shap_summary_df=shap_summary_df,
            feature_names=feature_names,
            comp_cols=comp_cols,
            output_dir=self.output_dir,
            dpi=600,
            top_k_edges=top_k
        )
        if not result:
            try:
                os.remove(expected_path)
            except FileNotFoundError:
                pass
            raise RuntimeError("Required pairwise SHAP network artifact was not created")
        return result

    def run_shapiq_analysis(self, orders=None, top_k=5, shap_summary_df=None, max_samples=300):
        """Run ShapIQ high-order interaction analysis.

        Args:
            max_samples: Max samples for ShapIQ computation. If test set is larger,
                         a random sample is drawn. Default 300.
        """
        if orders is None:
            orders = [3]
        orders = list(orders)
        unsupported_orders = [order for order in orders if order != 3]
        if unsupported_orders:
            raise ValueError(
                "This paper-aligned release supports SHAP-IQ order=3 only; "
                f"got unsupported orders: {unsupported_orders}"
            )

        shapiq_dir = os.path.join(self.output_dir, "plots", "shap", "shapiq")
        os.makedirs(shapiq_dir, exist_ok=True)

        output_paths = {}
        for order in orders:
            report_path = os.path.join(shapiq_dir, f"order{order}_top{top_k}.csv")
            network_path = os.path.join(
                shapiq_dir,
                f"order{order}_top{top_k}_interaction_network.jpg",
            )
            output_paths[order] = (report_path, network_path)
            for path in output_paths[order]:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass

        if not apply_shapiq_patches():
            raise RuntimeError("SHAP-IQ compatibility patch could not be applied")

        try:
            import shapiq
            from shapiq.explainer import TreeExplainer as ShapIQExplainer
            import xgboost as xgb
        except ImportError as exc:
            raise RuntimeError("SHAP-IQ is required for the paper-aligned workflow") from exc

        # Convert Booster to sklearn wrapper via save/load
        if isinstance(self.model, xgb.Booster):
            print("Converting XGBoost Booster for ShapIQ...")
            tmp_path = os.path.join(shapiq_dir, "temp_model.json")
            try:
                self.model.save_model(tmp_path)
                model_for_shapiq = xgb.XGBRegressor()
                model_for_shapiq.load_model(tmp_path)
            finally:
                try:
                    os.remove(tmp_path)
                except FileNotFoundError:
                    pass
        else:
            model_for_shapiq = self.model

        for order in orders:
            report_path, expected_network_path = output_paths[order]
            try:
                from shapiq import TreeExplainer
                explainer = TreeExplainer(
                    model=model_for_shapiq,
                    index="k-SII",
                    min_order=order,
                    max_order=order
                )

                # Convert X_test to numpy array and ensure feature names are strings
                X_array = self.X_test.values if hasattr(self.X_test, 'values') else self.X_test
                feature_names = [str(f) for f in self.X_test.columns.tolist()]

                # Apply sample cap to keep computation tractable
                n_total = len(X_array)
                if n_total > max_samples:
                    rng = np.random.default_rng(2024)
                    idx = rng.choice(n_total, size=max_samples, replace=False)
                    idx.sort()
                    X_array = X_array[idx]
                    print(f"Computing ShapIQ order-{order} for {max_samples}/{n_total} samples (random sample, seed=2024)...")
                else:
                    print(f"Computing ShapIQ order-{order} for {n_total} samples...")

                all_ivs = []
                total = len(X_array)
                for i in range(total):
                    x_sample = X_array[i]  # Pass single sample, not slice
                    iv = explainer.explain(x_sample)
                    all_ivs.append(iv)
                    if (i + 1) % 10 == 0 or (i + 1) == total:
                        pct = (i + 1) / total
                        bar_len = 30
                        filled = int(bar_len * pct)
                        bar = "#" * filled + "-" * (bar_len - filled)
                        print(f"  [ShapIQ Order-{order}] |{bar}| {i+1}/{total} ({pct*100:.0f}%)", flush=True)

                mean_abs_values = np.mean(
                    np.abs(np.stack([iv.values for iv in all_ivs], axis=0)),
                    axis=0
                )
                mean_abs_interactions = [
                    (k, float(mean_abs_values[index]))
                    for k, index in all_ivs[0].interaction_lookup.items()
                    if len(k) == order
                ]
                sorted_inter = sorted(
                    mean_abs_interactions,
                    key=lambda x: x[1], reverse=True
                )[:top_k]

                # Convert feature indices to names
                df_inter = pd.DataFrame([
                    {"rank": i+1,
                     "features": tuple([feature_names[idx] for idx in k]),
                     "value": v,
                     "abs_value": abs(v)}
                    for i, (k, v) in enumerate(sorted_inter)
                ])
                df_inter.to_csv(report_path, index=False)
                print(f"ShapIQ order-{order} completed")

                # Plot network immediately after computing
                from src.shap_analysis.shapiq_network import plot_shapiq_network

                network_path = plot_shapiq_network(
                    sorted_interactions=sorted_inter,
                    feature_names=feature_names,
                    order=order,
                    top_k=top_k,
                    output_dir=shapiq_dir,
                    shap_summary_df=shap_summary_df,
                    dpi=600
                )
                if not network_path or not os.path.exists(network_path):
                    raise RuntimeError(
                        f"SHAP-IQ order-{order} network artifact was not created"
                    )
                print(f"ShapIQ order-{order} network plot saved")


            except Exception as e:
                for path in (report_path, expected_network_path):
                    try:
                        os.remove(path)
                    except FileNotFoundError:
                        pass
                print(f"ShapIQ order-{order} failed: {sanitize_text(e)}")
                raise RuntimeError(f"SHAP-IQ order-{order} analysis failed") from e

    def plot_interaction_heatmaps(self, shap_interaction_values, comp_cols):
        """Plot interaction heatmaps using baseline functions."""
        from src.visualization.shap_plots import (
            plot_element_interaction_heatmap_all,
            plot_element_interaction_heatmap_topk
        )

        # Calculate mean absolute interaction
        G_abs = np.abs(shap_interaction_values).mean(axis=0)
        feature_names = self.X_test.columns.tolist()

        # Create output directory
        heatmap_dir = os.path.join(self.output_dir, "plots", "shap", "interactions")
        os.makedirs(heatmap_dir, exist_ok=True)

        output_paths = [
            os.path.join(heatmap_dir, "element_interaction_heatmap.jpg"),
            os.path.join(heatmap_dir, "element_interaction_top15_heatmap.jpg"),
        ]
        for path in output_paths:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass

        try:
            all_ok = plot_element_interaction_heatmap_all(
                G_abs, feature_names, comp_cols, output_paths[0]
            )
            topk_ok = plot_element_interaction_heatmap_topk(
                G_abs, feature_names, comp_cols, output_paths[1], k=15
            )
        except Exception:
            for path in output_paths:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
            raise

        if not all_ok or not topk_ok:
            for path in output_paths:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
            raise RuntimeError("Required SHAP interaction heatmap artifacts were not created")
        return True

    def plot_combined_shap(self, shap_values, comp_cols):
        """Plot combined SHAP visualization."""
        from src.visualization.combined_plot import plot_all_elements_combined
        from config.property_config import PROPERTY_CONFIGS

        cfg = PROPERTY_CONFIGS.get(self.property_name, {})
        display_name = cfg.get("display_name", self.property_name.replace('_', ' '))

        # Create shap summary dataframe
        mean_abs = np.abs(shap_values).mean(axis=0)
        shap_summary_df = pd.DataFrame({
            'feature': self.X_test.columns.tolist(),
            'importance': mean_abs
        })

        # Create output directory
        combined_dir = os.path.join(self.output_dir, "plots", "shap", "elements")
        os.makedirs(combined_dir, exist_ok=True)
        output_path = os.path.join(combined_dir, "combined.jpg")
        try:
            os.remove(output_path)
        except FileNotFoundError:
            pass

        # Plot combined figure
        bottom_margin = 0.12 if self.property_name == "Tg" else 0.08
        result = plot_all_elements_combined(
            shap_values=shap_values,
            X_shap=self.X_test,
            shap_summary_df=shap_summary_df,
            feature_names=self.X_test.columns.tolist(),
            comp_cols=comp_cols,
            output_path=output_path,
            property_name=display_name,
            bottom_margin=bottom_margin,
        )
        if not result:
            try:
                os.remove(output_path)
            except FileNotFoundError:
                pass
            raise RuntimeError("Required combined SHAP artifact was not created")
        return output_path

    def refresh_cross_property_interaction_presence_heatmaps(self):
        """Refresh the cross-property SHAP/ShapIQ presence summary figure."""
        from src.shap_analysis.interaction_presence_heatmaps import (
            generate_interaction_presence_heatmaps,
        )

        return generate_interaction_presence_heatmaps()
