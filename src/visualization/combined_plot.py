"""Combined SHAP plot - extracted from baseline."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import matplotlib.ticker as ticker
from matplotlib.patches import Rectangle
from typing import List, Optional
import shap
from shap.plots import beeswarm

from src.utils.path_display import display_path, sanitize_text


def get_element_importance_df(shap_summary_df, comp_cols, min_importance=0.0):
    """Get element importance dataframe sorted by importance."""
    elem_df = shap_summary_df[shap_summary_df['feature'].isin(comp_cols)].copy()
    elem_df = elem_df[elem_df['importance'] >= min_importance]
    elem_df = elem_df.sort_values('importance', ascending=False).reset_index(drop=True)
    total = elem_df['importance'].sum()
    elem_df['percentage'] = (elem_df['importance'] / total * 100) if total > 0 else 0
    return elem_df


def scale_feature_values(values: np.ndarray) -> np.ndarray:
    """Scale feature values to [0, 1] using robust percentiles for color mapping."""
    values = np.asarray(values, dtype=float)
    scaled = np.full(values.shape, 0.5, dtype=float)
    finite_mask = np.isfinite(values)
    if finite_mask.sum() == 0:
        return scaled

    valid = values[finite_mask]
    low, high = np.percentile(valid, [5, 95])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low = np.min(valid)
        high = np.max(valid)
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        scaled[finite_mask] = 0.5
        return scaled

    scaled[finite_mask] = np.clip((values[finite_mask] - low) / (high - low), 0.0, 1.0)
    return scaled


def build_publication_red_blue_cmap():
    """Red-purple-blue gradient tuned for publication-style SHAP plots."""
    return LinearSegmentedColormap.from_list(
        "publication_red_blue",
        [
            "#1E63B5",
            "#5B8FE3",
            "#8A63C7",
            "#C85BA7",
            "#D81B60",
        ],
        N=256,
    )


def _bold_axis_ticklabels(ax) -> None:
    """Apply consistent bold Arial styling to axis tick labels."""
    for tick_label in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        tick_label.set_fontweight("bold")
        tick_label.set_fontfamily("Arial")


def save_individual_subplots(shap_values: np.ndarray,
                              X_shap: pd.DataFrame,
                              shap_summary_df: pd.DataFrame,
                              feature_names: List[str],
                              comp_cols: List[str],
                              output_dir: str,
                              property_name: str = "Refractive index") -> bool:
    """Save bar, rose, and beeswarm plots individually."""
    import os
    try:
        from shap.plots import colors
        cmap = colors.red_blue
    except:
        import matplotlib.cm as cm
        cmap = cm.get_cmap('coolwarm')

    elem_df_sorted = get_element_importance_df(shap_summary_df, comp_cols, 0.0)
    if elem_df_sorted.empty:
        return False

    elem_df_sorted = elem_df_sorted.head(10)
    sorted_features = elem_df_sorted["feature"].tolist()
    sorted_shap_values = elem_df_sorted["importance"].values
    percentages = elem_df_sorted["percentage"].values
    num_vars = len(sorted_features)

    feature_idx_map = {name: i for i, name in enumerate(feature_names)}
    elem_indices = [feature_idx_map[f] for f in sorted_features if f in feature_idx_map]
    elem_shap_values = shap_values[:, elem_indices]
    elem_X = X_shap.iloc[:, elem_indices].copy()
    elem_X.columns = sorted_features

    rank_positions = np.linspace(1, 0, num_vars)
    bar_colors = cmap(rank_positions)

    # 1. Bar chart
    fig_bar, ax_bar = plt.subplots(figsize=(10, 8))
    ax_bar.barh(range(len(sorted_features)), sorted_shap_values, color=bar_colors, height=0.6)
    ax_bar.set_xlabel(f'Contribution for {property_name}', size=16, fontweight='bold')
    ax_bar.set_yticks(range(len(sorted_features)))
    ax_bar.set_yticklabels(sorted_features, fontsize=14, fontweight='bold')
    ax_bar.invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'shap_bar.jpg'), dpi=600, bbox_inches='tight')
    plt.close()

    # 2. Rose chart
    fig_rose, ax_rose = plt.subplots(figsize=(10, 10), subplot_kw={'projection': 'polar'})
    widths = (sorted_shap_values / sorted_shap_values.sum()) * 2 * np.pi
    base_length = 3.0
    fixed_increment = 0.4
    colored_ring_width = 1.6
    total_lengths = [base_length + i * fixed_increment for i in range(num_vars)]
    inner_heights = [max(0, tl - colored_ring_width) for tl in total_lengths]
    thetas = np.cumsum([0] + widths[:-1].tolist())
    inner_colors = ['#F0F0F0', '#FFFFFF'] * (num_vars // 2 + 1)
    ax_rose.bar(thetas, inner_heights, width=widths, color=inner_colors[:num_vars], align='edge', edgecolor='white', linewidth=1.5)
    ax_rose.bar(thetas, [colored_ring_width] * num_vars, width=widths, bottom=inner_heights, color=bar_colors, align='edge', edgecolor='white', linewidth=1.5)
    for i in range(num_vars):
        label_angle_rad = thetas[i] + widths[i] / 2
        label_radius = total_lengths[i] + 0.5
        ax_rose.text(label_angle_rad, label_radius, f'{percentages[i]:.1f}%', ha='center', va='center', fontsize=12, fontweight='bold')
    ax_rose.set_yticklabels([])
    ax_rose.set_xticklabels([])
    ax_rose.spines['polar'].set_visible(False)
    ax_rose.grid(False)
    ax_rose.set_theta_zero_location('N')
    ax_rose.set_theta_direction(-1)
    ax_rose.set_ylim(0, max(total_lengths) + 2)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'shap_rose.jpg'), dpi=600, bbox_inches='tight')
    plt.close()

    # 3. Beeswarm
    plt.figure(figsize=(10, 8))
    try:
        explanation = shap.Explanation(
            values=elem_shap_values,
            data=elem_X.values,
            feature_names=sorted_features
        )
        beeswarm(
            explanation,
            max_display=len(sorted_features),
            show=False,
            color=cmap,
            plot_size=None
        )
    except TypeError:
        shap.summary_plot(
            elem_shap_values,
            elem_X,
            show=False,
            max_display=len(sorted_features)
        )
    plt.gca().set_xlabel("SHAP Value", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'shap_beeswarm.jpg'), dpi=600, bbox_inches='tight')
    plt.close()

    print(f"Individual subplots saved: bar, rose, beeswarm")
    return True


def plot_all_elements_combined(shap_values: np.ndarray,
                                X_shap: pd.DataFrame,
                                shap_summary_df: pd.DataFrame,
                                feature_names: List[str],
                                comp_cols: List[str],
                                output_path: str,
                                property_name: str = "Refractive index",
                                bottom_margin: float = 0.08) -> bool:
    """
    Plot the integrated SHAP summary figure used by the project.

    This replaces the older bar + rose + beeswarm stitched layout for
    `combined.jpg` while keeping the original function signature so the
    rest of the SHAP pipeline remains unchanged.
    """
    try:
        elem_df_sorted = get_element_importance_df(
            shap_summary_df=shap_summary_df,
            comp_cols=comp_cols,
            min_importance=0.0,
        )
        if elem_df_sorted.empty:
            print("[SHAP] No contributing elements found, cannot plot combined figure")
            return False

        elem_df_sorted = elem_df_sorted.head(7).copy()
        print(f"[Combined Plot] Showing top {len(elem_df_sorted)} elements with publication summary layout")

        sorted_features = elem_df_sorted["feature"].tolist()
        sorted_shap_values = elem_df_sorted["importance"].values
        num_vars = len(sorted_features)

        feature_idx_map = {name: i for i, name in enumerate(feature_names)}
        elem_indices = [feature_idx_map[f] for f in sorted_features if f in feature_idx_map]
        elem_shap_values = shap_values[:, elem_indices]
        elem_X = X_shap.iloc[:, elem_indices].copy()
        elem_X.columns = sorted_features

        plt.rcParams["font.family"] = "Arial"
        plt.rcParams["font.size"] = 33
        plt.rcParams["font.weight"] = "bold"
        plt.rcParams["axes.labelsize"] = 39
        plt.rcParams["axes.labelweight"] = "bold"
        plt.rcParams["xtick.labelsize"] = 30
        plt.rcParams["ytick.labelsize"] = 36

        selected_df = elem_df_sorted.sort_values("importance", ascending=True).reset_index(drop=True)
        selected_features = selected_df["feature"].tolist()
        selected_indices = [sorted_features.index(f) for f in selected_features]
        selected_shap_values = elem_shap_values[:, selected_indices]
        selected_X = elem_X.loc[:, selected_features].copy()

        figure_width = 13.8
        figure_height = max(8.9, 0.82 * num_vars + 3.0)
        fig, ax_main = plt.subplots(figsize=(figure_width, figure_height))
        ax_top = ax_main.twiny()
        ax_top.set_zorder(0)
        ax_main.set_zorder(2)
        ax_top.patch.set_alpha(0.0)
        ax_main.patch.set_alpha(0.0)
        fig.subplots_adjust(left=0.12, right=0.75, top=0.80, bottom=0.17)
        fig.suptitle("Mean(|SHAP value|)", fontsize=36, fontweight="bold", y=0.96)

        cmap = build_publication_red_blue_cmap()
        rng = np.random.default_rng(2024)
        bar_color = "#E9BED0"

        y_positions = np.arange(num_vars)
        ax_main.set_yticks(y_positions)
        ax_main.set_yticklabels(selected_features, fontsize=36, fontweight="bold")

        ax_top.barh(
            y_positions,
            selected_df["importance"].to_numpy(),
            color=bar_color,
            alpha=0.75,
            height=0.78,
            zorder=0,
        )
        ax_top.set_xlabel("")
        ax_top.tick_params(axis="x", labelsize=30, pad=4)
        ax_top.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
        ax_top.grid(False)

        for row_idx, feature_name in enumerate(selected_features):
            feature_idx = selected_X.columns.get_loc(feature_name)
            shap_col = selected_shap_values[:, feature_idx]
            feature_col = selected_X.iloc[:, feature_idx].to_numpy(dtype=float, copy=False)
            color_values = scale_feature_values(feature_col)
            y_jitter = rng.normal(0.0, 0.10, size=len(shap_col))

            ax_main.scatter(
                shap_col,
                row_idx + y_jitter,
                c=color_values,
                cmap=cmap,
                vmin=0.0,
                vmax=1.0,
                s=26,
                alpha=0.92,
                linewidths=0,
                zorder=2,
            )

        ax_main.axvline(0.0, color="#8A8A8A", linewidth=1.8, alpha=0.95, zorder=1)
        ax_main.set_xlabel("SHAP value (impact on model output)", fontsize=40, fontweight="bold")
        ax_main.tick_params(axis="x", labelsize=30, pad=4)
        ax_main.tick_params(axis="y", labelsize=36)
        ax_main.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
        ax_main.grid(False)
        ax_main.set_axisbelow(True)

        fig.canvas.draw()
        _bold_axis_ticklabels(ax_main)
        _bold_axis_ticklabels(ax_top)
        ax_pos = ax_main.get_position()
        cax = fig.add_axes([ax_pos.x1 + 0.055, ax_pos.y0, 0.018, ax_pos.height])
        sm = ScalarMappable(cmap=cmap, norm=Normalize(vmin=0.0, vmax=1.0))
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_label("Feature value", rotation=90, labelpad=34, fontsize=36, fontweight="bold")
        cbar.set_ticks([])
        cbar.outline.set_visible(False)
        cbar.ax.text(0.50, 1.01, "High", ha="center", va="bottom",
                     transform=cbar.ax.transAxes, fontsize=30, fontweight="bold")
        cbar.ax.text(0.50, -0.02, "Low", ha="center", va="top",
                     transform=cbar.ax.transAxes, fontsize=30, fontweight="bold")

        plt.savefig(output_path, dpi=600, bbox_inches="tight", pad_inches=0.20)
        plt.close()

        print(f"Combined plot saved: {display_path(output_path)}")
        return True

    except Exception as e:
        print(f"[Combined Plot] Failed: {sanitize_text(e)}")
        import traceback
        print(sanitize_text(traceback.format_exc()))
        return False
