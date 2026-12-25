"""SHAP visualization functions - extracted from baseline."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import matplotlib.ticker as ticker
from typing import List, Optional

from src.utils.path_display import display_path, sanitize_text

# Global colormap for heatmaps
ABS_ELEM_CMAP = matplotlib.colormaps.get_cmap('RdYlBu_r').copy()
ABS_ELEM_CMAP.set_bad(color='white')


def plot_element_interaction_heatmap_all(
    G_abs: np.ndarray,
    feature_names: List[str],
    comp_cols: List[str],
    output_path: str
) -> bool:
    """Plot element interaction heatmap for all elements - mask diagonal"""
    try:
        # 1. Extract element indices and names
        elem_indices = [i for i, f in enumerate(feature_names) if f in comp_cols]
        elem_names = [feature_names[i] for i in elem_indices]

        if len(elem_indices) == 0:
            print("[SHAP] No element features found, skipping interaction heatmap")
            return False

        # 2. Extract element-element interaction submatrix (absolute values)
        G_elem_abs = G_abs[np.ix_(elem_indices, elem_indices)]

        # 3. Calculate total interaction strength for each element (excluding diagonal)
        n_elem = len(elem_names)
        importance = np.sum(G_elem_abs, axis=1) - np.diag(G_elem_abs)

        # 4. Sort by importance (descending)
        sorted_indices = np.argsort(importance)[::-1]
        sorted_elem_names = [elem_names[i] for i in sorted_indices]

        # 5. Rearrange matrix (most important at top-left)
        G_contrib_abs = G_elem_abs[np.ix_(sorted_indices, sorted_indices)]

        print(f"[SHAP] Element interaction heatmap sorted by total interaction strength, {n_elem} elements")

        # 6. Create mask - diagonal set to True (not displayed)
        mask = np.zeros_like(G_contrib_abs, dtype=bool)
        np.fill_diagonal(mask, True)

        # 7. Calculate color range (from 0 to max)
        vmax = G_contrib_abs[~mask].max()

        # 8. Create figure
        fig, ax = plt.subplots(figsize=(12, 10))

        # 9. Draw heatmap
        sns.heatmap(
            G_contrib_abs,
            mask=mask,
            xticklabels=sorted_elem_names,
            yticklabels=sorted_elem_names,
            cmap=ABS_ELEM_CMAP,
            vmin=0,
            vmax=vmax,
            annot=False,
            square=True,
            linewidths=0.5,
            linecolor='white',
            cbar_kws={
                "label": "Interaction strength",
                "shrink": 0.8,
                "orientation": "vertical"
            },
            ax=ax
        )

        cbar = ax.collections[0].colorbar
        cbar.set_label('Interaction strength', fontsize=16, fontweight='bold')

        # X-axis labels moved to top
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position('top')

        # 10. Set title
        ax.set_title(
            '2D heatmap of the SHAP interaction values',
            fontsize=14, fontweight='bold', pad=20)

        ax.set_xlabel('')
        ax.set_ylabel('')

        # 11. Bold and enlarge axis element names
        plt.xticks(rotation=45, ha='left', fontsize=12, fontweight='bold')
        plt.yticks(rotation=0, fontsize=12, fontweight='bold')

        # 12. Save figure
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Interaction heatmap saved: {display_path(output_path)}")
        return True

    except Exception as e:
        print(f"Failed to plot interaction heatmap: {sanitize_text(e)}")
        return False


def plot_element_interaction_heatmap_topk(
    G_abs: np.ndarray,
    feature_names: List[str],
    comp_cols: List[str],
    output_path: str,
    k: int = 15
) -> bool:
    """Plot Top-K important elements interaction heatmap"""
    try:
        # 1. Extract element submatrix
        elem_indices = [i for i, f in enumerate(feature_names) if f in comp_cols]
        if not elem_indices:
            print("[SHAP] No element features found, skipping Top-K element heatmap")
            return False

        elem_names = [feature_names[i] for i in elem_indices]
        G_elem_abs = G_abs[np.ix_(elem_indices, elem_indices)]
        n_elem = len(elem_names)

        # 2. Calculate element importance
        importance = np.sum(G_elem_abs, axis=1) - np.diag(G_elem_abs)

        # 3. Sort and take Top-K
        sorted_indices = np.argsort(importance)[::-1]
        k_actual = min(k, n_elem)
        topk_indices = sorted_indices[:k_actual]
        topk_names = [elem_names[i] for i in topk_indices]

        print(f"[SHAP] Top-{k_actual} important elements: {', '.join(topk_names)}")

        # 4. Extract Top-K submatrix
        G_topk = G_elem_abs[np.ix_(topk_indices, topk_indices)]

        # 5. Mask diagonal
        mask = np.zeros_like(G_topk, dtype=bool)
        np.fill_diagonal(mask, True)

        # 6. Calculate color range
        vmax = G_topk[~mask].max() if (~mask).any() else 1.0

        # 7. Create heatmap
        fig, ax = plt.subplots(figsize=(12, 10))

        sns.heatmap(
            G_topk,
            mask=mask,
            xticklabels=topk_names,
            yticklabels=topk_names,
            cmap=ABS_ELEM_CMAP,
            vmin=0,
            vmax=vmax,
            annot=False,
            square=True,
            linewidths=0.5,
            linecolor='white',
            cbar_kws={
                "label": "Interaction strength",
                "shrink": 0.8,
                "orientation": "vertical"
            },
            ax=ax
        )

        cbar = ax.collections[0].colorbar
        cbar.set_label('Interaction strength', fontsize=30, fontweight='bold')
        cbar.ax.tick_params(labelsize=26)

        # X-axis labels moved to top
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position('top')
        ax.set_xlabel('')
        ax.set_ylabel('')

        plt.xticks(rotation=0, ha='center', fontsize=28, fontweight='bold')
        plt.yticks(rotation=0, fontsize=28, fontweight='bold')

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Top-{k_actual} heatmap saved: {display_path(output_path)}")
        return True

    except Exception as e:
        print(f"Failed to plot Top-K heatmap: {sanitize_text(e)}")
        return False


def get_element_importance_df(shap_values: np.ndarray, feature_names: List[str],
                               comp_cols: List[str]) -> pd.DataFrame:
    """Get element importance dataframe sorted by importance."""
    mean_abs = np.abs(shap_values).mean(axis=0)

    # Filter to only element features
    elem_data = []
    for i, fname in enumerate(feature_names):
        if fname in comp_cols:
            elem_data.append({
                'feature': fname,
                'importance': mean_abs[i]
            })

    df = pd.DataFrame(elem_data)
    df = df.sort_values('importance', ascending=False).reset_index(drop=True)

    # Calculate percentage
    total = df['importance'].sum()
    df['percentage'] = (df['importance'] / total * 100) if total > 0 else 0

    return df
