"""Regression plot with marginal histograms and residuals - from baseline"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import gaussian_kde

from src.utils.path_display import display_path

KDE_LINEWIDTH = 2.4


def draw_gradient_hist(ax, data, bins=30, orientation='vertical', cmap_name='Blues'):
    """Draw gradient-filled histogram

    Args:
        ax: Matplotlib axis
        data: Data array
        bins: Number of bins
        orientation: 'vertical' or 'horizontal'
        cmap_name: Colormap name ('Blues' or 'Reds')
    """
    counts, edges = np.histogram(data, bins=bins)

    # Normalize counts for color mapping
    norm_counts = counts / counts.max() if counts.max() > 0 else counts

    # Get colormap
    cmap = plt.get_cmap(cmap_name)

    if orientation == 'vertical':
        # Top marginal histogram (predicted values)
        for i in range(len(counts)):
            color = cmap(0.3 + 0.7 * norm_counts[i])
            ax.bar(edges[i], counts[i], width=edges[i+1]-edges[i],
                  color=color, edgecolor='white', linewidth=0.5, align='edge')
    else:
        # Right marginal histogram (true values)
        for i in range(len(counts)):
            color = cmap(0.3 + 0.7 * norm_counts[i])
            ax.barh(edges[i], counts[i], height=edges[i+1]-edges[i],
                   color=color, edgecolor='white', linewidth=0.5, align='edge')


def plot_prediction_vs_true_combined(
    y_true, y_pred, property_name, metrics, output_dir, dpi=300,
    display_name=None, unit=None
):
    """Plot prediction vs true with marginal histograms and residuals - from baseline

    Args:
        y_true: True values
        y_pred: Predicted values
        property_name: Property key (e.g. "CTE", "YM")
        metrics: Dict with r2, rmse, mae
        output_dir: Output directory
        dpi: DPI for saving
        display_name: Human-readable name (e.g. "Young's Modulus")
        unit: Unit string (e.g. "GPa", "K")
    """
    # Check if CTE and apply scaling
    is_cte = (property_name == "CTE")
    scale_factor = 1e5 if is_cte else 1.0

    # Resolve display name and build axis label
    label_name = display_name if display_name else property_name.replace("_", " ")
    if is_cte:
        axis_label = r'CTE ($10^{-5}\ \mathrm{K}^{-1}$)'
    elif unit:
        axis_label = f'{label_name} ({unit})'
    else:
        axis_label = label_name

    if is_cte:
        y_true_plot = y_true * scale_factor
        y_pred_plot = y_pred * scale_factor
    else:
        y_true_plot = y_true
        y_pred_plot = y_pred

    residuals = y_true_plot - y_pred_plot
    min_val = min(y_true_plot.min(), y_pred_plot.min())
    max_val = max(y_true_plot.max(), y_pred_plot.max())

    # Create combined figure
    fig = plt.figure(figsize=(10, 12), dpi=300)

    # Define outer layout: top (main) + bottom (residual)
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[6, 1], hspace=0.04)

    # Define inner layout: 2x2 grid (top marginal, main, right marginal)
    gs_inner = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs_outer[0],
        width_ratios=[7, 1], height_ratios=[1, 7],
        wspace=0, hspace=0
    )

    # Create subplots
    ax_marg_x = fig.add_subplot(gs_inner[0, 0])
    ax_joint = fig.add_subplot(gs_inner[1, 0])
    ax_marg_y = fig.add_subplot(gs_inner[1, 1], sharey=ax_joint)
    ax_resid = fig.add_subplot(gs_outer[1, 0])

    # Align residual plot with main plot
    fig.canvas.draw()
    pos_joint = ax_joint.get_position()
    pos_resid = ax_resid.get_position()
    ax_resid.set_position([pos_joint.x0, pos_resid.y0, pos_joint.width, pos_resid.height])

    # Calculate metrics
    r2_val = metrics.get('test_r2', 0)
    rmse_val = metrics.get('test_rmse', 0)
    mae_val = metrics.get('test_mae', 0)
    n_samples = len(y_true)

    # 1. Main scatter plot
    scatter = ax_joint.scatter(
        y_pred_plot, y_true_plot, c=y_true_plot, cmap='RdYlBu_r',
        marker='o', edgecolor='black', linewidth=0.5,
        s=40, alpha=1, zorder=10
    )

    # Add reference line
    ax_joint.plot([min_val, max_val], [min_val, max_val],
                  color='#40E0D0', linestyle='--', linewidth=1.5, zorder=5)

    # Set axes
    ax_joint.set_xlim(min_val, max_val)
    ax_joint.set_ylim(min_val, max_val)
    ax_joint.tick_params(labelbottom=False, labelleft=True, labelsize=26)

    # Set y-axis label
    if is_cte:
        ax_joint.set_ylabel(f'True {axis_label}', fontsize=28)
    else:
        ax_joint.set_ylabel(f'True {axis_label}', fontsize=28)

    # Add evaluation metrics text
    ax_joint.text(0.05, 0.93, 'Model: XGBoost',
                  transform=ax_joint.transAxes, fontweight='bold', fontsize=28)
    ax_joint.text(0.05, 0.86, f'$R^2$={r2_val:.4f}',
                  transform=ax_joint.transAxes, fontsize=28)

    # Format RMSE and MAE with scientific notation for CTE
    if is_cte:
        rmse_scaled = rmse_val * scale_factor
        mae_scaled = mae_val * scale_factor
        ax_joint.text(0.05, 0.79, r'RMSE=' + f'{rmse_scaled:.4f}' + r' ($10^{-5}\ \mathrm{K}^{-1}$)',
                      transform=ax_joint.transAxes, fontsize=28)
        ax_joint.text(0.05, 0.72, r'MAE=' + f'{mae_scaled:.4f}' + r' ($10^{-5}\ \mathrm{K}^{-1}$)',
                      transform=ax_joint.transAxes, fontsize=28)
    else:
        ax_joint.text(0.05, 0.79, f'RMSE={rmse_val:.4f}',
                      transform=ax_joint.transAxes, fontsize=28)
        ax_joint.text(0.05, 0.72, f'MAE={mae_val:.4f}',
                      transform=ax_joint.transAxes, fontsize=28)

    ax_joint.text(0.05, 0.65, f'N={n_samples}',
                  transform=ax_joint.transAxes, fontsize=28)

    # 2. Top marginal histogram (predicted values distribution)
    draw_gradient_hist(ax_marg_x, y_pred_plot, bins=30, orientation='vertical', cmap_name='Blues')
    # Add KDE curve - scale to match histogram counts (kde_density * n_samples * bin_width)
    xx = np.linspace(min_val, max_val, 200)
    bin_width = (max_val - min_val) / 30
    kde_scale = len(y_pred_plot) * bin_width
    ax_marg_x.plot(xx, gaussian_kde(y_pred_plot)(xx) * kde_scale,
                   color='#E67E22', linewidth=KDE_LINEWIDTH, zorder=5)
    ax_marg_x.set_xlim(min_val, max_val)
    ax_marg_x.tick_params(labelbottom=False, labelleft=False)
    ax_marg_x.set_ylabel('')

    # 3. Right marginal histogram (true values distribution)
    draw_gradient_hist(ax_marg_y, y_true_plot, bins=30, orientation='horizontal', cmap_name='Reds')
    # Add KDE curve - scale to match histogram counts
    kde_scale_true = len(y_true_plot) * bin_width
    ax_marg_y.plot(gaussian_kde(y_true_plot)(xx) * kde_scale_true, xx,
                   color='#1ABC9C', linewidth=KDE_LINEWIDTH, zorder=5)
    ax_marg_y.set_ylim(min_val, max_val)
    ax_marg_y.tick_params(labelbottom=False, labelleft=False)
    ax_marg_y.set_xlabel('')

    # 4. Bottom residual plot
    ax_resid.scatter(y_pred_plot, residuals, alpha=0.5, s=30, c='steelblue',
                    edgecolor='black', linewidth=0.5)
    ax_resid.axhline(0, color='black', linestyle='--', linewidth=1, zorder=5)
    ax_resid.set_xlim(min_val, max_val)

    # Set x-axis label
    if is_cte:
        ax_resid.set_xlabel(f'Predicted {axis_label}', fontsize=28)
    else:
        ax_resid.set_xlabel(f'Predicted {axis_label}', fontsize=28)

    ax_resid.set_ylabel('Error', fontsize=28)
    ax_resid.tick_params(labelsize=26)

    # Add residual reference grid lines
    fig.canvas.draw()
    yticks = ax_resid.get_yticks()
    for y_t in yticks:
        if y_t != 0:
            ax_resid.axhline(y_t, color='gray', linestyle='--',
                           linewidth=0.8, alpha=0.3, zorder=1)

    # Save figure
    from pathlib import Path
    out_dir = Path(output_dir) / 'plots' / 'basic'
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.savefig(out_dir / 'pred_vs_true.jpg', dpi=dpi, bbox_inches='tight')
    plt.savefig(out_dir / 'pred_vs_true.pdf', bbox_inches='tight')
    plt.close()

    print(
        "Combined plot saved (300 DPI): "
        f"{display_path(out_dir / 'pred_vs_true.jpg')}"
    )
    print(f"Combined plot saved (PDF): {display_path(out_dir / 'pred_vs_true.pdf')}")
