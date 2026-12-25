"""
Glass Properties Data Analysis Script
Generates statistical visualizations for glass material properties
"""

import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.utils.path_display import display_path, install_relative_diagnostics

install_relative_diagnostics()
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import MaxNLocator, FuncFormatter

try:
    from scipy import stats
    from scipy.stats import gaussian_kde
except ModuleNotFoundError:
    stats = None
    gaussian_kde = None

# Set matplotlib parameters
plt.rcParams['font.family'] = ['Arial', 'DejaVu Sans']
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['font.size'] = 35
plt.rcParams['axes.labelsize'] = 41
plt.rcParams['axes.titlesize'] = 41
plt.rcParams['xtick.labelsize'] = 35
plt.rcParams['ytick.labelsize'] = 35
plt.rcParams['legend.fontsize'] = 37
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['legend.frameon'] = True
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Arial'
plt.rcParams['mathtext.it'] = 'Arial:italic'
plt.rcParams['mathtext.bf'] = 'Arial:bold'
plt.rcParams['mathtext.sf'] = 'Arial'
plt.rcParams['mathtext.fallback'] = 'stixsans'
plt.rcParams['mathtext.default'] = 'regular'

# Define color scheme
HIST_COLOR = '#4575b4'
KDE_COLOR  = '#d73027'

# Paths
script_dir = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(script_dir, '..', '..', 'data', 'raw')
OUTPUT_DIR = os.path.join(script_dir, 'output')

PROPERTIES = {
    'Density293K':    'Density293K.csv',
    'Microhardness':  'Microhardness.csv',
    'Tg':             'Tg.csv',
    'CTE':            'CTE.csv',
    'RefractiveIndex':'RefractiveIndex.csv',
    'ShearModulus':   'ShearModulus.csv',
    'YoungModulus':   'YoungModulus.csv',
}

# CTE scale factor: display values as x * 1e5, label shows ×10⁻⁵
CTE_SCALE = 1e5

PROPERTY_LABELS = {
    'Density293K': 'Density (g cm⁻³)',
    'Microhardness': 'Microhardness (GPa)',
    'Tg': 'Tg (K)',
    'CTE': 'CTE (10⁻⁵ K⁻¹)',
    'RefractiveIndex': 'Refractive Index',
    'ShearModulus': 'Shear Modulus (GPa)',
    'YoungModulus': "Young's Modulus (GPa)",
}

PROPERTY_LOG_LABELS = {
    'Density293K': 'log₁₀(Density / g cm⁻³)',
    'Microhardness': 'log₁₀(Microhardness / GPa)',
    'Tg': 'log₁₀(Tg / K)',
    'CTE': 'log₁₀(CTE / K⁻¹)',
    'RefractiveIndex': 'log₁₀(Refractive Index)',
    'ShearModulus': 'log₁₀(Shear Modulus / GPa)',
    'YoungModulus': "log₁₀(Young's Modulus / GPa)",
}

PANEL_SUBPLOTS_ADJUST = dict(left=0.26, right=0.96, bottom=0.20, top=0.90)


def _is_cte(property_name):
    return property_name == 'CTE'


def _xlabel(property_name):
    return PROPERTY_LABELS.get(property_name, property_name)


def _log_xlabel(property_name):
    return PROPERTY_LOG_LABELS.get(property_name, f'log10({property_name})')


def _scale_data(data, property_name):
    if _is_cte(property_name):
        return data * CTE_SCALE
    return data


def _format_stat(val, property_name):
    """Format a scalar stat value for display."""
    if _is_cte(property_name):
        return f'{val * CTE_SCALE:.3f}'
    return f'{val:.3f}'


def _apply_gradient_bars(ax, patches, counts):
    """Replace histogram patches with top-blue-to-white gradient bars."""
    from matplotlib.colors import LinearSegmentedColormap
    import matplotlib.patches as mpatches

    cmap = LinearSegmentedColormap.from_list('custom', [HIST_COLOR, 'white'], N=256)
    for patch in patches:
        h = patch.get_height()
        x = patch.get_x()
        w = patch.get_width()
        if h > 0:
            gradient = (np.linspace(0, 1, 256) ** 2.0).reshape(256, 1)
            patch.remove()
            ax.imshow(gradient, extent=[x, x + w, 0, h],
                      aspect='auto', cmap=cmap, zorder=0)
            border = mpatches.Rectangle((x, 0), w, h,
                                        linewidth=0.5, edgecolor='black',
                                        facecolor='none', zorder=1)
            ax.add_patch(border)


def _setup_hist_axes(ax1, counts):
    """Set the count axis used by both histogram bars and the count-scaled KDE."""
    ax1.set_ylim(0, np.max(counts) * 1.08)
    ax1.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    ax1.set_facecolor('white')
    ax1.grid(False)

def _kde_density_1d(values, x_range):
    """Return 1D KDE density, using SciPy when available and NumPy otherwise."""
    if gaussian_kde is not None:
        return gaussian_kde(values)(x_range)

    data = np.asarray(values, dtype=float)
    if len(data) < 2:
        return np.zeros_like(x_range, dtype=float)
    bandwidth = np.std(data, ddof=1) * (len(data) ** (-1 / 5))
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        return np.zeros_like(x_range, dtype=float)
    z = (x_range[:, None] - data[None, :]) / bandwidth
    return np.exp(-0.5 * z * z).sum(axis=1) / (len(data) * bandwidth * np.sqrt(2 * np.pi))

def _plot_count_scaled_kde(ax, plot_data, n_bins, linewidth=3.75):
    """Plot KDE on the same count scale as the histogram."""
    if len(plot_data) <= 1 or np.min(plot_data) == np.max(plot_data):
        return

    x_range = np.linspace(plot_data.min(), plot_data.max(), 500)
    bin_width = (float(plot_data.max()) - float(plot_data.min())) / n_bins
    kde_values = _kde_density_1d(plot_data, x_range) * len(plot_data) * bin_width
    ax.plot(x_range, kde_values, color=KDE_COLOR, linewidth=linewidth,
            label='KDE', zorder=10)

def _skew(values):
    if stats is not None:
        return stats.skew(values)
    data = np.asarray(values, dtype=float)
    centered = data - np.mean(data)
    m2 = np.mean(centered ** 2)
    if m2 <= 0:
        return 0.0
    return float(np.mean(centered ** 3) / (m2 ** 1.5))

def _kurtosis(values):
    if stats is not None:
        return stats.kurtosis(values)
    data = np.asarray(values, dtype=float)
    centered = data - np.mean(data)
    m2 = np.mean(centered ** 2)
    if m2 <= 0:
        return 0.0
    return float(np.mean(centered ** 4) / (m2 ** 2) - 3.0)


def _optimal_bins(data, min_bins=8, max_bins=42):
    q75, q25 = np.percentile(data, [75, 25])
    iqr = q75 - q25
    bw = 2 * iqr / (len(data) ** (1 / 3))
    n = int((data.max() - data.min()) / bw) if bw > 0 else 30
    return max(min_bins, min(n, max_bins))


def load_property_data(property_name, data_dir=DATA_DIR):
    filepath = os.path.join(data_dir, PROPERTIES[property_name])
    df = pd.read_csv(filepath)
    df = df[(df["S"].fillna(0.0) + df["Se"].fillna(0.0) + df["Te"].fillna(0.0)) > 1e-12]
    s = pd.to_numeric(df[df.columns[-1]], errors="coerce")
    return s[np.isfinite(s) & (s > 0)]


def _prepare_plot_data(data, property_name, log_space=False):
    if log_space:
        return np.log10(data[data > 0]), _log_xlabel(property_name)
    return _scale_data(data, property_name), _xlabel(property_name)


def plot_histogram_kde_axis(
    ax,
    data,
    property_name,
    log_space=False,
    max_bins=42,
    kde_linewidth=3.75,
    legend_size=37,
    tick_labelsize=None,
    y_nbins=8,
    x_nbins=None,
    spine_width=None,
    show_legend=True,
):
    """Draw one histogram + count-scaled KDE panel on the provided axis."""
    plot_data, xlabel = _prepare_plot_data(data, property_name, log_space=log_space)
    n_bins = _optimal_bins(plot_data, max_bins=max_bins)

    counts, bins, patches = ax.hist(plot_data, bins=n_bins, density=False,
                                    alpha=1.0, edgecolor='black', linewidth=0.5)
    _apply_gradient_bars(ax, patches, counts)
    ax.set_ylim(0, np.max(counts) * 1.08)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=y_nbins))
    if x_nbins is not None:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=x_nbins))
    _plot_count_scaled_kde(ax, plot_data, n_bins, linewidth=kde_linewidth)

    ax.set_xlabel(xlabel, fontweight='bold')
    ax.set_ylabel('Count', fontweight='bold')
    ax.set_facecolor('white')
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
    if spine_width is not None:
        for spine in ax.spines.values():
            spine.set_linewidth(spine_width)
            spine.set_color('black')
    if tick_labelsize is not None:
        ax.tick_params(axis='both', labelsize=tick_labelsize, width=1.2)
    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_fontweight('bold')
    if show_legend:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, loc='upper right',
                  prop={'weight': 'bold', 'size': legend_size})
    return plot_data, counts


class GlassPropertyAnalyzer:

    def __init__(self):
        self.output_dir = OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)

    def _prop_dir(self, property_name):
        d = os.path.join(self.output_dir, property_name)
        os.makedirs(d, exist_ok=True)
        return d

    def load_data(self, filename):
        filepath = os.path.join(DATA_DIR, filename)
        df = pd.read_csv(filepath)
        df = df[(df["S"].fillna(0.0) + df["Se"].fillna(0.0) + df["Te"].fillna(0.0)) > 1e-12]
        s = pd.to_numeric(df[df.columns[-1]], errors="coerce")
        return s[np.isfinite(s) & (s > 0)]

    # ------------------------------------------------------------------
    # Plot 1: Histogram + KDE
    # ------------------------------------------------------------------
    def plot_histogram_with_kde(self, data, property_name, save_dir):
        fig, ax1 = plt.subplots(figsize=(12, 8), dpi=300)
        fig.patch.set_facecolor('white')

        plot_histogram_kde_axis(ax1, data, property_name, log_space=False)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, '01_histogram_kde.jpg'), dpi=600,
                    bbox_inches='tight', facecolor='white')
        plt.close()

    # ------------------------------------------------------------------
    # Plot 2: Log distribution + KDE
    # ------------------------------------------------------------------
    def plot_log_distribution(self, data, property_name, save_dir):
        positive_data = data[data > 0]
        if len(positive_data) == 0:
            print(f"  Warning: no positive values for {property_name}, skipping log plot")
            return

        fig, ax1 = plt.subplots(figsize=(12, 8), dpi=300)
        fig.patch.set_facecolor('white')

        plot_histogram_kde_axis(ax1, data, property_name, log_space=True)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, '04_log_distribution.jpg'), dpi=600,
                    bbox_inches='tight', facecolor='white')
        plt.close()

    # ------------------------------------------------------------------
    # Plot 3: Statistics histogram
    # ------------------------------------------------------------------
    def plot_statistics_histogram(self, data, property_name, save_dir):
        plot_data = _scale_data(data, property_name)

        mean_val   = plot_data.mean()
        median_val = plot_data.median()
        mode_val   = plot_data.mode()[0] if len(plot_data.mode()) > 0 else median_val
        std_val    = plot_data.std()
        skew_val   = _skew(plot_data)
        kurt_val   = _kurtosis(plot_data)
        n_samples  = len(plot_data)

        fig, ax1 = plt.subplots(figsize=(12, 8), dpi=300)
        fig.patch.set_facecolor('white')

        plot_histogram_kde_axis(ax1, data, property_name, log_space=False, show_legend=False)

        # Vertical lines on ax1
        ax1.axvline(mean_val,   color='green',  linestyle='--', linewidth=2.5,
                    label=f'Mean = {mean_val:.3f}',   alpha=0.8, zorder=5)
        ax1.axvline(median_val, color='orange', linestyle='--', linewidth=2.5,
                    label=f'Median = {median_val:.3f}', alpha=0.8, zorder=5)
        ax1.axvline(mode_val,   color='purple', linestyle='--', linewidth=2.5,
                    label=f'Mode = {mode_val:.3f}',   alpha=0.8, zorder=5)

        ax1.set_xlabel(_xlabel(property_name), fontweight='bold')
        ax1.set_ylabel('Count', fontweight='bold')

        # Combined legend (statistics markers + KDE)
        lines1, labels1 = ax1.get_legend_handles_labels()
        ax1.legend(lines1, labels1,
                   loc='upper right', frameon=True, fancybox=True,
                   framealpha=0.95, edgecolor='black',
                   prop={'weight': 'bold', 'size': 37})

        stats_text = (f'N = {n_samples}\n'
                      f'Std = {std_val:.3f}\n'
                      f'Skewness = {skew_val:.3f}\n'
                      f'Kurtosis = {kurt_val:.3f}')
        ax1.text(0.98, 0.50, stats_text, transform=ax1.transAxes,
                 verticalalignment='top', horizontalalignment='right',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.95, edgecolor='black'),
                 fontsize=37, family='DejaVu Serif', fontweight='bold')

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, '07_statistics_histogram.jpg'), dpi=600,
                    bbox_inches='tight', facecolor='white')
        plt.close()

    # ------------------------------------------------------------------
    def analyze_property(self, property_name, filename):
        print(f"\nAnalyzing {property_name}...")
        data = self.load_data(filename)
        print(f"  Loaded {len(data)} samples")
        save_dir = self._prop_dir(property_name)

        self.plot_histogram_with_kde(data, property_name, save_dir)
        print("    - histogram_kde done")
        self.plot_log_distribution(data, property_name, save_dir)
        print("    - log_distribution done")
        self.plot_statistics_histogram(data, property_name, save_dir)
        print("    - statistics_histogram done")

    def run_analysis(self):
        print("=" * 60)
        print("Glass Properties Data Analysis")
        print("=" * 60)
        for property_name, filename in PROPERTIES.items():
            self.analyze_property(property_name, filename)
        print("\n" + "=" * 60)
        print(f"Done. Results saved to: {display_path(self.output_dir)}")
        print("=" * 60)


if __name__ == "__main__":
    GlassPropertyAnalyzer().run_analysis()
