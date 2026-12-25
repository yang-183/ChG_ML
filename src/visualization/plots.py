"""Visualization plots for model evaluation."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path


class Visualizer:
    """Visualization class for model evaluation."""

    def __init__(self, output_dir, dpi=300, img_format='jpg'):
        self.output_dir = Path(output_dir)
        self.dpi = dpi
        self.img_format = img_format
        self.plots_dir = self.output_dir / 'plots'
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        # Set font
        plt.rcParams['font.family'] = 'Arial'
        plt.rcParams['axes.linewidth'] = 1.5
        plt.rcParams['xtick.major.width'] = 1.5
        plt.rcParams['ytick.major.width'] = 1.5

    def plot_target_distribution(self, y_test, property_name):
        """Plot target distribution histogram."""
        # Check if CTE and apply scaling
        is_cte = (property_name == "CTE")
        scale_factor = 1e5 if is_cte else 1.0
        y_plot = y_test * scale_factor if is_cte else y_test

        plt.figure(figsize=(10, 6))
        plt.hist(y_plot, bins=50, alpha=0.7, edgecolor='black')

        # Set x-axis label with scientific notation for CTE
        if is_cte:
            plt.xlabel(f'{property_name} ($\\times 10^{{-5}}$)', fontsize=14)
        else:
            plt.xlabel(property_name, fontsize=14)

        plt.ylabel('Frequency', fontsize=14)
        plt.title('Target Distribution (Test Set)', fontsize=16)
        plt.grid(True, alpha=0.3)

        save_path = self.plots_dir / 'basic' / f'target_distribution.{self.img_format}'
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return save_path

    def plot_prediction_vs_true(self, y_true, y_pred, property_name, metrics):
        """Plot prediction vs true with marginal histograms and residuals - wrapper for baseline."""
        from src.visualization.regression_plot import plot_prediction_vs_true_combined
        from config.property_config import PROPERTY_CONFIGS

        cfg = PROPERTY_CONFIGS.get(property_name, {})
        plot_prediction_vs_true_combined(
            y_true=y_true,
            y_pred=y_pred,
            property_name=property_name,
            metrics=metrics,
            output_dir=self.output_dir,
            dpi=600,
            display_name=cfg.get("display_name"),
            unit=cfg.get("unit"),
        )

    def plot_training_curve(self, evals_result):
        """Plot training and validation loss curves."""
        if not evals_result or 'validation' not in evals_result:
            return None

        plt.figure(figsize=(10, 6))
        epochs = range(len(evals_result['validation']['rmse']))
        plt.plot(epochs, evals_result['validation']['rmse'],
                 label='Validation RMSE', linewidth=2)
        plt.xlabel('Boosting Round', fontsize=14)
        plt.ylabel('RMSE', fontsize=14)
        plt.title('Training Curve', fontsize=16)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)

        save_path = self.plots_dir / 'basic' / f'training_curve.{self.img_format}'
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return save_path
