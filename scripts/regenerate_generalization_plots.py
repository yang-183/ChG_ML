"""Regenerate generalization regression plots from existing prediction CSV files."""
from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from generalization_test import generalization_test_Density as density_plot  # noqa: E402
from generalization_test import generalization_test_nd as nd_plot  # noqa: E402
from generalization_test import generalization_test_Tg as tg_plot  # noqa: E402


JOBS = [
    {
        "name": "Density293K",
        "module": density_plot,
        "output_dir": PROJECT_ROOT / "generalization_test" / "result" / "Density293K",
        "true_col": "True_Density293K",
        "pred_col": "Predicted_Density293K",
    },
    {
        "name": "RefractiveIndex",
        "module": nd_plot,
        "output_dir": PROJECT_ROOT / "generalization_test" / "result" / "RefractiveIndex",
        "true_col": "True_RefractiveIndex",
        "pred_col": "Predicted_RefractiveIndex",
    },
    {
        "name": "Tg",
        "module": tg_plot,
        "output_dir": PROJECT_ROOT / "generalization_test" / "result" / "Tg",
        "true_col": "True_Tg",
        "pred_col": "Predicted_Tg",
    },
]


def regenerate(job):
    output_dir = job["output_dir"]
    prediction_path = output_dir / "prediction_results.csv"
    if not prediction_path.exists():
        raise FileNotFoundError(f"Missing prediction results: {prediction_path}")

    df = pd.read_csv(prediction_path)
    missing_cols = [col for col in (job["true_col"], job["pred_col"]) if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing columns in {prediction_path}: {missing_cols}")

    y_true = df[job["true_col"]].to_numpy()
    y_pred = df[job["pred_col"]].to_numpy()

    logger = job["module"].setup_logging(output_dir)
    logger.info("=" * 60)
    logger.info("Regenerating regression plot from existing prediction_results.csv")
    logger.info(f"Job: {job['name']}")

    job["module"].plot_regression_combined(y_true, y_pred, output_dir, logger)


def main():
    for job in JOBS:
        print(f"[regenerate_generalization_plots] {job['name']}")
        regenerate(job)


if __name__ == "__main__":
    main()
