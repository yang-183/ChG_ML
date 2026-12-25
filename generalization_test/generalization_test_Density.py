#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Density293K XGBoost 泛化能力测试脚本
使用外部数据集验证模型的泛化性能

脚本位置：generalization_test/
输出目录：generalization_test/result/Density293K/
"""

import json
import logging
import sys
import warnings
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import gaussian_kde

from src.utils.path_display import display_path

try:
    import xgboost as xgb
except ModuleNotFoundError:
    xgb = None

KDE_LINEWIDTH = 2.4

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

try:
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial']
    plt.rcParams['mathtext.fontset'] = 'custom'
    plt.rcParams['mathtext.rm'] = 'Arial'
    plt.rcParams['mathtext.it'] = 'Arial:italic'
    plt.rcParams['mathtext.bf'] = 'Arial:bold'
    plt.rcParams['mathtext.sf'] = 'Arial'
    plt.rcParams['mathtext.default'] = 'regular'
except Exception:
    pass

plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['xtick.major.width'] = 1.5
plt.rcParams['ytick.major.width'] = 1.5


def setup_logging(output_dir: Path):
    log_file = output_dir / 'generalization_test.log'
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, mode='w', encoding='utf-8'),
            logging.StreamHandler()
        ],
        force=True
    )
    return logging.getLogger(__name__)


def load_whitelist(whitelist_path: Path) -> List[str]:
    """从 CSV 文件加载元素白名单（列名为 'element'）"""
    df = pd.read_csv(whitelist_path)
    return df['element'].tolist()


def basic_data_preprocessing(df: pd.DataFrame, target_col: str, comp_cols: List[str]) -> pd.DataFrame:
    df[comp_cols] = df[comp_cols].apply(pd.to_numeric, errors="coerce")
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df[comp_cols] = df[comp_cols].fillna(0.0)
    valid_target_mask = df[target_col].apply(lambda v: np.isfinite(v) and v > 0)
    df = df[valid_target_mask].copy()
    return df


def filter_by_whitelist(df: pd.DataFrame, target_col: str, whitelist: List[str], logger) -> Tuple[pd.DataFrame, List[str]]:
    logger.info("=" * 60)
    logger.info("开始元素白名单过滤...")
    logger.info("=" * 60)

    all_cols = [c for c in df.columns if c != target_col]
    non_whitelist_cols = [c for c in all_cols if c not in whitelist]
    whitelist_cols = [c for c in all_cols if c in whitelist]

    logger.info(f"数据集总元素数: {len(all_cols)}")
    logger.info(f"白名单元素数: {len(whitelist)}")
    logger.info(f"数据集中白名单元素数: {len(whitelist_cols)}")
    logger.info(f"数据集中非白名单元素数: {len(non_whitelist_cols)}")

    if non_whitelist_cols:
        logger.info(f"非白名单元素: {non_whitelist_cols}")
        mask_keep_rows = (df[non_whitelist_cols] <= 0).all(axis=1)
        removed_rows = int(len(df) - mask_keep_rows.sum())
        df = df.loc[mask_keep_rows].copy()
        logger.info(f"删除含非白名单元素的样本: {removed_rows} 行")
        logger.info(f"保留样本数: {len(df)}")
        df = df[whitelist_cols + [target_col]].copy()
        logger.info(f"删除非白名单元素列: {len(non_whitelist_cols)} 个")
    else:
        logger.info("所有元素均在白名单中，无需删除")
        df = df[whitelist_cols + [target_col]].copy()

    for elem in whitelist:
        if elem not in df.columns:
            df[elem] = 0.0
            logger.info(f"添加缺失的白名单元素列: {elem} (填充为0)")

    df = df[whitelist + [target_col]].copy()
    logger.info(f"最终数据集形状: {df.shape}")
    logger.info("=" * 60)

    return df, whitelist


def filter_sum_to_one(df: pd.DataFrame, comp_cols: List[str], low: float = 0.99, high: float = 1.01, logger=None) -> pd.DataFrame:
    sums = df[comp_cols].sum(axis=1)
    mask = (sums >= low) & (sums <= high)
    kept = df.loc[mask].copy()
    dropped = int((~mask).sum())
    if logger:
        logger.info(f"[filter_sum_to_one] kept={len(kept)} dropped={dropped} (range=[{low},{high}])")
    return kept


def round_composition(df: pd.DataFrame, comp_cols: List[str], ndigits: int = 3) -> pd.DataFrame:
    df_rounded = df.copy()
    df_rounded[comp_cols] = df_rounded[comp_cols].round(ndigits)
    return df_rounded


def deduplicate_by_composition(df: pd.DataFrame, comp_cols: List[str], target_col: str, logger=None) -> pd.DataFrame:
    """Deduplicate by composition rounded to three decimals, taking the median target.

    Mirrors the training preprocessing rule (dedup_by_formula): identical rounded
    elemental-fraction vectors are grouped and the target median is retained.
    """
    initial_count = len(df)
    df = df.copy()
    df[comp_cols] = df[comp_cols].round(3)
    df_dedup = df.groupby(comp_cols, as_index=False, sort=False)[target_col].median()
    if logger:
        removed = initial_count - len(df_dedup)
        logger.info(
            f"[deduplicate_by_composition] {initial_count} -> {len(df_dedup)} samples "
            f"(removed {removed} duplicate rows by rounded composition; target=median)"
        )
    return df_dedup


def normalize_composition(df: pd.DataFrame, comp_cols: List[str], logger=None) -> pd.DataFrame:
    comp_sum = df[comp_cols].sum(axis=1)
    comp_sum_safe = comp_sum.replace(0, np.nan)
    df[comp_cols] = df[comp_cols].div(comp_sum_safe, axis=0).fillna(0.0)
    if logger:
        logger.info("[normalize] 组成归一化完成，确保每行和为1")
    return df


def draw_gradient_hist(ax, data, bins=30, orientation='vertical', cmap_name='Blues'):
    n, bins_edges = np.histogram(data, bins=bins, density=True)
    cm = plt.get_cmap(cmap_name)
    for i in range(len(n)):
        if n[i] > 0:
            left, right = bins_edges[i], bins_edges[i + 1]
            if orientation == 'vertical':
                grad = np.linspace(0.2, 0.8, 100).reshape(100, 1)
                ax.imshow(grad, extent=[left, right, 0, n[i]],
                          aspect='auto', cmap=cm, origin='lower', zorder=1)
                rect = plt.Rectangle((left, 0), right - left, n[i],
                                     edgecolor='black', fill=False, linewidth=0.8, zorder=2)
            else:
                grad = np.linspace(0.2, 0.8, 100).reshape(1, 100)
                ax.imshow(grad, extent=[0, n[i], left, right],
                          aspect='auto', cmap=cm, origin='lower', zorder=1)
                rect = plt.Rectangle((0, left), n[i], right - left,
                                     edgecolor='black', fill=False, linewidth=0.8, zorder=2)
            ax.add_patch(rect)


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2(y_true, y_pred):
    y_bar = float(np.mean(y_true))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_bar) ** 2))
    return 1.0 - ss_res / ss_tot


def mape(y_true, y_pred):
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)


def plot_regression_combined(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path, logger):
    logger.info("生成回归拟合组合图...")

    residuals = y_true - y_pred
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())

    fig = plt.figure(figsize=(10, 12), dpi=300)
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[6, 1], hspace=0.04)
    gs_inner = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs_outer[0],
        width_ratios=[7, 1], height_ratios=[1, 7],
        wspace=0, hspace=0
    )

    ax_marg_x = fig.add_subplot(gs_inner[0, 0])
    ax_joint = fig.add_subplot(gs_inner[1, 0])
    ax_marg_y = fig.add_subplot(gs_inner[1, 1], sharey=ax_joint)
    ax_resid = fig.add_subplot(gs_outer[1, 0])

    fig.canvas.draw()
    pos_joint = ax_joint.get_position()
    pos_resid = ax_resid.get_position()
    ax_resid.set_position([pos_joint.x0, pos_resid.y0, pos_joint.width, pos_resid.height])

    r2_val = r2(y_true, y_pred)
    rmse_val = rmse(y_true, y_pred)
    mae_val = float(np.mean(np.abs(y_true - y_pred)))
    mape_val = mape(y_true, y_pred)
    n_samples = len(y_true)

    ax_joint.scatter(y_pred, y_true, c=y_true, cmap='RdYlBu_r',
                     marker='o', edgecolor='black', linewidth=0.5, s=40, alpha=1, zorder=10)
    ax_joint.plot([min_val, max_val], [min_val, max_val],
                  color='#40E0D0', linestyle='--', linewidth=1.5, zorder=5)
    ax_joint.set_xlim(min_val, max_val)
    ax_joint.set_ylim(min_val, max_val)
    ax_joint.tick_params(labelbottom=False, labelleft=True, labelsize=26)
    ax_joint.set_ylabel('True Density (g/cm³)', fontsize=28)

    ax_joint.text(0.05, 0.93, 'Model: XGBoost', transform=ax_joint.transAxes, fontweight='bold', fontsize=28)
    ax_joint.text(0.05, 0.86, f'$R^2$={r2_val:.4f}', transform=ax_joint.transAxes, fontsize=28)
    ax_joint.text(0.05, 0.79, f'RMSE={rmse_val:.4f} g/cm³', transform=ax_joint.transAxes, fontsize=28)
    ax_joint.text(0.05, 0.72, f'MAE={mae_val:.4f} g/cm³', transform=ax_joint.transAxes, fontsize=28)
    ax_joint.text(0.05, 0.65, f'MAPE={mape_val:.2f}%', transform=ax_joint.transAxes, fontsize=28)
    ax_joint.text(0.05, 0.58, f'N={n_samples}', transform=ax_joint.transAxes, fontsize=28)

    xx = np.linspace(min_val, max_val, 200)
    draw_gradient_hist(ax_marg_x, y_pred, bins=30, orientation='vertical', cmap_name='Blues')
    ax_marg_x.plot(xx, gaussian_kde(y_pred)(xx), color='#E67E22', linewidth=KDE_LINEWIDTH, zorder=5)
    ax_marg_x.set_xlim(min_val, max_val)
    ax_marg_x.tick_params(labelbottom=False, labelleft=False)

    draw_gradient_hist(ax_marg_y, y_true, bins=30, orientation='horizontal', cmap_name='Reds')
    ax_marg_y.plot(gaussian_kde(y_true)(xx), xx, color='#1ABC9C', linewidth=KDE_LINEWIDTH, zorder=5)
    ax_marg_y.set_ylim(min_val, max_val)
    ax_marg_y.tick_params(labelbottom=False, labelleft=False)

    ax_resid.scatter(y_pred, residuals, alpha=0.5, s=30, c='steelblue', edgecolor='black', linewidth=0.5)
    ax_resid.axhline(0, color='black', linestyle='--', linewidth=1, zorder=5)
    ax_resid.set_xlim(min_val, max_val)
    ax_resid.set_xlabel('Predicted Density (g/cm³)', fontsize=28)
    ax_resid.set_ylabel('Error', fontsize=28)
    ax_resid.tick_params(labelsize=26)

    fig.canvas.draw()
    for y_t in ax_resid.get_yticks():
        if y_t != 0:
            ax_resid.axhline(y_t, color='gray', linestyle='--', linewidth=0.8, alpha=0.3, zorder=1)

    plt.savefig(output_path / 'regression_fit_combined.jpg', dpi=600, bbox_inches='tight', format='jpeg')
    plt.close()
    logger.info(
        "回归拟合组合图已保存: "
        f"{display_path(output_path / 'regression_fit_combined.jpg')}"
    )


def main():
    SCRIPT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = SCRIPT_DIR.parent

    # 路径配置
    MODEL_FILE = PROJECT_ROOT / 'outputs' / 'Density293K' / 'models' / 'Density293K_model.json'
    WHITELIST_FILE = PROJECT_ROOT / 'data' / 'processed' / 'Density293K' / 'element_whitelist.csv'
    EXTERNAL_DATA_FILE = PROJECT_ROOT / 'data' / 'generalization_test' / 'Density.xlsx'
    OUTPUT_DIR = SCRIPT_DIR / 'result' / 'Density293K'
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(OUTPUT_DIR)
    logger.info("=" * 60)
    logger.info("Density293K 模型泛化能力测试")
    logger.info("=" * 60)
    logger.info(f"模型路径: {display_path(MODEL_FILE)}")
    logger.info(f"白名单路径: {display_path(WHITELIST_FILE)}")
    logger.info(f"泛化数据路径: {display_path(EXTERNAL_DATA_FILE)}")
    logger.info(f"输出目录: {display_path(OUTPUT_DIR)}")

    # 1. 检查文件
    for f, name in [(MODEL_FILE, "模型文件"), (WHITELIST_FILE, "白名单文件"), (EXTERNAL_DATA_FILE, "泛化数据文件")]:
        if not f.exists():
            logger.error(f"{name}不存在: {display_path(f)}")
            return
    logger.info("所有必需文件均存在")

    # 2. 加载白名单
    whitelist = load_whitelist(WHITELIST_FILE)
    logger.info(f"白名单元素数: {len(whitelist)}, 元素: {whitelist}")

    # 3. 加载数据
    df_external = pd.read_excel(EXTERNAL_DATA_FILE)
    logger.info(f"原始数据集形状: {df_external.shape}, 列: {df_external.columns.tolist()}")

    # 4. 数据预处理
    # 泛化数据集目标列为 'Density'，重命名为模型训练时的 'Density293K'
    target_col = 'Density293K'
    if 'Density' in df_external.columns and target_col not in df_external.columns:
        df_external = df_external.rename(columns={'Density': target_col})
        logger.info("目标列 'Density' 已重命名为 'Density293K'")

    all_comp_cols = [c for c in df_external.columns if c != target_col]
    df_external = basic_data_preprocessing(df_external, target_col, all_comp_cols)
    logger.info(f"基本预处理后样本数: {len(df_external)}")

    df_external, comp_cols = filter_by_whitelist(df_external, target_col, whitelist, logger)
    df_external = filter_sum_to_one(df_external, comp_cols, low=0.99, high=1.01, logger=logger)
    df_external = round_composition(df_external, comp_cols, ndigits=3)
    df_external = deduplicate_by_composition(df_external, comp_cols, target_col, logger=logger)
    df_external = normalize_composition(df_external, comp_cols, logger=logger)

    logger.info(f"最终用于测试的样本数: {len(df_external)}")
    logger.info(f"Density293K范围: [{df_external[target_col].min():.4f}, {df_external[target_col].max():.4f}]")

    df_external.to_csv(OUTPUT_DIR / 'preprocessed_external_data.csv', index=False)

    # 5. 提取特征
    X_external = df_external[comp_cols].copy()
    y_external = df_external[target_col].copy()

    # 6. 加载模型
    model = xgb.Booster()
    model.load_model(str(MODEL_FILE))
    logger.info("模型加载成功")

    model_feature_names = model.feature_names
    if model_feature_names is None:
        model_feature_names = X_external.columns.tolist()
    logger.info(f"模型特征数: {len(model_feature_names)}")

    # 7. 对齐特征顺序
    current_features = set(X_external.columns)
    model_features = set(model_feature_names)
    if current_features != model_features:
        missing = model_features - current_features
        extra = current_features - model_features
        if missing:
            logger.error(f"数据中缺少模型需要的特征: {missing}")
            return
        if extra:
            logger.warning(f"数据中存在模型不需要的特征（将被忽略）: {extra}")
    X_external = X_external[model_feature_names].copy()

    # 8. 预测
    dexternal = xgb.DMatrix(X_external)
    predict_nrounds = model.attr('predict_nrounds')
    if predict_nrounds is not None:
        y_pred = model.predict(dexternal, iteration_range=(0, int(predict_nrounds)))
        logger.info(f"使用predict_nrounds={predict_nrounds}进行预测")
    else:
        best_iter = getattr(model, 'best_iteration', None)
        if best_iter is not None:
            end = min(best_iter + 1, model.num_boosted_rounds())
            y_pred = model.predict(dexternal, iteration_range=(0, end))
        else:
            y_pred = model.predict(dexternal)

    # 9. 评估指标
    y_true = y_external.values
    r2_val = r2(y_true, y_pred)
    rmse_val = rmse(y_true, y_pred)
    mape_val = mape(y_true, y_pred)

    logger.info("=" * 60)
    logger.info("泛化测试结果:")
    logger.info(f"  R²    : {r2_val:.4f}")
    logger.info(f"  RMSE  : {rmse_val:.4f}")
    logger.info(f"  MAPE  : {mape_val:.2f}%")
    logger.info(f"  样本数: {len(y_true)}")
    logger.info("=" * 60)

    metrics = {
        'R2': float(r2_val), 'RMSE': float(rmse_val), 'MAPE': float(mape_val),
        'n_samples': int(len(y_true)),
        'y_min': float(y_true.min()), 'y_max': float(y_true.max()),
        'pred_min': float(y_pred.min()), 'pred_max': float(y_pred.max())
    }
    with open(OUTPUT_DIR / 'generalization_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    pd.DataFrame({
        'True_Density293K': y_true,
        'Predicted_Density293K': y_pred,
        'Residual': y_true - y_pred
    }).to_csv(OUTPUT_DIR / 'prediction_results.csv', index=False)

    # 10. 绘图
    plot_regression_combined(y_true, y_pred, OUTPUT_DIR, logger)

    logger.info("泛化测试完成！")


if __name__ == '__main__':
    main()
