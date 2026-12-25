#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
高级科研可视化：径向柱状图 + 中央摘要图（终极版）

本次修改（基于终极版）：
1) 所有字体大小 +2
2) 所有文本补充 fontweight='bold'
3) y轴标签 "Number" 左移到 -0.26
"""

import os
import sys
import warnings
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.utils.path_display import (
    display_path,
    install_relative_diagnostics,
    sanitize_text,
)

install_relative_diagnostics()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle
import matplotlib.patheffects as pe

warnings.filterwarnings('ignore')

# ========== 路径设置 ==========
script_dir = os.path.dirname(os.path.abspath(__file__))
CSV_NAME = os.path.join(script_dir, '..', '..', 'data', 'raw', 'Sciglass.csv')
output_dir = os.path.join(script_dir, 'output')
os.makedirs(output_dir, exist_ok=True)
OUTPUT_JPG = os.path.join(output_dir, 'radial_property_summary.jpg')

# 7个目标性质列
TARGET_PROPERTIES = [
    'Density293K', 'Tg', 'RefractiveIndex',
    'YoungModulus', 'ShearModulus', 'Microhardness', 'CTE'
]

# 排除列（性质列 + 其他非元素列）
EXCLUDE_COLS = TARGET_PROPERTIES + ['AbbeNum', 'PoissonRatio']

# 固定颜色映射
PROPERTY_COLORS = {
    'Density293K': '#C7E3F6',
    'Tg': '#E97A6F',
    'RefractiveIndex': '#EAB16E',
    'YoungModulus': '#80BEB3',
    'ShearModulus': '#72B0DE',
    'Microhardness': '#E2A6C9',
    'CTE': '#B3ABD4'
}

# 性质简称映射
PROPERTY_SHORT = {
    'Density293K': 'ρ',
    'Tg': 'Tg',
    'RefractiveIndex': 'n',
    'YoungModulus': 'E',
    'ShearModulus': 'G',
    'Microhardness': 'H',
    'CTE': 'CTE'
}

# ========== 字体设置 ==========
def _arial_font_paths():
    """Return platform-specific Arial font files for reproducible figures."""
    windows_fonts = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
    candidates = (
        (
            Path('/System/Library/Fonts/Supplemental/Arial.ttf'),
            Path('/System/Library/Fonts/Supplemental/Arial Bold.ttf'),
        ),
        (Path('/Library/Fonts/Arial.ttf'), Path('/Library/Fonts/Arial Bold.ttf')),
        (windows_fonts / 'arial.ttf', windows_fonts / 'arialbd.ttf'),
    )
    for regular, bold in candidates:
        if regular.is_file() and bold.is_file():
            return regular, bold
    raise FileNotFoundError('Arial and Arial Bold are required for manuscript figures.')


def setup_fonts():
    """Set ordinary manuscript text to Arial on macOS and Windows."""
    try:
        regular_path, bold_path = _arial_font_paths()
        font_manager.fontManager.addfont(str(regular_path))
        font_manager.fontManager.addfont(str(bold_path))
        arial_family = font_manager.FontProperties(fname=str(regular_path)).get_name()
        plt.rcParams.update({
            'font.family': 'sans-serif',
            'font.sans-serif': [arial_family],
            'axes.unicode_minus': False,
            'mathtext.fontset': 'custom',
            'mathtext.rm': arial_family,
            'mathtext.it': f'{arial_family}:italic',
            'mathtext.bf': f'{arial_family}:bold',
            'mathtext.sf': arial_family,
            'mathtext.fallback': 'stixsans',
            'mathtext.default': 'it',
        })

        print(f"✓ 字体设置成功: {arial_family}")
    except Exception as e:
        print(f"⚠ 字体设置警告: {sanitize_text(e)}")
        print("  将使用系统默认字体")


# ========== 数据加载与处理（保持不变）==========
def load_and_identify_elements(csv_path):
    """加载CSV并识别元素列"""
    df = pd.read_csv(csv_path)
    # Keep only chalcogen-containing compositions (at least one of S, Se or Te).
    df = df[(df["S"].fillna(0.0) + df["Se"].fillna(0.0) + df["Te"].fillna(0.0)) > 1e-12].reset_index(drop=True)
    print(f"\n{'=' * 60}")
    print(f"数据加载完成: {len(df)} 行")

    # 识别元素列：所有列 - 排除列
    all_cols = df.columns.tolist()
    element_cols = [col for col in all_cols if col not in EXCLUDE_COLS]

    print(f"元素列数量: {len(element_cols)}")
    print(f"元素列示例 (前10个): {element_cols[:10]}")

    return df, element_cols


def calculate_n_elements(df, element_cols):
    """
    计算每一行的n_elements（元素列中>0的列数）
    严格按照原始数值，不做任何清洗
    """
    # 对每一行，统计元素列中>0的数量
    n_elements = (df[element_cols] > 0).sum(axis=1)

    print(f"\nn_elements 统计:")
    print(f"  最小值: {n_elements.min()}")
    print(f"  最大值: {n_elements.max()}")
    print(f"  平均值: {n_elements.mean():.2f}")

    return n_elements


def compute_property_statistics(df, n_elements):
    """
    计算每个性质的统计数据
    返回: 字典 {property: {'total': int, 'distribution': {k: count}}}
    """
    stats = {}

    print(f"\n{'=' * 60}")
    print("性质统计:")

    for prop in TARGET_PROPERTIES:
        # Valid target values: finite and strictly positive, matching the final
        # modeling preprocessing (removes invalid non-positive CTE targets).
        s = pd.to_numeric(df[prop], errors="coerce")
        valid_mask = np.isfinite(s) & (s > 0)
        total_count = int(valid_mask.sum())

        # 统计每个k的数量
        distribution = {}
        if total_count > 0:
            valid_n_elements = n_elements[valid_mask]
            for k in sorted(valid_n_elements.unique()):
                count = (valid_n_elements == k).sum()
                if count > 0:
                    distribution[k] = count

        stats[prop] = {
            'total': total_count,
            'distribution': distribution
        }

        print(f"\n  {prop}:")
        print(f"    总样本量: {total_count}")
        print(f"    n_elements分布: {distribution}")

    return stats


def sort_properties_by_total(stats):
    """
    按total_count从大到小排序性质
    返回: 排序后的性质列表
    """
    sorted_props = sorted(
        TARGET_PROPERTIES,
        key=lambda p: stats[p]['total'],
        reverse=True
    )

    print(f"\n{'=' * 60}")
    print("性质排序 (按样本量从大到小):")
    for i, prop in enumerate(sorted_props, 1):
        print(f"  {i}. {prop}: {stats[prop]['total']}")

    return sorted_props


# ========== 绘图函数 ==========
def create_radial_plot(stats, sorted_props):
    """
    创建完整的径向柱状图
    """
    # 创建高分辨率画布
    fig = plt.figure(figsize=(14, 14), dpi=300, facecolor='white')
    ax = fig.add_subplot(111, polar=True)

    # 在绘制前设置极坐标参数
    ax.set_theta_zero_location('N')  # 0度在上方（12点方向）
    ax.set_theta_direction(-1)  # 顺时针方向

    # 参数设置
    r0 = 2.05  # 外圈柱底部半径
    Hspan = 1.2  # 外圈柱统一可视高度跨度
    gap_deg = 5  # 性质组间的间隔角度（度）
    gap_rad = np.deg2rad(gap_deg)  # 转换为弧度

    # 标签更靠近柱顶
    LABEL_PAD = 0.20
    label_r_unified = r0 + Hspan + LABEL_PAD

    # 计算每个性质组的角度分配
    n_props = len(sorted_props)
    total_gap_rad = gap_rad * n_props
    usable_rad = 2 * np.pi - total_gap_rad
    angle_per_prop_rad = usable_rad / n_props

    # 开始绘制
    theta_start_rad = 0

    for prop_idx, prop in enumerate(sorted_props):
        prop_data = stats[prop]
        distribution = prop_data['distribution']

        if len(distribution) == 0:
            theta_start_rad += angle_per_prop_rad + gap_rad
            continue

        # 计算该组的maxP（用于归一化）
        maxP = max(distribution.values())

        # 按k升序排序（1e, 2e, 3e, ...）
        sorted_items = sorted(distribution.items(), key=lambda x: x[0])

        # 计算每根柱的角度宽度（弧度）
        n_bars = len(sorted_items)
        bar_width_rad = angle_per_prop_rad / n_bars
        bar_gap_rad = bar_width_rad * 0.05  # 柱间小间隔
        bar_width_actual_rad = bar_width_rad - bar_gap_rad

        # 绘制该组的所有柱
        theta_rad = theta_start_rad
        color = PROPERTY_COLORS[prop]

        for k, count in sorted_items:
            # count=0不显示
            if count <= 0:
                theta_rad += bar_width_rad
                continue

            # 计算归一化高度
            bar_height_vis = (count / maxP) * Hspan

            # 使用 polar 原生 ax.bar()
            theta_center_rad = theta_rad + bar_width_actual_rad / 2

            ax.bar(
                theta_center_rad,  # 中心角度（弧度）
                bar_height_vis,  # 高度
                width=bar_width_actual_rad,  # 宽度（弧度）
                bottom=r0,  # 底部半径
                color=color,
                edgecolor='white',
                linewidth=2,
                alpha=0.85,
                align='center'
            )

            # ====== 标签（径向排版 + 自动翻转 + 描边） ======
            label_theta_rad = theta_center_rad
            theta_deg = np.degrees(label_theta_rad)

            short_name = PROPERTY_SHORT[prop]
            label_text = f"{short_name}_{k}e"

            # 极坐标角度转屏幕角度
            screen_angle = 90 - theta_deg
            rotation = screen_angle

            # 强制可读：把 rotation 压到 [-90, 90]
            ha = 'left'
            if rotation > 90:
                rotation -= 180
                ha = 'right'
            elif rotation < -90:
                rotation += 180
                ha = 'right'

            # 标签本体：白色描边（干净且醒目）  【fontsize 24→26】
            txt = ax.text(
                label_theta_rad, label_r_unified, label_text,
                rotation=rotation,
                ha=ha, va='center',
                fontsize=26,
                fontweight='bold',
                rotation_mode='anchor',
                color='black',
                zorder=100
            )
            txt.set_path_effects([pe.withStroke(linewidth=3.2, foreground="white", alpha=0.9)])

            theta_rad += bar_width_rad

        # 绘制该组的弧形网格刻度
        draw_arc_grid(
            ax, r0, Hspan, theta_start_rad, theta_start_rad + angle_per_prop_rad, maxP
        )

        theta_start_rad += angle_per_prop_rad + gap_rad

    # 绘制中央摘要柱状图
    draw_central_summary(ax, stats, sorted_props, r0)

    # 调整y轴范围
    ax.set_ylim(0, r0 + Hspan + 0.62)
    ax.axis('off')

    plt.tight_layout()
    return fig


def draw_arc_grid(ax, r0, Hspan, theta_start_rad, theta_end_rad, maxP):
    """
    在指定角度范围内绘制弧形网格和刻度
    【fontsize 20→22, 补充 fontweight='bold'】
    """
    n_ticks = 5

    # 计算角度范围，用于分散刻度值
    angle_span_rad = theta_end_rad - theta_start_rad

    for i in range(1, n_ticks + 1):  # i=1..5，不包括0
        # 计算刻度值
        tick_value = int(round(maxP * i / n_ticks))

        # 计算半径
        r = r0 + Hspan * (i / n_ticks)

        # 绘制浅色弧形网格线（保持不变）
        theta_range_rad = np.linspace(theta_start_rad, theta_end_rad, 50)

        ax.plot(
            theta_range_rad, [r] * len(theta_range_rad),
            color='#9A9A9A',
            linestyle='--',
            linewidth=0.80,
            alpha=0.35,
            zorder=1
        )

        # 刻度值沿弧线分散显示  【fontsize 20→22】
        label_theta_rad = theta_start_rad + (i - 0.5) * (angle_span_rad / n_ticks)
        label_r = r + 0.05

        ax.text(
            label_theta_rad, label_r, str(tick_value),
            ha='center', va='center',
            fontsize=22,
            fontweight='bold',
            color='#666666',
            alpha=1.00
        )



def draw_central_summary(ax, stats, sorted_props, r0):
    """
    在中心绘制摘要柱状图
    【所有字体 +2, 补充加粗, y轴标签左移到 -0.26】
    """
    # 创建中心遮罩圆
    center_r = 2.02
    circle = Circle((0, 0), center_r, transform=ax.transData._b,
                    facecolor='white', edgecolor='#333333', linewidth=2.5, zorder=10)
    ax.add_patch(circle)

    # 准备数据
    totals = [stats[prop]['total'] for prop in sorted_props]
    colors = [PROPERTY_COLORS[prop] for prop in sorted_props]
    short_names = [PROPERTY_SHORT[prop] for prop in sorted_props]

    # 严格居中的inset_axes
    w = 0.30
    h = 0.30
    inset_ax = ax.inset_axes([0.52 - w / 2, 0.5 - h / 2, w, h], transform=ax.transAxes)

    # 提升层级并设置白色背景
    inset_ax.set_zorder(200)
    inset_ax.patch.set_alpha(1)
    inset_ax.patch.set_facecolor('white')

    # 柱子无边框
    bars = inset_ax.bar(range(len(sorted_props)), totals, color=colors,
                        edgecolor='none', linewidth=0, alpha=0.85)

    # 标注数值  【fontsize 20→22, 补充 fontweight='bold'】
    for i, (bar, total) in enumerate(zip(bars, totals)):
        height = bar.get_height()
        inset_ax.text(bar.get_x() + bar.get_width() / 2., height + max(totals) * 0.015,
                      f'{total}',
                      ha='center', va='bottom',
                      fontsize=22, fontweight='bold')

    # x轴标签  【fontsize 26→28】
    inset_ax.set_xticks(range(len(sorted_props)))
    inset_ax.set_xticklabels(
        short_names,
        rotation=45,
        ha='center',
        fontsize=28,
        fontweight='bold',
    )

    # y轴标签  【fontsize 26→28】
    inset_ax.set_ylabel('Number', fontsize=28, fontweight='bold')

    # y轴标签位置：左移到 -0.26 避免重叠
    inset_ax.yaxis.set_label_coords(-0.26, 0.5)

    # 增加边距
    inset_ax.margins(x=0.02)

    inset_ax.spines['top'].set_visible(False)
    inset_ax.spines['right'].set_visible(False)
    inset_ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8)
    inset_ax.set_ylim(0, max(totals) * 1.15)

    # y轴刻度  【labelsize 20→22】
    inset_ax.tick_params(axis='y', labelsize=22)
    # x轴刻度  【labelsize 24→26】
    inset_ax.tick_params(axis='x', labelsize=26)

    # 设置居中锚点
    inset_ax.figure.canvas.draw_idle()
    inset_ax.set_anchor('C')


# ========== 主函数 ==========
def main():
    """主流程"""
    print("=" * 60)
    print("高级科研可视化：径向柱状图生成器（字体放大+加粗版）")
    print("=" * 60)

    # 设置字体
    setup_fonts()

    # 加载数据
    df, element_cols = load_and_identify_elements(CSV_NAME)

    # 计算n_elements
    n_elements = calculate_n_elements(df, element_cols)

    # 计算性质统计
    stats = compute_property_statistics(df, n_elements)

    # 排序性质
    sorted_props = sort_properties_by_total(stats)

    # 创建图表
    print(f"\n{'=' * 60}")
    print("开始绘制图表...")
    fig = create_radial_plot(stats, sorted_props)

    # 保存图表
    print(f"\n保存图表:")
    fig.savefig(OUTPUT_JPG, dpi=600, bbox_inches='tight', facecolor='white', format='jpeg')
    print(f"  ✓ JPG: {display_path(OUTPUT_JPG)}")

    print(f"\n{'=' * 60}")
    print("✓ 所有任务完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
