import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.utils.path_display import display_path, install_relative_diagnostics

install_relative_diagnostics()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.manifold import TSNE
import seaborn as sns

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


ARIAL_REGULAR_PATH, ARIAL_BOLD_PATH = _arial_font_paths()
font_manager.fontManager.addfont(str(ARIAL_REGULAR_PATH))
font_manager.fontManager.addfont(str(ARIAL_BOLD_PATH))
ARIAL_FAMILY = font_manager.FontProperties(fname=str(ARIAL_REGULAR_PATH)).get_name()

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': [ARIAL_FAMILY],
    'axes.unicode_minus': False,
})

# 路径设置
script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, '..', '..', 'data', 'raw', 'Sciglass.csv')
output_dir = os.path.join(script_dir, 'output')
os.makedirs(output_dir, exist_ok=True)

# 读取数据
print("正在读取数据...")
df = pd.read_csv(data_path)
# Keep only chalcogen-containing compositions (at least one of S, Se or Te).
df = df[(df["S"].fillna(0.0) + df["Se"].fillna(0.0) + df["Te"].fillna(0.0)) > 1e-12].reset_index(drop=True)
print(f"数据形状: {df.shape}")

# 提取元素列（H到U，共62列）
element_cols = df.columns[:62].tolist()
print(f"元素列数量: {len(element_cols)}")
print(f"元素列范围: {element_cols[0]} 到 {element_cols[-1]}")

# 与模型预处理保持一致：先检查组成和，再按三位小数组成分组，最后归一化。
composition_df = (
    df[element_cols]
    .apply(pd.to_numeric, errors='coerce')
    .fillna(0.0)
)
composition_sum = composition_df.sum(axis=1)
valid_mask = composition_sum.between(0.99, 1.01, inclusive='both')
rounded_compositions = composition_df.loc[valid_mask].round(3)

composition_groups = (
    rounded_compositions
    .groupby(element_cols, as_index=False, sort=False, dropna=False)
    .size()
    .rename(columns={'size': 'SourceRecordCount'})
)
rounded_group_sum = composition_groups[element_cols].sum(axis=1)
if (rounded_group_sum <= 0).any():
    raise ValueError("Zero-sum composition group found after rounding.")

normalized_compositions = composition_groups[element_cols].div(
    rounded_group_sum,
    axis=0,
)
X = normalized_compositions.to_numpy(dtype=np.float64, copy=True)

retained_record_count = int(valid_mask.sum())
grouped_record_count = int(composition_groups['SourceRecordCount'].sum())
if grouped_record_count != retained_record_count:
    raise RuntimeError(
        "Composition grouping lost source records: "
        f"expected {retained_record_count}, found {grouped_record_count}."
    )

print(f"组成和在 [0.99, 1.01] 内的记录数: {retained_record_count}")
print(f"三位小数分组后的组成数: {len(composition_groups)}")
print(f"合并的重复记录数: {retained_record_count - len(composition_groups)}")
print(f"t-SNE特征矩阵形状: {X.shape}")

# 根据S、Te、Ge、Se的存在情况进行分类
S_present = normalized_compositions['S'].to_numpy() > 0
Te_present = normalized_compositions['Te'].to_numpy() > 0
Ge_present = normalized_compositions['Ge'].to_numpy() > 0
Se_present = normalized_compositions['Se'].to_numpy() > 0

# 创建分类标签（基于S、Te、Ge、Se四种元素的组合）
# 元素按固定顺序排列：S, Te, Ge, Se
labels = []
for i in range(len(composition_groups)):
    parts = []
    if S_present[i]:
        parts.append('S')
    if Te_present[i]:
        parts.append('Te')
    if Ge_present[i]:
        parts.append('Ge')
    if Se_present[i]:
        parts.append('Se')

    if len(parts) == 0:
        labels.append('Others')
    else:
        labels.append('+'.join(parts))

# 转换为数组
labels = np.array(labels)

# 统计每个类别的数量
unique_labels, counts = np.unique(labels, return_counts=True)
print("\n各类别样本数量:")
for label, count in sorted(zip(unique_labels, counts), key=lambda x: -x[1]):
    print(f"  {label}: {count}")

# 标题数量始终取自完成组成分组后实际返回的数据。
total_samples = len(composition_groups)
print(f"\n组成组总数: {total_samples}")

# 执行t-SNE降维
print("\n正在执行t-SNE降维...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000, verbose=1)
X_tsne = tsne.fit_transform(X)
print("t-SNE降维完成!")

# 创建DataFrame用于绘图
tsne_df = pd.DataFrame({
    'TSNE1': X_tsne[:, 0],
    'TSNE2': X_tsne[:, 1],
    'Category': labels
})

# ===== 定义类别顺序和颜色 =====
# 单元素类别（Others单独处理，放最后）
single_categories = ['S', 'Te', 'Ge', 'Se']
single_colors = [
    '#f57c6e',  # S     - 珊瑚红
    '#71b7ed',  # Te    - 天蓝色
    '#fae69e',  # Ge    - 浅黄色
    '#9b59b6',  # Se    - 紫色
]

# 双元素组合类别
double_categories = ['S+Te', 'S+Ge', 'S+Se', 'Te+Ge', 'Te+Se', 'Ge+Se']
double_colors = [
    '#b8aeeb',  # S+Te  - 淡紫色
    '#f2b56f',  # S+Ge  - 橙色
    '#e74c3c',  # S+Se  - 深红色
    '#88d8db',  # Te+Ge - 青色
    '#2ecc71',  # Te+Se - 翠绿色
    '#f39c12',  # Ge+Se - 金黄色
]

# 三元素及以上组合类别
triple_plus_categories = [
    'S+Te+Ge', 'S+Te+Se', 'S+Ge+Se', 'Te+Ge+Se', 'S+Te+Ge+Se'
]
triple_plus_colors = [
    '#f2a7da',  # S+Te+Ge    - 粉色
    '#1abc9c',  # S+Te+Se    - 深青色
    '#d35400',  # S+Ge+Se    - 深橙色
    '#3498db',  # Te+Ge+Se   - 蓝色
    '#34495e',  # S+Te+Ge+Se - 深灰蓝
]

# 合并所有定义（Others单独加在最后）
all_categories = single_categories + double_categories + triple_plus_categories
all_colors = single_colors + double_colors + triple_plus_colors
color_map = {cat: color for cat, color in zip(all_categories, all_colors)}
color_map['Others'] = '#84c3b7'  # Others - 青绿色

# 只保留数据中实际存在的类别，按预定义顺序排列，Others放最后
existing_categories = [cat for cat in all_categories if cat in tsne_df['Category'].values]

# 检查是否有未在预定义中的类别（安全检查）
for cat in tsne_df['Category'].unique():
    if cat not in color_map and cat != 'Others':
        print(f"  警告: 未预定义颜色的类别 '{cat}'，使用默认灰色")
        color_map[cat] = '#999999'
        existing_categories.append(cat)

# Others放最后
if 'Others' in tsne_df['Category'].values:
    existing_categories.append('Others')

print(f"\n实际存在的类别数: {len(existing_categories)}")
print(f"类别: {existing_categories}")

# 创建图形
fig, ax = plt.subplots(figsize=(16, 16))

# 给图例留出更多底部空间
ax.set_position([0.05, 0.22, 0.9, 0.73])

# 按照类别顺序绘制散点图（去掉黑色边框）
for category in existing_categories:
    mask = tsne_df['Category'] == category
    ax.scatter(tsne_df.loc[mask, 'TSNE1'],
               tsne_df.loc[mask, 'TSNE2'],
               c=color_map[category],
               label=f"{category}",
               alpha=0.7,
               s=25,
               edgecolors='none')

# 去掉坐标轴
ax.set_xticks([])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_visible(False)

# 设置标题
ax.set_title(f'Glass compositions ({total_samples})',
             fontsize=36, fontweight='bold', pad=20)

# 创建图例（放在图的下方，多列布局）
handles, labels_text = ax.get_legend_handles_labels()

# 为每个标签添加样本数量，并按数量降序排列（Others始终放最后）
legend_labels_with_counts = []
for label in labels_text:
    count = np.sum(tsne_df['Category'] == label)
    legend_labels_with_counts.append((label, count, f"{label} ({count})"))

# 分离Others和其他类别，其他按数量降序排列
others_items = [(h, lc) for h, (l, c, lc) in zip(handles, legend_labels_with_counts) if l == 'Others']
non_others = [(h, lc, c) for h, (l, c, lc) in zip(handles, legend_labels_with_counts) if l != 'Others']
non_others_sorted = sorted(non_others, key=lambda x: x[2], reverse=True)

sorted_handles = [h for h, lc, c in non_others_sorted] + [h for h, lc in others_items]
legend_labels = [lc for h, lc, c in non_others_sorted] + [lc for h, lc in others_items]

# 根据类别数量自动调整列数
n_categories = len(existing_categories)
if n_categories <= 4:
    ncol = n_categories
elif n_categories <= 8:
    ncol = 4
else:
    ncol = 4

legend = ax.legend(sorted_handles, legend_labels,
                   loc='upper center',
                   bbox_to_anchor=(0.5, -0.03),
                   ncol=ncol,
                   frameon=False,
                   fontsize=26,            # 字体增大（原22）
                   markerscale=7.0,
                   columnspacing=1.5,      # 列间距加大（原1.15）
                   handletextpad=0.5,      # 圆点与文字间距加大（原0.35）
                   handlelength=1.5,
                   labelspacing=1.2,       # 行间距加大（原默认0.5）
                   borderpad=0.5)

# 加粗图例文字，压缩到Word中更清晰
for text in legend.get_texts():
    text.set_fontweight('bold')

# 保存图形
output_path = os.path.join(output_dir, 'tsne_visualization.jpg')
plt.savefig(output_path, dpi=600, bbox_inches='tight', format='jpeg')
print(f"\n图形已保存至: {display_path(output_path)}")

# 保存结果数据
result_df = pd.DataFrame({
    'CompositionGroupID': np.arange(1, total_samples + 1),
    'SourceRecordCount': composition_groups['SourceRecordCount'].to_numpy(),
    'RoundedCompositionSum': rounded_group_sum.to_numpy(),
    'TSNE_Dim1': X_tsne[:, 0],
    'TSNE_Dim2': X_tsne[:, 1],
    'Category': tsne_df['Category']
})
result_csv_path = os.path.join(output_dir, 'tsne_results.csv')
result_df.to_csv(result_csv_path, index=False)
print(f"结果数据已保存至: {display_path(result_csv_path)}")

print("\n分析完成！")
