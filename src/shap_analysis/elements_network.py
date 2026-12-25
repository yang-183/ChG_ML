"""Element interaction network plot - from baseline"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import networkx as nx
from typing import Optional, Dict, Any, List
from pathlib import Path

from src.utils.path_display import display_path, sanitize_text


FONT_SCALE = 1.0
FONT_FAMILY = 'Arial'
ELEMENT_LABEL_BASE = 34.0
LEGEND_TITLE_BASE = 40.0
LEGEND_VALUE_BASE = 30.0
COLORBAR_TICK_BASE = 28.0
COLORBAR_LABEL_BASE = 40.0
LABEL_RADIAL_SCALE_NEAR_VERTICAL = 0.36
LABEL_RADIAL_SCALE_GENERAL = 0.32

plt.rcParams['font.family'] = FONT_FAMILY


def _scaled_font(base_size: float) -> int:
    """Scale fonts consistently for the interaction network figure."""
    return int(round(base_size * FONT_SCALE))


def sort_nodes_by_importance(nodes, node_importance):
    """Sort nodes deterministically by descending importance, then by name."""
    return sorted(
        list(nodes),
        key=lambda node: (-float(node_importance.get(node, 0.0)), str(node)),
    )


def compute_radial_label_positions(
    nodes,
    pos,
    center_x: float,
    center_y: float,
    *,
    offset_axes: Optional[float] = None,
    radial_scale_general: Optional[float] = None,
    radial_scale_near_vertical: Optional[float] = None,
    vertical_dx_threshold: float = 0.08,
):
    """Compute outward radial label positions and horizontal alignment."""
    label_pos = {}
    label_alignments = {}
    for node in nodes:
        x, y = pos[node]
        dx = x - center_x
        dy = y - center_y
        norm = float(np.hypot(dx, dy))
        if norm <= 1e-12:
            ux, uy = 0.0, 0.0
        else:
            ux, uy = dx / norm, dy / norm

        if offset_axes is not None:
            offset = float(offset_axes)
        else:
            radial_scale = (
                float(radial_scale_near_vertical)
                if abs(dx) < vertical_dx_threshold
                else float(radial_scale_general)
            )
            offset = norm * radial_scale

        lx = x + ux * offset
        ly = y + uy * offset
        label_pos[node] = (lx, ly)
        if lx > center_x + 0.05:
            label_alignments[node] = 'left'
        elif lx < center_x - 0.05:
            label_alignments[node] = 'right'
        else:
            label_alignments[node] = 'center'

    return label_pos, label_alignments


def _apply_uniform_image_margins(image_path: Path, margin_px: int, trim_threshold: int) -> None:
    """Trim outer whitespace to actual content, then add equal padding on all sides."""
    from PIL import Image

    with Image.open(image_path) as img:
        dpi = img.info.get('dpi', (600, 600))
        rgb_img = img.convert('RGB')
        arr = np.asarray(rgb_img)

    content_mask = np.any(arr < trim_threshold, axis=2)
    if not np.any(content_mask):
        return

    ys, xs = np.nonzero(content_mask)
    left = int(xs.min())
    right = int(xs.max()) + 1
    top = int(ys.min())
    bottom = int(ys.max()) + 1

    cropped = rgb_img.crop((left, top, right, bottom))
    canvas = Image.new(
        'RGB',
        (cropped.width + 2 * margin_px, cropped.height + 2 * margin_px),
        'white',
    )
    canvas.paste(cropped, (margin_px, margin_px))
    canvas.save(image_path, dpi=dpi, quality=95, subsampling=0)


def create_shap_ordered_circular_layout(G, node_importance):
    """按SHAP重要性降序排列节点（顺时针）"""
    sorted_nodes = sort_nodes_by_importance(G.nodes(), node_importance)
    n_nodes = len(sorted_nodes)
    pos = {}
    for i, node in enumerate(sorted_nodes):
        angle_deg = 90.0 - i * (360.0 / n_nodes)
        angle_rad = np.radians(angle_deg)
        pos[node] = (np.cos(angle_rad), np.sin(angle_rad))
    return pos


def plot_element_interaction_network_all(
    G_abs: np.ndarray,
    shap_summary_df: pd.DataFrame,
    feature_names: List[str],
    comp_cols: List[str],
    output_dir: str,
    dpi: int = 300,
    top_k_edges: int = 20,
    style_overrides: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Plot element interaction network (Top-K edges only)

    Args:
        G_abs: Absolute interaction matrix
        shap_summary_df: SHAP summary dataframe
        feature_names: Feature names list
        comp_cols: Composition column names
        output_dir: Output directory
        dpi: DPI for saving
        top_k_edges: Number of top edges to show
    """
    print(f"[SHAP] Drawing element interaction network (Top-{top_k_edges} edges)...")

    try:
        # 1. Use all elements
        all_elements = comp_cols
        if len(all_elements) == 0:
            print("[SHAP] No elements found, skipping network plot")
            return None

        # 2. Find element feature indices
        elem_indices = [i for i, f in enumerate(feature_names) if f in comp_cols]
        elem_names = [feature_names[i] for i in elem_indices]
        
        if len(elem_indices) == 0:
            print("[SHAP] No element features found, skipping network plot")
            return None
        
        # 3. Extract element-element interaction submatrix
        G_elem_abs = G_abs[np.ix_(elem_indices, elem_indices)]
        print(f"[SHAP] Number of elements: {len(elem_names)}")
        
        # 4. Collect all edges and their strengths
        edges_data = []
        for i in range(len(elem_names)):
            for j in range(i + 1, len(elem_names)):
                abs_weight = float(G_elem_abs[i, j])
                if abs_weight > 1e-8:
                    edges_data.append({
                        'source': elem_names[i],
                        'target': elem_names[j],
                        'abs_weight': abs_weight,
                        'i': i,
                        'j': j
                    })
        
        if len(edges_data) == 0:
            print("[SHAP] Interaction matrix is empty, skipping network plot")
            return None
        
        # 5. Sort by absolute strength and keep Top-K
        edges_data_sorted = sorted(edges_data, key=lambda x: x['abs_weight'], reverse=True)
        edges_data_top = edges_data_sorted[:top_k_edges]
        print(f"[SHAP] Selected Top-{len(edges_data_top)} edges from {len(edges_data)} total edges")

        # 6. Calculate global max for normalization
        max_abs_all = float(max(edge['abs_weight'] for edge in edges_data_top))
        if max_abs_all == 0:
            print("[SHAP] No valid interactions, skipping network plot")
            return None
        
        print(f"[SHAP] Top-{len(edges_data_top)} edge interaction strength range: [0, {max_abs_all:.6g}]")
        
        # 7. Create network graph (only nodes involved in Top-K edges)
        G_net = nx.Graph()
        involved_nodes = set()
        for edge in edges_data_top:
            involved_nodes.add(edge['source'])
            involved_nodes.add(edge['target'])
        
        # 8. Calculate node sizes (based on SHAP contribution)
        node_sizes = {}
        for elem in involved_nodes:
            if elem in shap_summary_df['feature'].values:
                importance = float(shap_summary_df[shap_summary_df['feature'] == elem]['importance'].iloc[0])
                node_sizes[elem] = importance
            else:
                node_sizes[elem] = 0.0
        
        # Add nodes
        for elem in involved_nodes:
            G_net.add_node(elem, size=node_sizes.get(elem, 0))
        
        # Add Top-K edges
        for edge in edges_data_top:
            G_net.add_edge(edge['source'], edge['target'], abs_weight=edge['abs_weight'])
        
        print(f"[SHAP] Network contains {len(G_net.nodes())} nodes, {len(G_net.edges())} edges")

        # 9. Remove isolated nodes
        isolated_nodes = list(nx.isolates(G_net))
        if isolated_nodes:
            G_net.remove_nodes_from(isolated_nodes)
        
        if len(G_net.nodes) == 0 or len(G_net.edges) == 0:
            print("[SHAP] No valid network after filtering, skipping plot")
            return None
        
        print(f"[SHAP] After filtering: nodes={len(G_net.nodes)}, edges={len(G_net.edges)}")
        
        style: Dict[str, Any] = {
            'figsize': (12.4, 10.8),
            'width_ratios': [0.04, 5.10, 1.60],
            'wspace': 0.01,
            'top': 0.965,
            'bottom': 0.04,
            'left': 0.03,
            'right': 0.985,
            'center_x': 0.425,
            'center_y': 0.50,
            'radius': 0.38,
            'circle_bg_color': 'lightgray',
            'circle_bg_alpha': 0.20,
            'edge_cmap_colors': ['#FAE8D6', '#E57025', '#BE1E10', '#660800'],
            'edge_width_mode': 'constant',
            'edge_width_constant': 10.82,
            'edge_width_min': 3.36,
            'edge_width_max': 12.48,
            'edge_alpha_mode': 'scaled',
            'edge_alpha_constant': 0.90,
            'edge_alpha_min': 0.50,
            'edge_alpha_max': 1.00,
            'draw_strong_edges_on_top': True,
            'node_size_mode': 'uniform',
            'node_uniform_size': 1771.2,
            'node_color_mode': 'importance',
            'node_uniform_color': '#546E7A',
            'node_cmap_colors': ['#BDD0DF', '#6B9CC0', '#2B5DBF', '#05175A'],
            'show_linewidth_legend': False,
            'show_node_legend': True,
            'node_legend_mode': 'color',
            'node_colorbar_panel': 'right',
            'node_colorbar_title': 'Feature\nImportance',
            'node_colorbar_title_orientation': 'horizontal',
            'node_colorbar_label_x': 0.68,
            'node_colorbar_label_y': 0.81,
            'line_legend_title': "Interaction Strength\n(Line Width)",
            'node_legend_title': "Feature Importance\n(Node Size)",
            'line_step': 0.11,
            'line_title_x': 0.54,
            'line_title_y': 0.94,
            'line_x0': 0.16,
            'line_x1': 0.38,
            'line_value_x': 0.50,
            'line_y_start': 0.71,
            'node_title_x': 0.54,
            'node_title_y': 0.405,
            'node_x': 0.24,
            'node_value_x': 0.50,
            'node_y_start': 0.24,
            'node_colorbar_x': 0.43,
            'node_colorbar_y': 0.56,
            'node_colorbar_w': 0.11,
            'node_colorbar_h': 0.216,
            'edge_colorbar_x': 0.43,
            'edge_colorbar_y': 0.12,
            'edge_colorbar_w': 0.11,
            'edge_colorbar_h': 0.216,
            'edge_colorbar_title': 'Interaction\nStrength',
            'edge_colorbar_title_orientation': 'horizontal',
            'edge_colorbar_label_x': 0.68,
            'edge_colorbar_label_y': 0.39,
            'element_label_base': ELEMENT_LABEL_BASE * 1.8,
            'legend_title_base': LEGEND_TITLE_BASE,
            'legend_value_base': LEGEND_VALUE_BASE,
            'node_colorbar_title_base': LEGEND_TITLE_BASE * 1.1 + 2.0,
            'node_colorbar_tick_base': LEGEND_VALUE_BASE * 1.4,
            'colorbar_tick_base': COLORBAR_TICK_BASE,
            'colorbar_label_base': COLORBAR_LABEL_BASE,
            'edge_colorbar_tick_base': COLORBAR_TICK_BASE * 1.4,
            'edge_colorbar_title_base': COLORBAR_LABEL_BASE * 1.1 + 2.0,
            'label_offset_axes': 0.061,
            'label_offset_scale': 0.72,
            'save_bbox_tight': True,
            'save_pad_inches': 0.03,
            'postprocess_equal_margin': False,
            'postprocess_margin_px': 36,
            'postprocess_trim_threshold': 248,
        }
        if style_overrides:
            style.update(style_overrides)

        # 10. Create figure - wide three-panel canvas for robust layout
        fig = plt.figure(figsize=style['figsize'])
        gs = gridspec.GridSpec(
            1, 3,
            width_ratios=style['width_ratios'],
            wspace=style['wspace'],
            top=style['top'], bottom=style['bottom'], left=style['left'], right=style['right']
        )
        
        ax_legend = fig.add_subplot(gs[0, 0])
        ax_network = fig.add_subplot(gs[0, 1])
        ax_cbar = fig.add_subplot(gs[0, 2])
        
        ax_legend.axis('off')
        ax_legend.set_anchor('C')
        ax_cbar.axis('off')
        
        # 11. Network area settings
        CENTER_X = style['center_x']
        CENTER_Y = style['center_y']
        RADIUS = style['radius']
        
        # Draw light gray circle background
        circle_bg = plt.Circle(
            (CENTER_X, CENTER_Y), RADIUS,
            color=style['circle_bg_color'], alpha=style['circle_bg_alpha'], zorder=0
        )
        ax_network.add_patch(circle_bg)
        ax_network.set_xlim(0, 1)
        ax_network.set_ylim(0, 1)
        ax_network.set_aspect('equal')
        ax_network.axis('off')

        # 12. Circular layout ordered by SHAP importance
        sorted_nodes = sort_nodes_by_importance(G_net.nodes(), node_sizes)
        layout_graph = nx.Graph()
        layout_graph.add_nodes_from(sorted_nodes)
        pos = create_shap_ordered_circular_layout(layout_graph, node_sizes)
        pos_adjusted = {node: (CENTER_X + RADIUS * x, CENTER_Y + RADIUS * y) for node, (x, y) in pos.items()}
        
        # 13. Edge colors and widths (using absolute values and global normalization)
        edges = list(G_net.edges())
        max_abs_interaction = float(max_abs_all)
        
        # Visual mapping parameters
        MIN_WIDTH = style['edge_width_min']
        MAX_WIDTH = style['edge_width_max']
        MIN_ALPHA = style['edge_alpha_min']
        MAX_ALPHA = style['edge_alpha_max']
        
        edge_cmap = LinearSegmentedColormap.from_list(
            'edge_strength_cmap', style['edge_cmap_colors'], N=256
        )
        
        edge_draw_records = []
        
        for u, v in edges:
            aw = G_net[u][v]['abs_weight']
            strength_ratio = aw / max_abs_interaction
            if style['edge_width_mode'] == 'constant':
                width = style['edge_width_constant']
            else:
                width = MIN_WIDTH + strength_ratio * (MAX_WIDTH - MIN_WIDTH)
            if style['edge_alpha_mode'] == 'constant':
                alpha = style['edge_alpha_constant']
            else:
                alpha = MIN_ALPHA + strength_ratio * (MAX_ALPHA - MIN_ALPHA)
            color = edge_cmap(strength_ratio)[:3]
            edge_draw_records.append({
                'edge': (u, v),
                'abs_weight': aw,
                'strength_ratio': strength_ratio,
                'width': width,
                'alpha': alpha,
                'color': color,
            })

        if style['draw_strong_edges_on_top']:
            edge_draw_records.sort(key=lambda record: record['abs_weight'])

        # 14. Draw edges (each edge separately due to different alphas)
        for draw_idx, record in enumerate(edge_draw_records):
            u, v = record['edge']
            nx.draw_networkx_edges(
                G_net, pos_adjusted, edgelist=[(u, v)],
                width=record['width'], edge_color=[record['color']],
                alpha=record['alpha'], ax=ax_network,
                connectionstyle='arc3',
                arrows=False,
                min_source_margin=0,
                min_target_margin=0,
            )
        
        # 15. Node sizes: Min-Max normalization
        node_list = sorted_nodes
        node_importance_values = [float(node_sizes.get(node, 0.0)) for node in node_list]
        
        if node_importance_values and max(node_importance_values) > 0:
            max_imp = float(max(node_importance_values))
            min_imp = float(min(node_importance_values))
            if max_imp > min_imp:
                node_size_scaled = [259.2 + 1512 * (imp - min_imp) / (max_imp - min_imp) for imp in node_importance_values]
            else:
                node_size_scaled = [950.4] * len(node_list)
        else:
            node_size_scaled = [950.4] * len(node_list)
        
        if style['node_size_mode'] == 'uniform':
            node_draw_sizes = [style['node_uniform_size']] * len(node_list)
        else:
            node_draw_sizes = node_size_scaled

        print(f"[SHAP] Node size range: {min(node_draw_sizes):.0f} - {max(node_draw_sizes):.0f} pixels")

        # 16. Draw nodes
        node_cmap = LinearSegmentedColormap.from_list(
            'node_importance_cmap', style['node_cmap_colors'], N=256
        )
        max_node_imp = float(max(node_importance_values)) if node_importance_values else 1.0
        min_node_imp = float(min(node_importance_values)) if node_importance_values else 0.0
        if node_importance_values and max_node_imp > min_node_imp:
            node_norm = Normalize(vmin=min_node_imp, vmax=max_node_imp)
        else:
            epsilon = max(1e-6, abs(max_node_imp) * 0.01 + 1e-6)
            node_norm = Normalize(vmin=min_node_imp - epsilon, vmax=max_node_imp + epsilon)

        if style['node_color_mode'] == 'importance':
            node_draw_colors = [node_cmap(node_norm(node_sizes.get(node, 0.0))) for node in node_list]
        else:
            node_draw_colors = style['node_uniform_color']

        node_collection = nx.draw_networkx_nodes(
            G_net, pos_adjusted, nodelist=node_list,
            node_size=node_draw_sizes, node_color=node_draw_colors,
            edgecolors='none', linewidths=0, alpha=1.0, ax=ax_network
        )
        node_collection.set_zorder(10)
        
        # 17. Draw node labels (radial outward from center)
        ax_box = ax_network.get_position()
        fig_w_in, fig_h_in = fig.get_size_inches()
        axis_span_in = min(fig_w_in * ax_box.width, fig_h_in * ax_box.height)
        max_node_radius_pt = float(np.sqrt(max(node_draw_sizes) / np.pi))
        label_font_pt = float(_scaled_font(style['element_label_base']))
        computed_label_offset_axes = (
            (max_node_radius_pt + 0.55 * label_font_pt + 6.0) / 72.0 / axis_span_in
        )
        base_label_offset_axes = max(float(style['label_offset_axes']), computed_label_offset_axes)
        label_offset_axes = base_label_offset_axes * float(style['label_offset_scale'])

        label_pos, label_alignments = compute_radial_label_positions(
            node_list,
            pos_adjusted,
            CENTER_X,
            CENTER_Y,
            offset_axes=label_offset_axes,
        )
        
        for node, (x, y) in label_pos.items():
            ax_network.text(
                x, y, node, size=_scaled_font(style['element_label_base']), fontweight='bold', color='black',
                horizontalalignment=label_alignments[node], verticalalignment='center',
                fontfamily=FONT_FAMILY, zorder=20, clip_on=False
            )
        
        print(f"[SHAP] Drew {len(G_net.nodes())} node labels (smart alignment)")

        # 18. Draw fixed-position legend panels to avoid cross-property overlap
        max_abs_interaction = float(max_abs_all)
        line_levels = [max_abs_interaction, max_abs_interaction * 0.5, max_abs_interaction * 0.1]
        line_labels = [f"{val:.4f}" for val in line_levels]

        # 19. Node legend
        node_levels = [max_node_imp, 0.5 * (max_node_imp + min_node_imp), min_node_imp]
        node_labels = [f"{val:.4f}" for val in node_levels]
        ax_legend.set_xlim(0, 1)
        ax_legend.set_ylim(0, 1)

        title_style = {
            'fontsize': _scaled_font(style['legend_title_base']),
            'fontweight': 'bold',
            'fontfamily': FONT_FAMILY,
            'ha': 'center',
            'va': 'top',
            'transform': ax_legend.transAxes,
        }
        value_style = {
            'fontsize': _scaled_font(style['legend_value_base']),
            'fontweight': 'bold',
            'fontfamily': FONT_FAMILY,
            'ha': 'left',
            'va': 'center',
            'transform': ax_legend.transAxes,
        }

        line_step = style['line_step']
        if style['show_linewidth_legend']:
            ax_legend.text(
                style['line_title_x'], style['line_title_y'], style['line_legend_title'], **title_style
            )
            line_ys = [
                style['line_y_start'],
                style['line_y_start'] - line_step,
                style['line_y_start'] - 2 * line_step,
            ]
            for y, level, label in zip(line_ys, line_levels, line_labels):
                strength_ratio = level / max_abs_interaction
                if style['edge_width_mode'] == 'constant':
                    width = style['edge_width_constant']
                else:
                    width = MIN_WIDTH + strength_ratio * (MAX_WIDTH - MIN_WIDTH)
                ax_legend.plot(
                    [style['line_x0'], style['line_x1']], [y, y],
                    color='black', linewidth=width, solid_capstyle='round',
                    transform=ax_legend.transAxes, clip_on=False
                )
                ax_legend.text(style['line_value_x'], y, label, **value_style)

        if style['show_node_legend']:
            if style['node_legend_mode'] == 'color':
                legend_host_ax = ax_legend if style['node_colorbar_panel'] == 'left' else ax_cbar
                legend_slot = legend_host_ax.get_position()
                if style['node_colorbar_title_orientation'] == 'horizontal':
                    legend_host_ax.text(
                        style['node_colorbar_label_x'], style['node_colorbar_label_y'],
                        style['node_colorbar_title'],
                        transform=legend_host_ax.transAxes,
                        fontsize=_scaled_font(style['node_colorbar_title_base']),
                        fontweight='bold',
                        fontfamily=FONT_FAMILY,
                        ha='center',
                        va='bottom',
                        clip_on=False,
                    )
                else:
                    legend_host_ax.text(
                        style['node_colorbar_label_x'], style['node_colorbar_label_y'],
                        style['node_colorbar_title'],
                        transform=legend_host_ax.transAxes,
                        rotation=90,
                        fontsize=_scaled_font(style['node_colorbar_title_base']),
                        fontweight='bold',
                        fontfamily=FONT_FAMILY,
                        ha='center',
                        va='center',
                        clip_on=False,
                    )
                node_cbar_ax = fig.add_axes([
                    legend_slot.x0 + legend_slot.width * style['node_colorbar_x'],
                    legend_slot.y0 + legend_slot.height * style['node_colorbar_y'],
                    legend_slot.width * style['node_colorbar_w'],
                    legend_slot.height * style['node_colorbar_h'],
                ])
                node_sm = ScalarMappable(cmap=node_cmap, norm=node_norm)
                node_sm.set_array([])
                node_cbar = fig.colorbar(node_sm, cax=node_cbar_ax, orientation='vertical')
                node_ticks = [min_node_imp, 0.5 * (min_node_imp + max_node_imp), max_node_imp]
                node_cbar.set_ticks(node_ticks)
                node_cbar.set_ticklabels([f"{v:.4f}" for v in node_ticks])
                node_cbar.outline.set_visible(False)
                node_cbar.ax.tick_params(labelsize=_scaled_font(style['node_colorbar_tick_base']), length=0, pad=6)
                for label in node_cbar.ax.get_yticklabels():
                    label.set_fontweight('bold')
                    label.set_fontfamily(FONT_FAMILY)
                node_cbar.ax.yaxis.set_ticks_position('right')
            else:
                ax_legend.text(
                    style['node_title_x'], style['node_title_y'], style['node_legend_title'], **title_style
                )
                node_ys = [
                    style['node_y_start'],
                    style['node_y_start'] - line_step,
                    style['node_y_start'] - 2 * line_step,
                ]
                legend_node_sizes = []
                for level in node_levels:
                    if style['node_size_mode'] == 'uniform':
                        size_px = style['node_uniform_size']
                    elif max_node_imp > min_node_imp:
                        size_px = 259.2 + 1512 * (level - min_node_imp) / (max_node_imp - min_node_imp)
                    else:
                        size_px = 950.4
                    legend_node_sizes.append(max(86.4, size_px * 0.42))

                legend_node_color = style['node_uniform_color']
                for y, size_px, label in zip(node_ys, legend_node_sizes, node_labels):
                    ax_legend.scatter(
                        [style['node_x']], [y], s=size_px, color=legend_node_color,
                        edgecolors='none', transform=ax_legend.transAxes, clip_on=False, zorder=5
                    )
                    ax_legend.text(style['node_value_x'], y, label, **value_style)

        # 20. Right colorbar column: keep a narrow bar plus clear label/ticks
        norm = Normalize(vmin=0, vmax=max_abs_interaction)
        sm = ScalarMappable(cmap=edge_cmap, norm=norm)
        sm.set_array([])

        cbar_slot = ax_cbar.get_position()
        cbar_ax = fig.add_axes([
            cbar_slot.x0 + cbar_slot.width * style['edge_colorbar_x'],
            cbar_slot.y0 + cbar_slot.height * style['edge_colorbar_y'],
            cbar_slot.width * style['edge_colorbar_w'],
            cbar_slot.height * style['edge_colorbar_h'],
        ])
        cbar = fig.colorbar(sm, cax=cbar_ax, orientation='vertical')
        
        ticks = [0, max_abs_interaction * 0.5, max_abs_interaction]
        cbar.set_ticks(ticks)
        cbar.set_ticklabels([f'{v:.4f}' for v in ticks])
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(labelsize=_scaled_font(style['edge_colorbar_tick_base']), length=0, pad=6)
        for label in cbar.ax.get_yticklabels():
            label.set_fontweight('bold')
            label.set_fontfamily(FONT_FAMILY)
        cbar.ax.yaxis.set_ticks_position('right')
        if style['edge_colorbar_title_orientation'] == 'horizontal':
            ax_cbar.text(
                style['edge_colorbar_label_x'], style['edge_colorbar_label_y'], style['edge_colorbar_title'],
                transform=ax_cbar.transAxes, rotation=0,
                fontsize=_scaled_font(style['edge_colorbar_title_base']), fontweight='bold',
                fontfamily=FONT_FAMILY, ha='center', va='bottom',
                clip_on=False
            )
        else:
            ax_cbar.text(
                style['edge_colorbar_label_x'], style['edge_colorbar_label_y'], style['edge_colorbar_title'],
                transform=ax_cbar.transAxes, rotation=90,
                fontsize=_scaled_font(style['edge_colorbar_title_base']), fontweight='bold',
                fontfamily=FONT_FAMILY, ha='center', va='center',
                clip_on=False
            )

        # 21. Save figure using the designed canvas directly
        out_dir = Path(output_dir) / 'plots' / 'shap' / 'interactions'
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / 'element_interaction_top20_network.jpg'

        save_dpis = []
        for candidate in [dpi, min(dpi, 500), min(dpi, 450), 400]:
            if candidate not in save_dpis:
                save_dpis.append(candidate)

        last_error = None
        for save_dpi in save_dpis:
            try:
                save_kwargs = {
                    'dpi': save_dpi,
                    'facecolor': 'white',
                }
                if style['save_bbox_tight'] and not style['postprocess_equal_margin']:
                    save_kwargs['bbox_inches'] = 'tight'
                    save_kwargs['pad_inches'] = style['save_pad_inches']
                fig.savefig(out_path, **save_kwargs)
                if style['postprocess_equal_margin']:
                    _apply_uniform_image_margins(
                        out_path,
                        margin_px=int(style['postprocess_margin_px']),
                        trim_threshold=int(style['postprocess_trim_threshold']),
                    )
                if save_dpi != dpi:
                    print(f"[SHAP] Save fallback used: dpi {dpi} -> {save_dpi}")
                last_error = None
                break
            except MemoryError as exc:
                last_error = exc
                print(f"[SHAP] Save failed at dpi={save_dpi}: {sanitize_text(exc)}")

        if last_error is not None:
            raise last_error

        plt.close(fig)
        
        print(f"  Network plot saved: {display_path(out_path)}")
        print(f"    - Number of nodes: {len(G_net.nodes())}")
        print(f"    - Number of edges: {len(G_net.edges())} (Top-{top_k_edges})")
        
        return {
            'network_plot_path': display_path(out_path),
            'num_nodes': len(G_net.nodes),
            'num_edges': len(G_net.edges),
            'top_k_edges': top_k_edges,
            'max_interaction_strength': float(max_abs_all),
        }
    
    except Exception as e:
        print(f"[SHAP] Network plot generation failed: {sanitize_text(e)}")
        import traceback
        print(sanitize_text(traceback.format_exc()))
        return None
