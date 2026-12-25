"""ShapIQ high-order interaction network plot."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import networkx as nx
from typing import Optional, List, Tuple
from pathlib import Path

from src.utils.path_display import sanitize_text

from src.shap_analysis.elements_network import (
    COLORBAR_LABEL_BASE,
    COLORBAR_TICK_BASE,
    ELEMENT_LABEL_BASE,
    FONT_FAMILY,
    LEGEND_TITLE_BASE,
    LEGEND_VALUE_BASE,
    LABEL_RADIAL_SCALE_GENERAL,
    LABEL_RADIAL_SCALE_NEAR_VERTICAL,
    _scaled_font,
    compute_radial_label_positions,
    create_shap_ordered_circular_layout,
    sort_nodes_by_importance,
)


plt.rcParams['font.family'] = FONT_FAMILY


NODE_CMAP = LinearSegmentedColormap.from_list(
    "devon_node",
    list(zip(
        [0.00, 0.22, 0.52, 1.00],
        ["#BDD0DF", "#6B9CC0", "#2B5DBF", "#05175A"],
    )),
)
EDGE_CMAP = LinearSegmentedColormap.from_list(
    "flame_edge",
    list(zip(
        [0.00, 0.30, 0.65, 1.00],
        ["#FAE8D6", "#E57025", "#BE1E10", "#660800"],
    )),
)
SHAPIQ_ELEMENT_LABEL_BASE = ELEMENT_LABEL_BASE * 1.8
SHAPIQ_LABEL_RADIAL_SCALE_GENERAL = LABEL_RADIAL_SCALE_GENERAL * (2.0 / 3.0)
SHAPIQ_LABEL_RADIAL_SCALE_NEAR_VERTICAL = LABEL_RADIAL_SCALE_NEAR_VERTICAL * (2.0 / 3.0)


def plot_shapiq_network(
    sorted_interactions: List[Tuple],
    feature_names: List[str],
    order: int,
    top_k: int,
    output_dir: str,
    shap_summary_df=None,
    dpi: int = 300
) -> Optional[str]:
    """Plot high-order interaction network.

    Args:
        sorted_interactions: Sorted interaction list [(interaction_tuple, value), ...]
        feature_names: Feature names list
        order: Interaction order
        top_k: Number of interactions to show
        output_dir: Output directory
        shap_summary_df: SHAP summary dataframe for node importance
        dpi: DPI for saving
    """
    print(f"[SHAP-IQ] Drawing {order}-order interaction network (Top-{top_k})...")

    try:
        if not sorted_interactions:
            print(f"[SHAP-IQ] No valid {order}-order interactions, skipping network plot")
            return None

        # 1. Collect all involved nodes
        all_nodes = set()
        for interaction, _ in sorted_interactions:
            for idx in interaction:
                all_nodes.add(feature_names[idx])
        
        node_list = sorted(list(all_nodes))
        n_nodes = len(node_list)
        
        if n_nodes == 0:
            print(f"[SHAP-IQ] No valid nodes, skipping network plot")
            return None
        
        print(f"[SHAP-IQ] Network contains {n_nodes} nodes, {len(sorted_interactions)} hyperedges")
        
        # 2. Calculate node importance: use global SHAP contribution
        node_importance = {node: 0.0 for node in node_list}
        
        if shap_summary_df is not None and 'feature' in shap_summary_df.columns and 'importance' in shap_summary_df.columns:
            importance_map = dict(zip(shap_summary_df['feature'], shap_summary_df['importance']))
            for node in node_list:
                node_importance[node] = float(importance_map.get(node, 0.0))
        else:
            print("[SHAP-IQ] No shap_summary_df provided, node sizes will be 0!")

        # 3. Get interaction strength range
        abs_values = [abs(v) for _, v in sorted_interactions]
        max_abs = max(abs_values) if abs_values else 1.0

        # 4. Match the current SHAP network design: wide network area + right stacked colorbars
        fig = plt.figure(figsize=(12.4, 10.8))
        gs = gridspec.GridSpec(
            1, 3,
            width_ratios=[0.04, 5.10, 1.60],
            wspace=0.01,
            top=0.965, bottom=0.04, left=0.03, right=0.985,
        )

        ax_blank = fig.add_subplot(gs[0, 0])
        ax_network = fig.add_subplot(gs[0, 1])
        ax_cbar = fig.add_subplot(gs[0, 2])
        ax_blank.axis('off')
        ax_cbar.axis('off')

        # 5. Network area settings
        CENTER_X, CENTER_Y = 0.425, 0.50
        RADIUS = 0.38
        MIN_WIDTH = 3.36
        MAX_WIDTH = 12.48
        MIN_ALPHA = 0.45
        MAX_ALPHA = 1.00
        NODE_UNIFORM_SIZE = 1771.2
        LABEL_OFFSET_AXES = 0.061
        LABEL_OFFSET_SCALE = 0.72
        NODE_COLORBAR_TITLE_BASE = LEGEND_TITLE_BASE * 1.1 + 2.0
        EDGE_COLORBAR_TITLE_BASE = COLORBAR_LABEL_BASE * 1.1 + 2.0
        NODE_COLORBAR_TICK_BASE = LEGEND_VALUE_BASE * 1.4
        EDGE_COLORBAR_TICK_BASE = COLORBAR_TICK_BASE * 1.4

        circle_bg = plt.Circle((CENTER_X, CENTER_Y), RADIUS, color='lightgray', alpha=0.18, zorder=0)
        ax_network.add_patch(circle_bg)
        ax_network.set_xlim(0, 1)
        ax_network.set_ylim(0, 1)
        ax_network.set_aspect('equal')
        ax_network.axis('off')

        # 6. Calculate node positions (same ordered circular layout as SHAP network)
        sorted_nodes = sort_nodes_by_importance(node_list, node_importance)
        layout_graph = nx.Graph()
        layout_graph.add_nodes_from(sorted_nodes)
        ordered_layout = create_shap_ordered_circular_layout(layout_graph, node_importance)
        pos = {
            node: (CENTER_X + RADIUS * x, CENTER_Y + RADIUS * y)
            for node, (x, y) in ordered_layout.items()
        }

        # 7. Draw hyperedges with the SHAP network palette and strong-on-top layering
        draw_records = []
        for interaction, value in sorted_interactions:
            abs_value = abs(value)
            strength_ratio = float(abs_value / max_abs) if max_abs > 0 else 0.0
            strength_ratio = float(np.clip(strength_ratio, 0.0, 1.0))
            draw_records.append({
                'interaction': interaction,
                'abs_value': abs_value,
                'width': MIN_WIDTH + strength_ratio * (MAX_WIDTH - MIN_WIDTH),
                'alpha': MIN_ALPHA + strength_ratio * (MAX_ALPHA - MIN_ALPHA),
                'color': EDGE_CMAP(strength_ratio)[:3],
            })
        draw_records.sort(key=lambda record: record['abs_value'])

        for record in draw_records:
            nodes_in_interaction = [feature_names[idx] for idx in record['interaction']]
            positions = [pos[node] for node in nodes_in_interaction if node in pos]
            if len(positions) < 2:
                continue

            if len(positions) == 2:
                (x0, y0), (x1, y1) = positions
                ax_network.plot(
                    [x0, x1], [y0, y1],
                    color=record['color'],
                    linewidth=record['width'],
                    alpha=record['alpha'],
                    solid_capstyle='round',
                    zorder=1,
                )
                continue

            center_x = float(np.mean([p[0] for p in positions]))
            center_y = float(np.mean([p[1] for p in positions]))
            for px, py in positions:
                ax_network.plot(
                    [px, center_x], [py, center_y],
                    color=record['color'],
                    linewidth=record['width'],
                    alpha=record['alpha'],
                    solid_capstyle='round',
                    zorder=1,
                )

        # 8. Node size/color mapping
        importance_values = [float(node_importance[node]) for node in sorted_nodes]
        max_imp = max(importance_values) if importance_values else 1.0
        min_imp = min(importance_values) if importance_values else 0.0

        if importance_values and max_imp > min_imp:
            node_norm = Normalize(vmin=min_imp, vmax=max_imp)
        else:
            epsilon = max(1e-6, abs(max_imp) * 0.01 + 1e-6)
            node_norm = Normalize(vmin=min_imp - epsilon, vmax=max_imp + epsilon)

        node_colors = [NODE_CMAP(node_norm(node_importance[node])) for node in sorted_nodes]

        # 9. Draw nodes
        node_x = [pos[node][0] for node in sorted_nodes]
        node_y = [pos[node][1] for node in sorted_nodes]
        ax_network.scatter(
            node_x,
            node_y,
            s=[NODE_UNIFORM_SIZE] * len(sorted_nodes),
            c=node_colors,
            edgecolors='none',
            alpha=1.0,
            zorder=10,
        )

        # 10. Draw node labels using the same outward radial offset as SHAP network
        ax_box = ax_network.get_position()
        fig_w_in, fig_h_in = fig.get_size_inches()
        axis_span_in = min(fig_w_in * ax_box.width, fig_h_in * ax_box.height)
        max_node_radius_pt = float(np.sqrt(NODE_UNIFORM_SIZE / np.pi))
        label_font_pt = float(_scaled_font(SHAPIQ_ELEMENT_LABEL_BASE))
        computed_label_offset_axes = (
            (max_node_radius_pt + 0.55 * label_font_pt + 6.0) / 72.0 / axis_span_in
        )
        base_label_offset_axes = max(float(LABEL_OFFSET_AXES), computed_label_offset_axes)
        label_offset_axes = base_label_offset_axes * float(LABEL_OFFSET_SCALE)

        label_pos, label_alignments = compute_radial_label_positions(
            sorted_nodes,
            pos,
            CENTER_X,
            CENTER_Y,
            offset_axes=label_offset_axes,
        )
        for node in sorted_nodes:
            label_x, label_y = label_pos[node]
            ax_network.text(
                label_x, label_y, node,
                fontsize=_scaled_font(SHAPIQ_ELEMENT_LABEL_BASE), fontweight='bold',
                color='black', ha=label_alignments[node], va='center',
                fontfamily=FONT_FAMILY, zorder=20, clip_on=False
            )

        # 11. Right stacked colorbars (same visual language as SHAP network)
        cbar_slot = ax_cbar.get_position()

        node_title_x = 0.68
        node_title_y = 0.81
        edge_title_x = 0.68
        edge_title_y = 0.39
        bar_x = 0.43
        bar_w = 0.11
        bar_h = 0.216
        node_bar_y = 0.56
        edge_bar_y = 0.12

        ax_cbar.text(
            node_title_x, node_title_y, 'Feature\nImportance',
            transform=ax_cbar.transAxes,
            fontsize=_scaled_font(NODE_COLORBAR_TITLE_BASE),
            fontweight='bold',
            fontfamily=FONT_FAMILY,
            ha='center',
            va='bottom',
            clip_on=False,
        )
        node_cbar_ax = fig.add_axes([
            cbar_slot.x0 + cbar_slot.width * bar_x,
            cbar_slot.y0 + cbar_slot.height * node_bar_y,
            cbar_slot.width * bar_w,
            cbar_slot.height * bar_h,
        ])
        node_sm = ScalarMappable(cmap=NODE_CMAP, norm=node_norm)
        node_sm.set_array([])
        node_cbar = fig.colorbar(node_sm, cax=node_cbar_ax, orientation='vertical')
        node_ticks = [min_imp, 0.5 * (min_imp + max_imp), max_imp]
        node_cbar.set_ticks(node_ticks)
        node_cbar.set_ticklabels([f'{v:.4f}' for v in node_ticks])
        node_cbar.outline.set_visible(False)
        node_cbar.ax.tick_params(labelsize=_scaled_font(NODE_COLORBAR_TICK_BASE), length=0, pad=6)
        for label in node_cbar.ax.get_yticklabels():
            label.set_fontweight('bold')
            label.set_fontfamily(FONT_FAMILY)
        node_cbar.ax.yaxis.set_ticks_position('right')

        ax_cbar.text(
            edge_title_x, edge_title_y, 'Interaction\nStrength',
            transform=ax_cbar.transAxes,
            fontsize=_scaled_font(EDGE_COLORBAR_TITLE_BASE),
            fontweight='bold',
            fontfamily=FONT_FAMILY,
            ha='center',
            va='bottom',
            clip_on=False,
        )
        edge_cbar_ax = fig.add_axes([
            cbar_slot.x0 + cbar_slot.width * bar_x,
            cbar_slot.y0 + cbar_slot.height * edge_bar_y,
            cbar_slot.width * bar_w,
            cbar_slot.height * bar_h,
        ])
        edge_norm = Normalize(vmin=0.0, vmax=max_abs if max_abs > 0 else 1.0)
        edge_sm = ScalarMappable(cmap=EDGE_CMAP, norm=edge_norm)
        edge_sm.set_array([])
        edge_cbar = fig.colorbar(edge_sm, cax=edge_cbar_ax, orientation='vertical')
        edge_ticks = [0.0, 0.5 * max_abs, max_abs] if max_abs > 0 else [0.0, 0.5, 1.0]
        edge_cbar.set_ticks(edge_ticks)
        edge_cbar.set_ticklabels([f'{v:.4f}' for v in edge_ticks])
        edge_cbar.outline.set_visible(False)
        edge_cbar.ax.tick_params(labelsize=_scaled_font(EDGE_COLORBAR_TICK_BASE), length=0, pad=6)
        for label in edge_cbar.ax.get_yticklabels():
            label.set_fontweight('bold')
            label.set_fontfamily(FONT_FAMILY)
        edge_cbar.ax.yaxis.set_ticks_position('right')

        # 12. Save figure
        out_path = Path(output_dir) / f'order{order}_top{top_k}_interaction_network.jpg'

        save_dpis = []
        for candidate in [dpi, min(dpi, 500), min(dpi, 450), 400, 350, 300, 250]:
            if candidate not in save_dpis:
                save_dpis.append(candidate)

        last_error = None
        for save_dpi in save_dpis:
            try:
                fig.savefig(out_path, dpi=save_dpi, facecolor='white', bbox_inches='tight', pad_inches=0.03)
                if save_dpi != dpi:
                    try:
                        from PIL import Image
                        with Image.open(out_path) as saved_img:
                            saved_img.convert('RGB').save(out_path, dpi=(dpi, dpi), quality=95, subsampling=0)
                    except Exception as pil_exc:
                        print(
                            "[SHAP-IQ] DPI metadata rewrite skipped: "
                            f"{sanitize_text(pil_exc)}"
                        )
                    print(f"[SHAP-IQ] Save fallback used: dpi {dpi} -> {save_dpi}")
                last_error = None
                break
            except MemoryError as exc:
                last_error = exc
                print(
                    f"[SHAP-IQ] Save failed at dpi={save_dpi}: "
                    f"{sanitize_text(exc)}"
                )

        if last_error is not None:
            raise last_error
        plt.close(fig)
        
        print(f"[SHAP-IQ] {order}-order network plot saved")
        print(f"    - Number of nodes: {n_nodes}")
        print(f"    - Number of hyperedges: {len(sorted_interactions)}")
        
        return str(out_path)
    
    except Exception as e:
        print(
            f"[SHAP-IQ] {order}-order network plot failed: "
            f"{sanitize_text(e)}"
        )
        import traceback
        print(sanitize_text(traceback.format_exc()))
        return None
