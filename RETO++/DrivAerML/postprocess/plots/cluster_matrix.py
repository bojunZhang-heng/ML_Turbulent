"""Visualize CANO's cluster assignment matrix C (N points x K clusters).

Each cluster is drawn as a spatial map of its assignment weight. For a
64-cluster model this produces an 8 x 8 grid of the same geometry.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


# ==================== 出图参数（按需修改）====================
FONT_FAMILY = "Times New Roman"     # 字体族
TITLE_SIZE = 12                     # 图内标题字号
CMAP = "coolwarm"                   # 颜色映射：低=蓝，高=红（发散色，需改其他配色见下方列表）
# 其他可选 colormap（把上面 CMAP 改成下面任一即可，字符串要带引号）：
#   --- 感知均匀、色盲友好、灰度单调（推荐）---
#   "viridis"  —— 紫 → 蓝 → 绿 → 黄（matplotlib 默认，最稳妥）
#   "cividis"  —— 深蓝 → 灰黄（专门为色盲设计）
#   "plasma"   —— 紫 → 橙 → 黄
#   "inferno"  —— 黑 → 紫 → 橙 → 黄
#   "magma"    —— 黑 → 紫 → 橙 → 浅黄
#   --- 单色顺序（低=浅、高=深，黑白打印/灰度最安全）---
#   "YlOrRd"   —— 黄 → 橙 → 红
#   "OrRd"     —— 橙 → 红
#   "Reds"     —— 白 → 深红
#   "YlGnBu"   —— 黄 → 绿 → 蓝
#   "Blues"    —— 白 → 深蓝
#   --- 蓝红/发散色（适合有正负或明确中心的量；权重非负时慎用）---
#   "coolwarm" —— 蓝 → 白 → 红（当前）
#   "seismic"  —— 深蓝 → 白 → 深红（对比更强）
#   "bwr"      —— 蓝 → 白 → 红（纯色，饱和度高）
#   --- 彩虹色（对比强但感知不均匀，论文图不推荐）---
#   "turbo"    —— 蓝 → 绿 → 黄 → 红
#   "jet"      —— 蓝 → 青 → 黄 → 红
POINT_SIZE = 1.0                    # 散点大小
ELEVATION = 18                      # 俯仰角
AZIMUTH = 125                       # 方位角
OUTPUT_DPI = 300                    # 输出分辨率
PANEL_INCHES = 1.1                  # 每个聚类小图的尺寸（英寸）
COL_GAP = 0.02                      # 列间距（wspace；占子图宽度的比例）
ROW_GAP = -0.8                      # 行间距（hspace；占子图高度的比例；负值=行更近，越小越紧）
COLORBAR_WIDTH = 0.025              # 共享 colorbar 宽度（占图比例；调大=更粗）
COLORBAR_TICKS = 5                  # colorbar 刻度数量
SHOW_INDEX = False                  # 是否在每幅小图右上角显示聚类编号
# ============================================================


def plot_cluster_matrix(
    coords,
    weights,
    output,
    *,
    cmap=CMAP,
    point_size=POINT_SIZE,
    elev=ELEVATION,
    azim=AZIMUTH,
    ncols=None,
    vmin=0.0,
    vmax=None,
    dpi=OUTPUT_DPI,
    title=None,
    show_index=SHOW_INDEX,
):
    """Draw a grid of per-cluster assignment maps.

    Parameters
    ----------
    coords : array (N, 3)
        Point-cloud coordinates.
    weights : array (N, K)
        Cluster assignment weights (e.g. CANO ``cluster_assignment`` averaged
        over heads). One panel is drawn per column ``k``.
    output : path-like
        Output PNG path.
    """
    import matplotlib.pyplot as plt

    coords = np.asarray(coords)
    weights = np.asarray(weights)
    if coords.ndim != 2 or coords.shape[1] < 3:
        raise ValueError(f"coords must have shape (N, 3), got {coords.shape}")
    if weights.ndim != 2 or weights.shape[0] != coords.shape[0]:
        raise ValueError(
            f"weights must have shape (N, G) matching coords, got {weights.shape}"
        )

    coords = coords[:, :3]
    n_points, n_clusters = weights.shape
    ncols = int(np.ceil(np.sqrt(n_clusters))) if ncols is None else max(1, int(ncols))
    nrows = int(np.ceil(n_clusters / ncols))

    if vmin is None:
        vmin = float(np.nanmin(weights))
    if vmax is None:
        vmax = float(np.nanmax(weights))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin, vmax = 0.0, (vmin + 1.0 if np.isfinite(vmin) else 1.0)

    span = np.nanmax(coords, axis=0) - np.nanmin(coords, axis=0)
    span = np.maximum(span, 1.0e-6)

    figure_width = PANEL_INCHES * ncols
    figure_height = PANEL_INCHES * nrows

    paper_style = {
        "font.family": "serif",
        "font.serif": [FONT_FAMILY],
        "font.size": TITLE_SIZE,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
    }
    with plt.rc_context(paper_style):
        figure = plt.figure(figsize=(figure_width, figure_height))
        mappable = None
        for cluster_index in range(n_clusters):
            axis = figure.add_subplot(
                nrows, ncols, cluster_index + 1, projection="3d"
            )
            mappable = axis.scatter(
                coords[:, 0], coords[:, 1], coords[:, 2],
                c=weights[:, cluster_index], s=point_size, cmap=cmap,
                vmin=vmin, vmax=vmax, rasterized=True,
                linewidths=0, edgecolors="none", alpha=1.0,
            )
            axis.set_axis_off()
            axis.view_init(elev=elev, azim=azim)
            axis.set_box_aspect(tuple(span))
            if show_index:
                axis.text2D(
                    0.95, 0.95, str(cluster_index), transform=axis.transAxes,
                    ha="right", va="top", fontsize=8,
                )

        for unused in range(n_clusters, nrows * ncols):
            axis = figure.add_subplot(nrows, ncols, unused + 1, projection="3d")
            axis.set_axis_off()

        figure.subplots_adjust(
            left=0.005, right=0.905, top=0.975, bottom=0.005,
            wspace=COL_GAP, hspace=ROW_GAP,
        )

        if mappable is not None:
            cbar_ax = figure.add_axes([0.925, 0.15, COLORBAR_WIDTH, 0.7])
            colorbar = figure.colorbar(mappable, cax=cbar_ax)
            colorbar.set_label("Cluster weight" if title is None else title)
            colorbar.ax.tick_params(labelsize=8)

        if title:
            figure.text(0.005, 0.995, title, ha="left", va="top", fontsize=TITLE_SIZE)

        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=dpi, bbox_inches="tight", pad_inches=0)
        plt.close(figure)
