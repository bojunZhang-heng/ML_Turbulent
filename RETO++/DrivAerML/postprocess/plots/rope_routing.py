"""Visualize RETO_plus_v2 cross-attention routing and RoPE ablation.

RoPE does not enter the cluster assignment matrix C; it acts on the
cluster-to-node cross-attention.  For each cluster ``g`` the attention weight
``A[g, n]`` (softmax over nodes ``n``) is where RoPE lives.  This module draws:

* ``plot_routing_map``: the RoPE cross-attention ``A_rope`` (non-negative),
  one panel per cluster.
* ``plot_routing_diff``: the ablation ``A_rope - A_no_rope`` (signed), shown
  with a diverging colormap and symmetric color limits.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


# ==================== 出图参数（按需修改）====================
FONT_FAMILY = "Times New Roman"     # 字体族
TITLE_SIZE = 12                     # 图内标题字号
CMAP = "viridis"                    # 路由注意力配色（非负量，推荐顺序色）
DIFF_CMAP = "coolwarm"              # 消融差值配色（有正负，发散色）
# 其他可选 colormap（把 CMAP / DIFF_CMAP 改成下面任一即可，字符串要带引号）：
#   "viridis" / "cividis" / "plasma" / "inferno" / "magma"    —— 顺序、感知均匀
#   "YlOrRd" / "OrRd" / "Reds" / "YlGnBu" / "Blues"           —— 单色顺序
#   "coolwarm" / "seismic" / "bwr" / "RdBu_r" / "PiYG"        —— 发散（有正负时用）
#   "turbo" / "jet"                                           —— 彩虹（不推荐论文用）
POINT_SIZE = 1.0                    # 散点大小
ELEVATION = 18                      # 俯仰角
AZIMUTH = 125                       # 方位角
OUTPUT_DPI = 300                    # 输出分辨率
PANEL_INCHES = 1.1                  # 每个聚类小图的尺寸（英寸）
COL_GAP = 0.02                      # 列间距（wspace；占子图宽度的比例）
ROW_GAP = -0.8                      # 行间距（hspace；占子图高度的比例；负值=行更近）
COLORBAR_WIDTH = 0.025              # 共享 colorbar 宽度（占图比例；调大=更粗）
COLORBAR_TICKS = 5                  # colorbar 刻度数量
SHOW_INDEX = False                  # 是否在每幅小图右上角显示聚类编号
# ============================================================


def _plot_grid(
    coords,
    values,
    output,
    *,
    cmap,
    vmin,
    vmax,
    colorbar_label,
    point_size=POINT_SIZE,
    elev=ELEVATION,
    azim=AZIMUTH,
    ncols=None,
    dpi=OUTPUT_DPI,
    title=None,
    show_index=SHOW_INDEX,
):
    import matplotlib.pyplot as plt

    coords = np.asarray(coords)
    values = np.asarray(values)
    if coords.ndim != 2 or coords.shape[1] < 3:
        raise ValueError(f"coords must have shape (N, 3), got {coords.shape}")
    if values.ndim != 2 or values.shape[0] != coords.shape[0]:
        raise ValueError(
            f"values must have shape (N, G) matching coords, got {values.shape}"
        )

    coords = coords[:, :3]
    n_points, n_panels = values.shape
    ncols = int(np.ceil(np.sqrt(n_panels))) if ncols is None else max(1, int(ncols))
    nrows = int(np.ceil(n_panels / ncols))

    if vmin is None:
        vmin = float(np.nanmin(values))
    if vmax is None:
        vmax = float(np.nanmax(values))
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
        for panel_index in range(n_panels):
            axis = figure.add_subplot(
                nrows, ncols, panel_index + 1, projection="3d"
            )
            mappable = axis.scatter(
                coords[:, 0], coords[:, 1], coords[:, 2],
                c=values[:, panel_index], s=point_size, cmap=cmap,
                vmin=vmin, vmax=vmax, rasterized=True,
                linewidths=0, edgecolors="none", alpha=1.0,
            )
            axis.set_axis_off()
            axis.view_init(elev=elev, azim=azim)
            axis.set_box_aspect(tuple(span))
            if show_index:
                axis.text2D(
                    0.95, 0.95, str(panel_index), transform=axis.transAxes,
                    ha="right", va="top", fontsize=8,
                )

        for unused in range(n_panels, nrows * ncols):
            axis = figure.add_subplot(nrows, ncols, unused + 1, projection="3d")
            axis.set_axis_off()

        figure.subplots_adjust(
            left=0.005, right=0.905, top=0.975, bottom=0.005,
            wspace=COL_GAP, hspace=ROW_GAP,
        )

        if mappable is not None:
            cbar_ax = figure.add_axes([0.925, 0.15, COLORBAR_WIDTH, 0.7])
            colorbar = figure.colorbar(mappable, cax=cbar_ax)
            colorbar.set_label(colorbar_label)
            colorbar.ax.tick_params(labelsize=8)

        if title:
            figure.text(0.005, 0.995, title, ha="left", va="top", fontsize=TITLE_SIZE)

        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=dpi, bbox_inches="tight", pad_inches=0)
        plt.close(figure)


def plot_routing_map(
    coords,
    weights,
    output,
    *,
    cmap=CMAP,
    vmin=0.0,
    vmax=None,
    dpi=OUTPUT_DPI,
    title=None,
    show_index=SHOW_INDEX,
):
    """Draw the RoPE cross-attention routing map (non-negative).

    ``weights`` is ``(N, G)``: one panel per cluster ``g`` showing the attention
    that cluster places on each node.
    """
    _plot_grid(
        coords,
        weights,
        output,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        colorbar_label="Attention weight",
        dpi=dpi,
        title=title,
        show_index=show_index,
    )


def plot_routing_diff(
    coords,
    diff,
    output,
    *,
    cmap=DIFF_CMAP,
    vmin=None,
    vmax=None,
    dpi=OUTPUT_DPI,
    title=None,
    show_index=SHOW_INDEX,
):
    """Draw the RoPE ablation difference ``A_rope - A_no_rope`` (signed).

    ``diff`` is ``(N, G)``.  By default the color scale is symmetric around zero
    (``-max|diff|`` to ``+max|diff|``) to keep the diverging map honest.
    """
    diff = np.asarray(diff)
    if vmin is None or vmax is None:
        max_abs = float(np.nanmax(np.abs(diff)))
        if not np.isfinite(max_abs) or max_abs <= 0.0:
            max_abs = 1.0
        vmin = -max_abs
        vmax = max_abs
    _plot_grid(
        coords,
        diff,
        output,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        colorbar_label="Δ Attention (RoPE − no RoPE)",
        dpi=dpi,
        title=title,
        show_index=show_index,
    )
