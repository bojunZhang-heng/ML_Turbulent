"""Ground-truth, prediction and absolute-error point-cloud maps."""

from __future__ import annotations

from pathlib import Path

import numpy as np


# ==================== 出图参数（按需修改）====================
FONT_FAMILY = "Times New Roman"   # 字体族
FONT_SIZE = 12                     # 基础字号
TITLE_SIZE = 13                    # 子图标题字号
TICK_LABEL_SIZE = 11               # colorbar 刻度字号

OUTPUT_DPI = 300                   # 输出分辨率（论文建议 300~600）
CMAP = "viridis"                   # 场值 colormap
ERROR_CMAP = "magma"               # 绝对误差 colormap
POINT_SIZE = 2.0                   # 散点大小
ELEVATION = 18                     # 俯仰角（0=水平，90=俯视）
AZIMUTH = 125                      # 方位角（让车头斜着朝前）
BOX_ASPECT_MODE = "data"           # "data"=按坐标真实比例；"equal"=立方体
BOX_ASPECT_Z_SCALE = 1.2           # 高度方向拉伸倍数（车显得太扁/被压缩时调大）

FIGURE_WIDTH_PER_PANEL = 3.2       # 每个子图宽度（越大车越大、车之间越远）
PANEL_HEIGHT_MARGIN = 1.25         # 面板额外高度（给标题留空间）
WSPACE = 0.01                      # 子图之间的水平间距（越小越紧凑）
HSPACE = 0.12                      # 子图之间的垂直间距
COLORBAR_WIDTH = 0.012             # colorbar 宽度（占图比例）
COLORBAR_HEIGHT_FRAC = 0.4         # colorbar 高度（占图比例）
COLORBAR_TICKS = 5                 # colorbar 刻度数量
TITLE_Y = 0.85                     # 标题垂直位置（1=轴顶，越小越靠下）
# ============================================================


def _scalar_view(values):
    """把场值降成可着色的 1-D 数组，并返回其种类（标量场/矢量幅值）。"""
    values = np.asarray(values)
    if values.ndim == 1 or values.shape[-1] == 1:
        return values.reshape(-1), "field"
    return np.linalg.norm(values, axis=-1), "magnitude"


def _projected_aspect(span, elev, azim):
    """返回 3D 包围盒在给定视角下的投影宽高比（宽/高）。"""
    from mpl_toolkits.mplot3d import proj3d

    import matplotlib.pyplot as plt

    figure = plt.figure()
    axis = figure.add_subplot(111, projection="3d")
    axis.set_box_aspect(span)
    axis.view_init(elev=elev, azim=azim)
    corners = np.array(
        [[x, y, z] for x in (0, span[0]) for y in (0, span[1]) for z in (0, span[2])]
    )
    xs, ys, _ = proj3d.proj_transform(
        corners[:, 0], corners[:, 1], corners[:, 2], axis.get_proj()
    )
    plt.close(figure)
    width = float(np.ptp(xs))
    height = float(np.ptp(ys))
    return width / height if height > 0.0 else 1.0


def plot_field_comparison(case_id, coords, truth, predictions, output: Path, point_size=POINT_SIZE):
    """绘制 Ground Truth、各模型预测及其绝对误差的点云图。

    ``predictions`` 是「模型名 -> 预测场值数组」的映射。场值面板（Ground Truth
    + 预测）共用一套色标，误差面板共用另一套，便于横向比较。
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    coords = np.asarray(coords)
    truth_scalar, suffix = _scalar_view(truth)
    prediction_scalars = {
        label: _scalar_view(value)[0] for label, value in predictions.items()
    }

    # 坐标跨度，用于按真实比例设定 3D 包围盒（高度方向可拉伸）。
    span = np.nanmax(coords, axis=0) - np.nanmin(coords, axis=0)
    span = np.maximum(span, 1.0e-6)
    box_span = np.array([span[0], span[1], span[2] * BOX_ASPECT_Z_SCALE])

    # 按投影比例设定面板高度，让车填满面板。
    projected_ratio = _projected_aspect(box_span, ELEVATION, AZIMUTH)
    panel_height = FIGURE_WIDTH_PER_PANEL / max(projected_ratio, 1.0e-3) * PANEL_HEIGHT_MARGIN

    # 场值统一色标（1~99 百分位）。
    field_values = np.concatenate([truth_scalar, *prediction_scalars.values()])
    field_min, field_max = np.nanpercentile(field_values, [1, 99])
    if not np.isfinite(field_min) or not np.isfinite(field_max) or field_max <= field_min:
        field_min, field_max = float(field_values.min()), float(field_values.max())
    if field_max <= field_min:
        field_max = field_min + 1.0

    # 绝对误差统一色标（0 ~ 99 百分位）。
    errors = {label: np.abs(value - truth_scalar) for label, value in prediction_scalars.items()}
    error_values = np.concatenate(list(errors.values()))
    error_min = 0.0
    error_max = float(np.nanpercentile(error_values, 99))
    if not np.isfinite(error_max) or error_max <= error_min:
        error_max = error_min + 1.0e-6

    model_count = len(prediction_scalars)
    columns = model_count + 1
    colorbar_label = "Pressure" if suffix == "field" else "|Velocity|"

    paper_style = {
        "font.family": "serif",
        "font.serif": [FONT_FAMILY],
        "font.size": FONT_SIZE,
        "axes.labelsize": TITLE_SIZE,
        "xtick.labelsize": TICK_LABEL_SIZE,
        "ytick.labelsize": TICK_LABEL_SIZE,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
    }
    with plt.rc_context(paper_style):
        figure = plt.figure(
            figsize=(FIGURE_WIDTH_PER_PANEL * columns, panel_height * 2)
        )

        def scatter_3d(panel, values, title, cmap, vmin, vmax):
            axis = figure.add_subplot(2, columns, panel, projection="3d")
            artist = axis.scatter(
                coords[:, 0], coords[:, 1], coords[:, 2], c=values, s=point_size,
                cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True,
            )
            axis.set_axis_off()
            axis.view_init(elev=ELEVATION, azim=AZIMUTH)
            if BOX_ASPECT_MODE == "data":
                axis.set_box_aspect(tuple(box_span))
            else:
                axis.set_box_aspect((1, 1, 1))
            axis.text2D(
                0.5, TITLE_Y, title, transform=axis.transAxes,
                ha="center", va="bottom", fontsize=TITLE_SIZE,
            )
            return axis, artist

        # 第 1 行：Ground Truth + 各模型预测（共用场值色标）。
        panel = 1
        _, field_mappable = scatter_3d(
            panel, truth_scalar, "Ground Truth", CMAP, field_min, field_max
        )
        for label, values in prediction_scalars.items():
            panel += 1
            scatter_3d(
                panel, values, f"{label} prediction", CMAP, field_min, field_max
            )

        # 第 2 行：绝对误差图（共用误差色标），对齐在各模型下方。
        panel += 1
        error_mappable = None
        for label, error in errors.items():
            panel += 1
            _, artist = scatter_3d(
                panel, error, f"{label} absolute error",
                ERROR_CMAP, error_min, error_max,
            )
            if error_mappable is None:
                error_mappable = artist

        # 右侧上下堆叠两个独立 colorbar 轴，避免与子图重叠。
        figure.subplots_adjust(
            left=0.02, right=0.86, top=0.97, bottom=0.03,
            wspace=WSPACE, hspace=HSPACE,
        )
        half_gap = (0.5 - COLORBAR_HEIGHT_FRAC) / 2.0

        field_cbar_ax = figure.add_axes(
            [0.88, 0.5 + half_gap, COLORBAR_WIDTH, COLORBAR_HEIGHT_FRAC]
        )
        field_cbar = figure.colorbar(field_mappable, cax=field_cbar_ax)
        field_cbar.locator = MaxNLocator(nbins=COLORBAR_TICKS)
        field_cbar.update_ticks()
        field_cbar.set_label(colorbar_label)
        field_cbar.ax.tick_params(labelsize=TICK_LABEL_SIZE)

        error_cbar_ax = figure.add_axes(
            [0.88, half_gap, COLORBAR_WIDTH, COLORBAR_HEIGHT_FRAC]
        )
        error_cbar = figure.colorbar(error_mappable, cax=error_cbar_ax)
        error_cbar.locator = MaxNLocator(nbins=COLORBAR_TICKS)
        error_cbar.update_ticks()
        error_cbar.set_label("Absolute error")
        error_cbar.ax.tick_params(labelsize=TICK_LABEL_SIZE)

        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=OUTPUT_DPI, bbox_inches="tight")
        plt.close(figure)
