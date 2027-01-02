"""Ground-truth, prediction and absolute-error point-cloud maps."""

from __future__ import annotations

from pathlib import Path

import numpy as np


# ==================== 出图参数（按需修改）====================
FONT_FAMILY = "Times New Roman"    # 字体族
FONT_SIZE = 10                     # 基础字号
TITLE_SIZE = 10                    # 子图标题字号
TICK_LABEL_SIZE = 9                # colorbar 刻度字号

OUTPUT_DPI = 600                   # 输出分辨率（论文建议 300~600）
CMAP = "viridis"                   # 场值 colormap
ERROR_CMAP = "inferno"                # 绝对误差 colormap（高误差越深越醒目）
# 更多可选 colormap（把上面 ERROR_CMAP 改成下面任一即可）：
#   "Reds"    —— 白 → 深红（最直观，红 = 误差大）
#   "YlOrRd"  —— 黄 → 橙 → 红
#   "OrRd"    —— 橙 → 红
#   "hot"     —— 黑 → 红 → 黄 → 白（注意：最大是白色，白底对比差）
#   "inferno" —— 黑 → 紫 → 黄
#   "turbo"   —— 蓝 → 绿 → 黄 → 红（高对比彩虹）
ERROR_MAX_PERCENTILE = 90          # 误差色标上限取的分位（0~100）；越小越突出典型误差、越大越贴近真实最大值
POINT_SIZE = 1.0                   # 散点大小（随画布宽度缩小同步调小，避免点糊在一起）
ELEVATION = 18                     # 俯仰角（0=水平，90=俯视）
AZIMUTH = 125                      # 方位角（让车头斜着朝前）
BOX_ASPECT_MODE = "data"           # "data"=按坐标真实比例；"equal"=立方体
BOX_ASPECT_Z_SCALE = 1.2           # 高度方向拉伸倍数（车显得太扁/被压缩时调大）
BOX_ZOOM = 1.0                     # 3D 框放大系数：必须保持 1.0！>1 会改变透视、压扁点云（曾经=2.0 导致皱缩）

FIGURE_WIDTH = 160 / 25.4          # 整张图总宽度（英寸）；160mm 版心宽度（按论文模板调整）
PANEL_GAP = 0.04                   # 相邻子图之间的水平间距（英寸），越小车越紧凑
ROW_GAP = 0.0                     # 上下两行之间的垂直间距（英寸）；不能为负，否则两行面板会重叠
TITLE_MARGIN = 0.0                 # 标题上方预留高度（英寸）
COLORBAR_WIDTH = 0.12              # colorbar 宽度（英寸）
COLORBAR_HEIGHT_SCALE = 0.7        # colorbar 高度 = 面板高度 × 该倍数（<1 变短，>1 变长）
COLORBAR_GAP = 0.04                # 子图与 colorbar 之间的间距（英寸）
COLORBAR_LABEL_SPACE = 0.51        # colorbar 刻度+标签预留宽度（英寸），保证最终 PNG 正好 160mm
MARGIN = 0.02                      # 画布四周留白（英寸）
COLORBAR_TICKS = 5                 # colorbar 刻度数量
COLORBAR_LABEL_X = 4.0             # colorbar 标题 x 坐标（两行标题对齐，且离开刻度）
TITLE_Y = 0.8                      # 标题垂直位置（1=轴顶，标题在轴上方）

# ---- 速度场（矢量场）远端点截断 ----
CLIP_VELOCITY_FAR_POINTS = True     # 速度场时是否截断远端离群点（False=不截断）
CLIP_DISTANCE_IQR_FACTOR = 1.5      # Tukey 离群阈值：distance > Q3 + factor*IQR 视为远端点（越小截得越狠）
VELOCITY_TASKS = {"volume_velocity", "velocity", "y_velocity"}  # 视为速度场（体量）的任务名
# ============================================================


def _scalar_view(values):
    """把场值降成可着色的 1-D 数组，并返回其种类（标量场/矢量幅值）。"""
    values = np.asarray(values)
    if values.ndim == 1 or values.shape[-1] == 1:
        return values.reshape(-1), "field"
    return np.linalg.norm(values, axis=-1), "magnitude"


def _far_point_mask(coords, iqr_factor=CLIP_DISTANCE_IQR_FACTOR):
    """返回速度场下的保留掩码：去掉离点云中心过远的远端离群点。

    用中位数中心（稳健，不被远端点本身带偏），按到中心的欧氏距离做
    Tukey 离群检测：distance > Q3 + iqr_factor * IQR 的点被截断。
    """
    center = np.nanmedian(coords, axis=0)
    distance = np.linalg.norm(coords - center, axis=1)
    q1, q3 = np.nanpercentile(distance, [25, 75])
    iqr = q3 - q1
    threshold = q3 + iqr_factor * iqr
    return distance <= threshold


def clip_velocity_far_points(coords, is_velocity, *arrays):
    """速度场时截断远端点；返回 ``(coords, *arrays)`` 截断后的结果。

    非速度场或未开启 ``CLIP_VELOCITY_FAR_POINTS`` 时原样返回。``arrays`` 是与
    ``coords`` 行对齐的场值/权重数组，用于同步截断（供各权重出图脚本复用）。
    """
    if not is_velocity or not CLIP_VELOCITY_FAR_POINTS:
        return (coords, *arrays)
    keep = _far_point_mask(coords, CLIP_DISTANCE_IQR_FACTOR)
    removed = int((~keep).sum())
    coords = np.asarray(coords)[keep]
    arrays = [np.asarray(a)[keep] for a in arrays]
    if removed:
        print(f"[velocity clip] 截断远端点 {removed} 个，保留 {coords.shape[0]} 个点")
    return (coords, *arrays)


def plot_field_comparison(case_id, coords, truth, predictions, output: Path, point_size=POINT_SIZE):
    """绘制 Ground Truth、各模型预测及其绝对误差的点云图。

    ``predictions`` 是「模型名 -> 预测场值数组」的映射。场值面板（Ground Truth
    + 预测）共用一套色标，误差面板共用另一套，便于横向比较。
    """
    import matplotlib.pyplot as plt

    coords = np.asarray(coords)
    truth_scalar, suffix = _scalar_view(truth)
    prediction_scalars = {
        label: _scalar_view(value)[0] for label, value in predictions.items()
    }

    # 速度场（矢量幅值）：截断远端离群点，避免它们把 3D 包围盒拉得过大。
    if suffix == "magnitude" and CLIP_VELOCITY_FAR_POINTS:
        keep = _far_point_mask(coords, CLIP_DISTANCE_IQR_FACTOR)
        removed = int((~keep).sum())
        coords = coords[keep]
        truth_scalar = truth_scalar[keep]
        prediction_scalars = {
            label: value[keep] for label, value in prediction_scalars.items()
        }
        if removed:
            print(
                f"[velocity clip] 截断远端点 {removed} 个，"
                f"保留 {coords.shape[0]} 个点"
            )

    # 坐标跨度，用于按真实比例设定 3D 包围盒（高度方向可拉伸）。
    span = np.nanmax(coords, axis=0) - np.nanmin(coords, axis=0)
    span = np.maximum(span, 1.0e-6)
    box_span = np.array([span[0], span[1], span[2] * BOX_ASPECT_Z_SCALE])

    # 先按总宽度（A4 宽）和各间距算出每个面板的宽度。
    # matplotlib 3D 的绘制视口是正方形（受 min(宽,高) 限制），所以面板取正方形才能把车画得最大。
    model_count = len(prediction_scalars)
    columns = model_count + 1
    panel_w = (
        FIGURE_WIDTH
        - 2 * MARGIN
        - (columns - 1) * PANEL_GAP
        - COLORBAR_GAP
        - COLORBAR_WIDTH
        - COLORBAR_LABEL_SPACE
    ) / columns
    panel_h = panel_w
    row_h = panel_h + TITLE_MARGIN

    # 场值统一色标（1~99 百分位）。
    field_values = np.concatenate([truth_scalar, *prediction_scalars.values()])
    field_min, field_max = np.nanpercentile(field_values, [1, 99])
    if not np.isfinite(field_min) or not np.isfinite(field_max) or field_max <= field_min:
        field_min, field_max = float(field_values.min()), float(field_values.max())
    if field_max <= field_min:
        field_max = field_min + 1.0

    # 绝对误差统一色标（0 ~ 95 百分位；降到 95 可避免个别大误差把色标拉得过开）。
    errors = {label: np.abs(value - truth_scalar) for label, value in prediction_scalars.items()}
    error_values = np.concatenate(list(errors.values()))
    error_min = 0.0
    error_max = float(np.nanpercentile(error_values, ERROR_MAX_PERCENTILE))
    if not np.isfinite(error_max) or error_max <= error_min:
        error_max = error_min + 1.0e-6

    colorbar_label = "Pressure" if suffix == "field" else "|Velocity|"

    # 画布总尺寸（英寸）。
    fig_w = FIGURE_WIDTH
    fig_h = MARGIN + 2 * row_h + ROW_GAP + MARGIN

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
        figure = plt.figure(figsize=(fig_w, fig_h))

        def panel_rect(col, row):
            """返回第 row 行（0=上）、第 col 列的子图位置（figure 分数）。"""
            x0 = (MARGIN + col * (panel_w + PANEL_GAP)) / fig_w
            y0 = (fig_h - MARGIN - (row + 1) * row_h - row * ROW_GAP) / fig_h
            return [x0, y0, panel_w / fig_w, panel_h / fig_h]

        def scatter_3d(col, row, values, title, cmap, vmin, vmax):
            axis = figure.add_axes(panel_rect(col, row), projection="3d")
            artist = axis.scatter(
                coords[:, 0], coords[:, 1], coords[:, 2], c=values, s=point_size,
                cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True,
                linewidths=0, edgecolors="none", alpha=1.0,
            )
            axis.set_axis_off()
            axis.view_init(elev=ELEVATION, azim=AZIMUTH)
            if BOX_ASPECT_MODE == "data":
                axis.set_box_aspect(tuple(box_span), zoom=BOX_ZOOM)
            else:
                axis.set_box_aspect((1, 1, 1), zoom=BOX_ZOOM)
            if title:
                axis.text2D(
                    0.5, TITLE_Y, title, transform=axis.transAxes,
                    ha="center", va="bottom", fontsize=TITLE_SIZE,
                )
            return axis, artist

        # 第 1 行：Ground Truth + 各模型预测（共用场值色标）。
        _, field_mappable = scatter_3d(
            0, 0, truth_scalar, "Ground Truth", CMAP, field_min, field_max
        )
        for col, (label, values) in enumerate(prediction_scalars.items(), start=1):
            scatter_3d(
                col, 0, values, f"{label} prediction", CMAP, field_min, field_max
            )

        # 第 2 行：绝对误差图（共用误差色标），对齐在各模型下方。
        error_mappable = None
        for col, (label, error) in enumerate(errors.items(), start=1):
            _, artist = scatter_3d(
                col, 1, error, label,
                ERROR_CMAP, error_min, error_max,
            )
            if error_mappable is None:
                error_mappable = artist

        # 右侧上下两个 colorbar，高度默认与面板（车）等高，居中放置。
        cbar_x0 = (
            MARGIN
            + columns * panel_w
            + (columns - 1) * PANEL_GAP
            + COLORBAR_GAP
        ) / fig_w
        cbar_w = COLORBAR_WIDTH / fig_w
        cbar_h = panel_h * COLORBAR_HEIGHT_SCALE

        field_cbar_ax = figure.add_axes(
            [
                cbar_x0,
                panel_rect(0, 0)[1] + (panel_h - cbar_h) / (2 * fig_h),
                cbar_w,
                cbar_h / fig_h,
            ]
        )
        field_cbar = figure.colorbar(field_mappable, cax=field_cbar_ax)
        field_ticks = np.linspace(field_min, field_max, COLORBAR_TICKS)
        field_cbar.set_ticks(field_ticks)
        field_cbar.set_ticklabels([f"{int(round(t))}" for t in field_ticks])
        field_cbar.set_label(colorbar_label)
        field_cbar.ax.yaxis.set_label_coords(COLORBAR_LABEL_X, 0.5)
        field_cbar.ax.tick_params(labelsize=TICK_LABEL_SIZE)

        error_cbar_ax = figure.add_axes(
            [
                cbar_x0,
                panel_rect(0, 1)[1] + (panel_h - cbar_h) / (2 * fig_h),
                cbar_w,
                cbar_h / fig_h,
            ]
        )
        error_cbar = figure.colorbar(error_mappable, cax=error_cbar_ax)
        error_ticks = np.linspace(error_min, error_max, COLORBAR_TICKS)
        error_cbar.set_ticks(error_ticks)
        error_cbar.set_ticklabels([f"{int(round(t))}" for t in error_ticks])
        error_cbar.set_label("Absolute error")
        error_cbar.ax.yaxis.set_label_coords(COLORBAR_LABEL_X, 0.5)
        error_cbar.ax.tick_params(labelsize=TICK_LABEL_SIZE)

        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=OUTPUT_DPI, bbox_inches="tight", pad_inches=0)
        plt.close(figure)
