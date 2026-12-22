"""Ground-truth, prediction and absolute-error point-cloud maps."""

from __future__ import annotations

from pathlib import Path

import numpy as np


# ==================== PAPER FIGURE TUNING: START ====================
# Edit this block when adapting the figure to a journal or thesis template.
FONT_FAMILY = "Times New Roman"
FONT_SIZE = 12             # Base text size.
TITLE_SIZE = 13            # Subplot title size.
TICK_LABEL_SIZE = 11       # Colorbar tick-label size.

OUTPUT_DPI = 300           # Use 300-600 dpi for publication raster figures.
CMAP = "viridis"
ERROR_CMAP = "magma"
POINT_SIZE = 2.0
ELEVATION = 18
AZIMUTH = 125              # Rotated so the vehicle front faces diagonally forward.
BOX_ASPECT_MODE = "data"   # "data" = proportional to coordinate spans; "equal" = cube.

FIGURE_WIDTH_PER_PANEL = 4.2
FIGURE_HEIGHT_PER_ROW = 4.6
COLORBAR_WIDTH = 0.015
COLORBAR_GAP = 0.02
TITLE_Y = 0.70             # Title vertical position in axes fraction (1=top, lower = closer to car).
CAMERA_DIST = 7.0          # 3D camera distance; smaller = zoomed-in car (default ~10).
# ===================== PAPER FIGURE TUNING: END =====================


def _scalar_view(values):
    """Reduce a field to a 1-D colorable array and label its kind."""
    values = np.asarray(values)
    if values.ndim == 1 or values.shape[-1] == 1:
        return values.reshape(-1), "field"
    return np.linalg.norm(values, axis=-1), "magnitude"


def plot_field_comparison(case_id, coords, truth, predictions, output: Path, point_size=POINT_SIZE):
    """Plot Ground Truth, predictions and their absolute errors as point clouds.

    ``predictions`` maps a model label to its predicted field array. The field
    panels (Ground Truth + predictions) share one color scale, and the error
    panels share another, so colors are directly comparable.
    """
    import matplotlib.pyplot as plt

    coords = np.asarray(coords)
    truth_scalar, suffix = _scalar_view(truth)
    prediction_scalars = {
        label: _scalar_view(value)[0] for label, value in predictions.items()
    }

    # Coordinate spans for a data-proportional 3-D box (keeps the car shape).
    span = np.nanmax(coords, axis=0) - np.nanmin(coords, axis=0)
    span = np.maximum(span, 1.0e-6)

    # Shared field color scale.
    field_values = np.concatenate([truth_scalar, *prediction_scalars.values()])
    field_min, field_max = np.nanpercentile(field_values, [1, 99])
    if not np.isfinite(field_min) or not np.isfinite(field_max) or field_max <= field_min:
        field_min, field_max = float(field_values.min()), float(field_values.max())
    if field_max <= field_min:
        field_max = field_min + 1.0

    # Shared absolute-error color scale.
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
            figsize=(
                FIGURE_WIDTH_PER_PANEL * columns,
                FIGURE_HEIGHT_PER_ROW * 2,
            )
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
                axis.set_box_aspect(tuple(span))
            else:
                axis.set_box_aspect((1, 1, 1))
            axis.dist = CAMERA_DIST
            axis.text2D(
                0.5, TITLE_Y, title, transform=axis.transAxes,
                ha="center", va="bottom", fontsize=TITLE_SIZE,
            )
            return axis, artist

        # Row 1: Ground Truth + predictions (shared field color scale).
        panel = 1
        _, field_mappable = scatter_3d(
            panel, truth_scalar, "Ground Truth", CMAP, field_min, field_max
        )
        for label, values in prediction_scalars.items():
            panel += 1
            scatter_3d(
                panel, values, f"{label} prediction", CMAP, field_min, field_max
            )

        # Row 2: absolute-error maps (shared error color scale), aligned under models.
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

        # Dedicated stacked colorbar axes on the right (no overlap with panels).
        figure.subplots_adjust(
            left=0.02, right=0.86, top=0.96, bottom=0.04,
            wspace=0.06, hspace=0.12,
        )
        field_cbar_ax = figure.add_axes([0.88, 0.55, COLORBAR_WIDTH, 0.35])
        field_cbar = figure.colorbar(field_mappable, cax=field_cbar_ax)
        field_cbar.set_label(colorbar_label)
        field_cbar.ax.tick_params(labelsize=TICK_LABEL_SIZE)

        error_cbar_ax = figure.add_axes([0.88, 0.08, COLORBAR_WIDTH, 0.35])
        error_cbar = figure.colorbar(error_mappable, cax=error_cbar_ax)
        error_cbar.set_label("Absolute error")
        error_cbar.ax.tick_params(labelsize=TICK_LABEL_SIZE)

        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=OUTPUT_DPI, bbox_inches="tight")
        plt.close(figure)
