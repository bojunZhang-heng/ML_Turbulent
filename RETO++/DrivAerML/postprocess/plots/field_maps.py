"""Ground-truth and prediction point-cloud maps on a shared color scale."""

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
POINT_SIZE = 2.0
ELEVATION = 18
AZIMUTH = -55
BOX_ASPECT_MODE = "data"   # "data" = proportional to coordinate spans; "equal" = cube (1,1,1).

FIGURE_WIDTH_PER_PANEL = 4.2
FIGURE_HEIGHT = 4.6
COLORBAR_SHRINK = 0.65
COLORBAR_ASPECT = 22
COLORBAR_PAD = 0.02
# ===================== PAPER FIGURE TUNING: END =====================


def _scalar_view(values):
    """Reduce a field to a 1-D colorable array and label its kind."""
    values = np.asarray(values)
    if values.ndim == 1 or values.shape[-1] == 1:
        return values.reshape(-1), "field"
    return np.linalg.norm(values, axis=-1), "magnitude"


def plot_field_comparison(case_id, coords, truth, predictions, output: Path, point_size=POINT_SIZE):
    """Plot Ground Truth and each model as point clouds on one colorbar.

    ``predictions`` maps a model label to its predicted field array. Every
    panel (Ground Truth + predictions) shares the same vmin/vmax so the colors
    are directly comparable across the four panels.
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

    # One shared color scale across Ground Truth and every model.
    field_values = np.concatenate([truth_scalar, *prediction_scalars.values()])
    field_min, field_max = np.nanpercentile(field_values, [1, 99])
    if not np.isfinite(field_min) or not np.isfinite(field_max) or field_max <= field_min:
        field_min, field_max = float(field_values.min()), float(field_values.max())
    if field_max <= field_min:
        field_max = field_min + 1.0

    titles = ["Ground Truth", *[f"{label} prediction" for label in prediction_scalars]]
    fields = [truth_scalar, *list(prediction_scalars.values())]
    column_count = len(titles)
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
            figsize=(FIGURE_WIDTH_PER_PANEL * column_count, FIGURE_HEIGHT)
        )
        axes = []
        mappable = None
        for index, (title, values) in enumerate(zip(titles, fields), start=1):
            axis = figure.add_subplot(1, column_count, index, projection="3d")
            mappable = axis.scatter(
                coords[:, 0], coords[:, 1], coords[:, 2], c=values, s=point_size,
                cmap=CMAP, vmin=field_min, vmax=field_max, rasterized=True,
            )
            axis.set_title(title)
            axis.set_axis_off()
            axis.view_init(elev=ELEVATION, azim=AZIMUTH)
            if BOX_ASPECT_MODE == "data":
                axis.set_box_aspect(tuple(span))
            else:
                axis.set_box_aspect((1, 1, 1))
            axes.append(axis)

        # A single colorbar shared by all four panels.
        colorbar = figure.colorbar(
            mappable,
            ax=axes,
            shrink=COLORBAR_SHRINK,
            aspect=COLORBAR_ASPECT,
            pad=COLORBAR_PAD,
        )
        colorbar.set_label(colorbar_label)
        colorbar.ax.tick_params(labelsize=TICK_LABEL_SIZE)

        figure.tight_layout()
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=OUTPUT_DPI, bbox_inches="tight")
        plt.close(figure)
