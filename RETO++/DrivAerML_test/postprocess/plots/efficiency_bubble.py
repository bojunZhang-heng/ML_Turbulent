"""Accuracy/efficiency bubble plot for publication figures."""

from pathlib import Path

import numpy as np


# ==================== PAPER FIGURE TUNING: START ====================
# Edit this block when adapting the figure to a journal or thesis template.
FONT_FAMILY = "Times New Roman"
FONT_SIZE = 12               # Base text size.
AXIS_LABEL_SIZE = 13         # Axis-title size.
TICK_LABEL_SIZE = 11         # Tick-label size.

FIGURE_WIDTH = 7.2           # Figure width in inches.
FIGURE_HEIGHT = 5.4          # Figure height in inches.
X_MARGIN_FRACTION = 0.10
Y_MARGIN_FRACTION = 0.12
X_SCALE = "linear"           # Use "log" when runtimes span several decades.
Y_SCALE = "linear"

# Bubble area represents peak CUDA memory.
BUBBLE_MIN_AREA = 110.0
BUBBLE_MAX_AREA = 520.0
BUBBLE_ALPHA = 0.68
BUBBLE_EDGE_WIDTH = 0.8
SHOW_MEMORY_LEGEND = True
MEMORY_LEGEND_LOCATION = "lower right"
MEMORY_LEGEND_FONT_SIZE = 9
MEMORY_LEGEND_TITLE_SIZE = 10

# Annotation appearance and placement.
ANNOTATION_FONT_SIZE = 9
ANNOTATION_X_PAD = 7
ANNOTATION_Y_PAD = 7
ANNOTATION_BOX_PAD = 0.22
ANNOTATION_BOX_ALPHA = 0.88
ANNOTATION_ARROW_WIDTH = 0.7
LABEL_COLLISION_PAD_PIXELS = 3.0

# Axes and output.
SHOW_TITLE = False
TITLE_TEXT = "Accuracy and computational efficiency"
TITLE_SIZE = 14
GRID_ALPHA = 0.25
GRID_LINE_WIDTH = 0.7
OUTPUT_DPI = 300             # Use 300-600 dpi for publication raster figures.
# ===================== PAPER FIGURE TUNING: END =====================


def _scaled_bubble_areas(memory_values: list[float | None]) -> np.ndarray:
    """Map finite CUDA-memory measurements to a stable visual area range."""
    values = np.asarray(
        [np.nan if value is None else float(value) for value in memory_values],
        dtype=float,
    )
    finite = np.isfinite(values) & (values >= 0.0)
    areas = np.full(values.shape, BUBBLE_MIN_AREA, dtype=float)
    if not finite.any():
        return areas

    finite_values = values[finite]
    lower = float(finite_values.min())
    upper = float(finite_values.max())
    if np.isclose(lower, upper):
        areas[finite] = 0.5 * (BUBBLE_MIN_AREA + BUBBLE_MAX_AREA)
    else:
        # Area, rather than radius, varies linearly with measured memory.
        areas[finite] = BUBBLE_MIN_AREA + (
            (finite_values - lower) / (upper - lower)
        ) * (BUBBLE_MAX_AREA - BUBBLE_MIN_AREA)
    return areas


def _add_memory_legend(axis, memory_values, areas):
    """Add a compact size legend and return it for collision avoidance."""
    finite_pairs = [
        (float(memory), float(area))
        for memory, area in zip(memory_values, areas)
        if memory is not None and np.isfinite(memory) and memory >= 0.0
    ]
    if not SHOW_MEMORY_LEGEND or not finite_pairs:
        return None

    finite_pairs.sort(key=lambda item: item[0])
    selected_indices = sorted({0, len(finite_pairs) // 2, len(finite_pairs) - 1})
    handles = []
    labels = []
    for index in selected_indices:
        memory, area = finite_pairs[index]
        handles.append(
            axis.scatter(
                [], [],
                s=area,
                facecolor="0.75",
                edgecolor="black",
                linewidth=BUBBLE_EDGE_WIDTH,
                alpha=BUBBLE_ALPHA,
            )
        )
        labels.append(f"{memory:.3g}")
    legend = axis.legend(
        handles,
        labels,
        title="Peak CUDA memory (GiB)",
        loc=MEMORY_LEGEND_LOCATION,
        frameon=True,
        framealpha=0.9,
        fontsize=MEMORY_LEGEND_FONT_SIZE,
        borderpad=0.7,
        labelspacing=1.0,
    )
    legend.get_title().set_fontsize(MEMORY_LEGEND_TITLE_SIZE)
    return legend


def _expanded_bbox(bbox, padding: float):
    from matplotlib.transforms import Bbox

    return Bbox.from_extents(
        bbox.x0 - padding,
        bbox.y0 - padding,
        bbox.x1 + padding,
        bbox.y1 + padding,
    )


def _place_annotation(axis, figure, text: str, point, occupied_boxes):
    """Place one annotation inside the axes while avoiding existing labels."""
    dx = ANNOTATION_X_PAD
    dy = ANNOTATION_Y_PAD
    candidates = (
        (dx, dy, "left", "bottom"),
        (-dx, dy, "right", "bottom"),
        (dx, -dy, "left", "top"),
        (-dx, -dy, "right", "top"),
        (0, 2 * dy, "center", "bottom"),
        (0, -2 * dy, "center", "top"),
        (2 * dx, 0, "left", "center"),
        (-2 * dx, 0, "right", "center"),
    )
    axes_box = axis.get_window_extent(figure.canvas.get_renderer())
    best = None
    best_overlap = float("inf")

    for x_offset, y_offset, horizontal, vertical in candidates:
        annotation = axis.annotate(
            text,
            xy=point,
            xytext=(x_offset, y_offset),
            textcoords="offset points",
            ha=horizontal,
            va=vertical,
            fontsize=ANNOTATION_FONT_SIZE,
            annotation_clip=True,
            bbox={
                "boxstyle": f"round,pad={ANNOTATION_BOX_PAD}",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": ANNOTATION_BOX_ALPHA,
            },
            arrowprops={
                "arrowstyle": "-",
                "color": "0.35",
                "linewidth": ANNOTATION_ARROW_WIDTH,
                "shrinkA": 2,
                "shrinkB": 5,
            },
            zorder=4,
        )
        figure.canvas.draw()
        bbox = annotation.get_window_extent(figure.canvas.get_renderer())
        inside = axes_box.contains(bbox.x0, bbox.y0) and axes_box.contains(
            bbox.x1, bbox.y1
        )
        overlap = sum(bbox.overlaps(existing) for existing in occupied_boxes)
        if inside and overlap == 0:
            if best is not None:
                best.remove()
            occupied_boxes.append(
                _expanded_bbox(bbox, LABEL_COLLISION_PAD_PIXELS)
            )
            return annotation
        if inside and overlap < best_overlap:
            if best is not None:
                best.remove()
            best = annotation
            best_overlap = overlap
        else:
            annotation.remove()

    # Dense plots may have no collision-free candidate. Keep the least
    # overlapping in-bounds candidate instead of allowing text outside axes.
    if best is not None:
        figure.canvas.draw()
        bbox = best.get_window_extent(figure.canvas.get_renderer())
        occupied_boxes.append(_expanded_bbox(bbox, LABEL_COLLISION_PAD_PIXELS))
        return best

    # Only reached when the text cannot fit at any candidate position.
    return axis.annotate(
        text,
        xy=point,
        xytext=(0, 0),
        textcoords="offset points",
        ha="center",
        va="center",
        fontsize=ANNOTATION_FONT_SIZE,
        annotation_clip=True,
        bbox={
            "boxstyle": f"round,pad={ANNOTATION_BOX_PAD}",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": ANNOTATION_BOX_ALPHA,
        },
        zorder=4,
    )


def plot_efficiency_bubble(summaries: dict, output: Path):
    """Plot inference time against parameters, sized by peak CUDA memory."""
    import matplotlib.pyplot as plt

    if not summaries:
        raise ValueError("Cannot draw an efficiency bubble plot without models")

    labels = list(summaries)
    times = []
    parameters = []
    errors = []
    memories = []
    for label in labels:
        summary = summaries[label]
        efficiency = summary["efficiency"]
        times.append(float(efficiency["milliseconds_per_case"]))
        parameters.append(float(efficiency["parameter_count"]) / 1e6)
        errors.append(
            float(
                summary["physical_metrics"]["case_equal_weighted"]
                ["relative_l2"]["mean"]
            )
        )
        memory = efficiency.get("peak_cuda_memory_gb")
        memories.append(None if memory is None else float(memory))

    times = np.asarray(times, dtype=float)
    parameters = np.asarray(parameters, dtype=float)
    if not np.all(np.isfinite(times)) or np.any(times <= 0.0):
        raise ValueError("milliseconds_per_case must contain finite positive values")
    if not np.all(np.isfinite(parameters)) or np.any(parameters < 0.0):
        raise ValueError("parameter_count must contain finite non-negative values")
    areas = _scaled_bubble_areas(memories)

    paper_style = {
        "font.family": "serif",
        "font.serif": [FONT_FAMILY],
        "font.size": FONT_SIZE,
        "axes.labelsize": AXIS_LABEL_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "xtick.labelsize": TICK_LABEL_SIZE,
        "ytick.labelsize": TICK_LABEL_SIZE,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
    }
    with plt.rc_context(paper_style):
        figure, axis = plt.subplots(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))
        colors = plt.get_cmap("tab10").colors
        for index in range(len(labels)):
            axis.scatter(
                times[index],
                parameters[index],
                s=areas[index],
                alpha=BUBBLE_ALPHA,
                color=colors[index % len(colors)],
                edgecolor="black",
                linewidth=BUBBLE_EDGE_WIDTH,
                zorder=3,
            )

        axis.set_xscale(X_SCALE)
        axis.set_yscale(Y_SCALE)
        axis.margins(x=X_MARGIN_FRACTION, y=Y_MARGIN_FRACTION)
        axis.set_xlabel("Inference time per case (ms)")
        axis.set_ylabel("Number of parameters (million)")
        if SHOW_TITLE:
            axis.set_title(TITLE_TEXT)
        axis.grid(alpha=GRID_ALPHA, linewidth=GRID_LINE_WIDTH, zorder=0)

        memory_legend = _add_memory_legend(axis, memories, areas)

        # Axis limits and pixel extents must be final before placing labels.
        figure.tight_layout()
        figure.canvas.draw()
        occupied_boxes = []
        if memory_legend is not None:
            occupied_boxes.append(
                _expanded_bbox(
                    memory_legend.get_window_extent(figure.canvas.get_renderer()),
                    LABEL_COLLISION_PAD_PIXELS,
                )
            )
        for label, time_value, parameter_value, error in zip(
            labels, times, parameters, errors
        ):
            _place_annotation(
                axis,
                figure,
                f"{label}\nL2={error:.4g}",
                (time_value, parameter_value),
                occupied_boxes,
            )

        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=OUTPUT_DPI, bbox_inches="tight")
        plt.close(figure)
