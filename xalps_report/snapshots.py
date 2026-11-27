"""
Renders report snapshots of SMILE-processed images: the analysed (cropped, de-skewed,
normalized) region of interest with the detected leading/trailing edges overlaid, plus a
scale bar. Uses matplotlib's object API with the Agg canvas so it never touches pyplot
state or opens windows.
"""
from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from app.models.image_container import Image

LEADING_EDGE_COLOR = '#00e676'
TRAILING_EDGE_COLOR = '#ff4081'
_NICE_SCALE_BAR_LENGTHS_NM = (5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)


def render_snapshot(image: Image, output_path: str, overlay_edges: bool = True,
                    width_inches: float = 4.0, dpi: int = 220) -> None:
    """
    Saves a PNG snapshot of image.

    The processed ROI is used when available (that's the region SMILE measured), else the
    full loaded image. SMILE stores images rotated by 270 degrees (array axis 0 runs along
    the SEM image's horizontal axis); transposing and drawing with origin='lower' shows
    them in the original SEM orientation, which is also how SMILE's own viewer shows them.

    Args:
        image: A SMILE Image, processed or not.
        output_path: Destination PNG path.
        overlay_edges: Draw the consolidated edges found by SMILE, if any.
        width_inches: Figure width; the height follows the image aspect ratio.
        dpi: Output resolution.
    """

    processed = image.processed_image is not None
    data = np.asarray(image.processed_image if processed else image.image, dtype=float)
    n_x, n_y = data.shape
    height_inches = width_inches * n_y / n_x

    figure = Figure(figsize=(width_inches, height_inches), dpi=dpi)
    FigureCanvasAgg(figure)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.imshow(data.T, cmap='gray', origin='lower', interpolation='antialiased',
                extent=(0, n_x, 0, n_y))
    axes.set_xlim(0, n_x)
    axes.set_ylim(0, n_y)
    axes.set_axis_off()

    if overlay_edges and processed and image.processed:
        line_width = max(0.25, 30.0 / max(n_x, n_y))
        for edges, color in ((image.consolidated_leading_edges, LEADING_EDGE_COLOR),
                             (image.consolidated_trailing_edges, TRAILING_EDGE_COLOR)):
            if edges is None:
                continue
            rows = np.arange(np.shape(edges)[1])
            for edge in edges:
                axes.plot(edge, rows, color=color, linewidth=line_width, alpha=0.85)

    if image.pixel_size and image.pixel_size != 1.0:
        _draw_scale_bar(axes, n_x, n_y, float(image.pixel_size))

    figure.savefig(output_path, dpi=dpi)


def _draw_scale_bar(axes, n_x: int, n_y: int, pixel_size_nm: float) -> None:
    field_width_nm = n_x * pixel_size_nm
    length_nm = max((length for length in _NICE_SCALE_BAR_LENGTHS_NM if length <= field_width_nm / 4),
                    default=_NICE_SCALE_BAR_LENGTHS_NM[0])
    length_px = length_nm / pixel_size_nm
    margin = 0.04 * n_x
    bar_height = max(2.0, 0.012 * n_y)
    x0, y0 = n_x - margin - length_px, margin
    axes.add_patch(Rectangle((x0 - 0.3 * margin, y0 - 0.3 * margin),
                              length_px + 0.6 * margin, bar_height + 0.12 * n_y,
                              facecolor='black', alpha=0.55, edgecolor='none'))
    axes.add_patch(Rectangle((x0, y0), length_px, bar_height, facecolor='white', edgecolor='none'))
    label = f"{length_nm / 1000:g} µm" if length_nm >= 1000 else f"{length_nm} nm"
    axes.text(x0 + length_px / 2, y0 + bar_height + 0.015 * n_y, label, color='white',
              ha='center', va='bottom', fontsize=7)

