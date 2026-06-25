import os

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def save_edge_fit_diagnostic_plots(image) -> None:
    """
    Saves a PNG per edge ("leading"/"trailing") showing the fit captured by
    EdgeDetector.edge_detection() for the middle row of the central line, so the
    threshold/fit behavior can be inspected visually.
    """

    diagnostics = getattr(image, "edge_fit_diagnostics", None)
    if not diagnostics:
        return

    output_dir = os.path.join(image.folder, "diagnostics")
    os.makedirs(output_dir, exist_ok=True)

    for edge_label, data in diagnostics.items():
        _save_single_diagnostic_plot(image, edge_label, data, output_dir)


def _save_single_diagnostic_plot(image, edge_label, data, output_dir) -> None:
    x = data["x"]
    segment = data["segment"]
    threshold = data["threshold"]
    edge_position = data["edge_position"]
    fit_function = data["fit_function"]
    fit_coefficients = data["fit_coefficients"]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x, segment, "o", color="tab:blue", label="Pixel intensity")

    if fit_coefficients is not None:
        x_dense = np.linspace(x[0], x[-1], 200)
        fitted_curve = np.polyval(fit_coefficients, x_dense)
        ax.plot(x_dense, fitted_curve, "-", color="tab:orange", label=f"{fit_function} fit")

    ax.axhline(threshold, color="tab:green", linestyle="--", label=f"Threshold ({threshold:g})")
    if edge_position is not None and not np.isnan(edge_position):
        ax.axvline(edge_position, color="tab:red", linestyle="--",
                    label=f"Detected edge ({edge_position:.2f})")

    ax.set_xlabel("Pixel position")
    ax.set_ylabel("Normalized intensity")
    ax.set_title(
        f"{image.file_name} - {edge_label} edge fit "
        f"(line {data['line_index']}, row {data['row']})"
    )
    ax.legend(loc="best")
    fig.tight_layout()

    output_path = os.path.join(output_dir, f"{image.file_name}_{edge_label}_edge_fit.png")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_preprocessing_diagnostic_plot(image, image_original, image_cropped_rotated, image_normalized) -> None:
    """
    Saves a PNG showing the original image, the image after cropping/rotating, and the
    image after normalization, so the preprocessing steps in PreProcessor.normalize_image()
    can be inspected visually.
    """

    output_dir = os.path.join(image.folder, "diagnostics")
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(3, 1, figsize=(6, 15))
    ax[0].imshow(image_original)
    ax[0].set_title("Original")
    ax[1].imshow(image_cropped_rotated)
    ax[1].set_title("Cropped and rotated")
    ax[2].imshow(image_normalized)
    ax[2].set_title("Normalized")
    fig.tight_layout()

    output_path = os.path.join(output_dir, f"{image.file_name}_preprocessing.png")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)