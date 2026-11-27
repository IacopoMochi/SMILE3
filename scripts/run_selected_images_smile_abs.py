"""
One-off analysis script (not part of the app): copy the 7 images selected by the
L1 calibration in scripts/find_calibration_threshold_abs.py (one per Sigma_XX subfolder
of /Users/iacopo/scratch/sem-xil220901g, each the closest-to-15.69nm CD image at the
calibrated threshold T*=0.27634, minimizing sum_k(abs(CD_k - 15.69))) into a single
fresh folder, then run the app's normal SMILE processing pipeline on that folder at
T*=0.27634 and export the results via the app's built-in DataExporter.

Run with:
    QT_QPA_PLATFORM=offscreen PYTHONPATH=<repo root> /Users/iacopo/.venvs/SMILE3/bin/python3 \
        scripts/run_selected_images_smile_abs.py
"""
import os
import shutil
import sys

from PyQt6 import QtWidgets

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root on path

from app.controllers.main_window_controller import MainWindow  # noqa: E402

SOURCE_ROOT = "/Users/iacopo/scratch/sem-xil220901g"
DEST_FOLDER = "/Users/iacopo/scratch/sem-xil220901g_selected_T0.27634_abs"
THRESHOLD = 0.27634

# (subfolder, file_name) chosen by find_calibration_threshold_abs.py at T*=0.27634
SELECTED_IMAGES = [
    ("Sigma_0", "xil220901g-d3-p32-s0-1.tif"),
    ("Sigma_2", "xil220901g-d2-p32-s2-1.tif"),
    ("Sigma_4", "xil220901g-d4-p32-s4-1.tif"),
    ("Sigma_6", "xil220901g-d7-p32-s6-1.tif"),
    ("Sigma_8", "xil220901g-d8-p32-s8-1.tif"),
    ("Sigma_10", "xil220901g-d15-p32-s10-2.tif"),
    ("Sigma_12", "xil220901g-d20-p32-s12-2.tif"),
]


def copy_selected_images() -> None:
    if os.path.isdir(DEST_FOLDER) and os.listdir(DEST_FOLDER):
        raise RuntimeError(f"{DEST_FOLDER} already exists and is not empty; aborting.")
    os.makedirs(DEST_FOLDER, exist_ok=True)
    for subfolder, file_name in SELECTED_IMAGES:
        src = os.path.join(SOURCE_ROOT, subfolder, file_name)
        dst = os.path.join(DEST_FOLDER, file_name)
        shutil.copy2(src, dst)
        print(f"copied {src} -> {dst}")


def main() -> None:
    copy_selected_images()

    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()  # never call .show() -> stays invisible/headless

    window.image_loader.load_images_from_path(DEST_FOLDER, recursive=False)
    window.table_controller.update_with_image(window.images_list)
    if not window.images_list.images_list:
        raise RuntimeError(f"No images found in {DEST_FOLDER}")

    window.threshold_line_edit.setText(f"{THRESHOLD}")
    window.process_image(recalculate_metrics=False)

    output_path = os.path.join(DEST_FOLDER, f"sem-xil220901g_selected_threshold_{THRESHOLD}.xlsx")
    window.data_exporter.export_data_to_file(output_path)
    print(f"Exported: {output_path}")

    app.quit()


if __name__ == "__main__":
    main()
