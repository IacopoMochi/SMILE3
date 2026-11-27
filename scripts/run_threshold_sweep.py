import os
import sys

import numpy as np
from PyQt6 import QtWidgets

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root on path

from app.controllers.main_window_controller import MainWindow
from app.models.image_container import Image
from app.processors.parameters_collector import gather_parameters

FOLDER = "/Users/iacopo/scratch/sem-xil220901g/Sigma_0"
THRESHOLDS = np.round(np.arange(0.20, 0.80 + 1e-9, 0.05), 2)
USE_MULTITAPER = True


def load_images(window, folder_path):
    for root, _dirs, files in os.walk(folder_path):
        image_id = len(window.images_list.images_list)
        for file_name in sorted(files):
            if file_name.lower().endswith(('.jpg', '.tiff', '.png', '.tif', '.jpeg')):
                image_object = Image(image_id, root, file_name)
                image_object.load_image()
                gather_parameters(window, image_object)
                window.images_list.add_image_to_list(image_object)
                image_id += 1
    window.table_controller.update_with_image(window.images_list)


def main():
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()  # never call .show() -> stays invisible/headless

    load_images(window, FOLDER)
    if not window.images_list.images_list:
        raise RuntimeError(f"No images found in {FOLDER}")

    window.radioButton_26.setChecked(USE_MULTITAPER)

    folder_name = os.path.basename(os.path.normpath(FOLDER))
    suffix = "_multitaper" if USE_MULTITAPER else ""

    for threshold in THRESHOLDS:
        window.threshold_line_edit.setText(f"{threshold:.2f}")
        window.process_image(recalculate_metrics=False)

        label = f"{threshold:g}"  # 0.2, 0.25, ... no forced trailing zero
        output_path = os.path.join(FOLDER, f"{folder_name}_threshold_{label}{suffix}.xlsx")
        window.data_exporter.select_target_file = lambda p=output_path: p
        window.data_exporter.export_data()
        print(f"threshold={threshold:.2f} -> {output_path}")

    app.quit()


if __name__ == "__main__":
    main()
