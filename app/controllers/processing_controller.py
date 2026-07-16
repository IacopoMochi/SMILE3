import time

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6 import QtWidgets
from PyQt6.QtWidgets import QTableWidget
from matplotlib import pyplot as plt
from scipy.optimize import brentq, minimize_scalar

from app.models.image_container import Image
from app.models.images_list import ImagesList
from app.processors.parameters_collector import gather_parameters

METRIC_ATTRIBUTE_BY_LABEL = {
    "Unbiased LWR fit": "unbiased_LWR_fit",
    "Unbiased LER fit": "unbiased_LER_fit",
    "Standard LER": "standard_LER",
    "Standard LWR": "standard_LWR",
    "Unbiased LER": "unbiased_LER",
    "Biased LER": "biased_LER",
}


class ProcessingController:
    """
    A controller class to manage the processing of images in the application.

    Attributes:
        window: The main application window for user interaction.
        images_list (ImagesList): The list of images to be processed.
        table (QTableWidget): The table widget displaying the images.
        number_selected_images (int): The number of selected images to be processed.
    """

    def __init__(self, window, images_list: ImagesList, table: QTableWidget):
        self.window = window
        self.images_list = images_list
        self.table = table
        self.number_selected_images = None
        self.paused = False
        self.stop_requested = False

    def checkpoint(self) -> bool:
        """
        Per-iteration pause/stop checkpoint for the processing loops.

        Pumps the Qt event queue once (so button clicks/UI repaints keep happening, same as
        the plain processEvents() call this replaces), then, if paused, spin-waits until either
        resumed or stopped. Stop always wins even mid-pause, since it flips the loop condition.

        Returns:
            bool: True if the caller's loop should stop (break) now.
        """

        QtWidgets.QApplication.processEvents()
        while self.paused and not self.stop_requested:
            QtWidgets.QApplication.processEvents()
            time.sleep(0.05)
        return self.stop_requested

    def set_up_progress_bar(self) -> None:
        """
        Sets up the progress bar in the main window for tracking image processing progress.
        """

        self.window.image_progressBar.setMinimum(0)
        self.window.image_progressBar.setMaximum(self.number_selected_images)
        self.window.image_progressBar.setValue(0)

    def process_image(self, image: Image) -> None:
        """
        Processes a single image if it is selected in the table.

        The image goes through several processing steps from the Image class, which in turn utilizes methods from
        several classes: gathering parameters, pre-processing, finding edges, post-processing, multi-taper processing
        and calculating metrics. If an error occurs during processing, an error message is displayed.

        Args:
            image (Image): The image to be processed.
        """

        if self.table.item(image.id, 0).checkState() == Qt.CheckState.Checked:
            try:
                gather_parameters(self.window, image)
                image.pre_processing()
                image.find_edges()

                if image.parameters["SaveDiagnostics"]:
                    image.save_edge_fit_diagnostics()

                image.post_processing(True if self.window.edge_distortion_correction.isChecked() else False)
                image.multi_taper(True if self.window.radioButton_26.isChecked() else False)
                image.calculate_metrics(
                    use_multi_taper=self.window.radioButton_26.isChecked(),
                    taper_function=self.window.comboBox_2.currentText(),
                    number_of_tapers=int(self.window.lineEdit_16.text()),
                )
                image.processed = True
            except Exception as e:
                self.window.show_error_message(f"Error has occurred while processing image: {e}")

    def recalculate_metrics(self, image: Image) -> None:
        """
        Recalculates metrics for a given image by performing post-processing and multi-taper steps.

        Args:
            image (Image): The image whose metrics are to be recalculated.

        Raises:
            Exception: If an error occurs during the post-processing, multi-taper, or metrics calculation steps.
        """

        try:
            image.post_processing(True if self.window.edge_distortion_correction.isChecked() else False)
            image.multi_taper(True if self.window.radioButton_26.isChecked() else False)
            image.calculate_metrics(
                use_multi_taper=self.window.radioButton_26.isChecked(),
                taper_function=self.window.comboBox_2.currentText(),
                number_of_tapers=int(self.window.lineEdit_16.text()),
            )
        except Exception as e:
            self.window.show_error_message(f"Error has occurred while recalculating image: {e}")

    def get_selected_processed_images(self) -> list[Image]:
        """
        Returns the images that are both checked in the table and already processed.
        """

        return [
            image for image in self.images_list.images_list
            if self.table.item(image.id, 0).checkState() == Qt.CheckState.Checked and image.processed
        ]

    def has_unprocessed_selected_images(self) -> bool:
        """
        Returns True if any currently selected (checked) image has not been processed yet.
        """

        return any(
            not image.processed for image in self.images_list.images_list
            if self.table.item(image.id, 0).checkState() == Qt.CheckState.Checked
        )

    def _reprocess_image_at_threshold(self, image: Image, threshold: float) -> None:
        """
        Re-runs edge finding and metric calculation for a single image at the given threshold,
        without re-loading or re-normalizing the image.

        Args:
            image (Image): The image to re-evaluate.
            threshold (float): The threshold value to try.
        """

        self.window.threshold_line_edit.setText(str(threshold))
        gather_parameters(self.window, image)
        image.find_edges()
        image.post_processing(True if self.window.edge_distortion_correction.isChecked() else False)
        image.multi_taper(True if self.window.radioButton_26.isChecked() else False)
        image.calculate_metrics(
            use_multi_taper=self.window.radioButton_26.isChecked(),
            taper_function=self.window.comboBox_2.currentText(),
            number_of_tapers=int(self.window.lineEdit_16.text()),
        )

    def evaluate_cd_at_threshold(self, image: Image, threshold: float) -> float:
        """
        Re-runs edge finding and metric calculation for a single image at the given threshold,
        without re-loading or re-normalizing the image.

        Args:
            image (Image): The image to re-evaluate.
            threshold (float): The threshold value to try.

        Returns:
            float: The resulting average critical dimension for the image.
        """

        self._reprocess_image_at_threshold(image, threshold)
        return image.critical_dimension_estimate

    def evaluate_metric_at_threshold(self, image: Image, threshold: float, metric_attribute: str) -> float:
        """
        Re-runs edge finding and metric calculation for a single image at the given threshold,
        without re-loading or re-normalizing the image.

        Args:
            image (Image): The image to re-evaluate.
            threshold (float): The threshold value to try.
            metric_attribute (str): Name of the Image attribute to read back (e.g. "standard_LWR").

        Returns:
            float: The resulting metric value, or np.inf if it is missing/NaN (so a failed fit
                never wins a minimization search).
        """

        self._reprocess_image_at_threshold(image, threshold)
        value = getattr(image, metric_attribute)
        if value is None or np.isnan(value):
            return np.inf
        return value

    def optimize_threshold_for_image(self, image: Image, metric_attribute: str,
                                      bounds: tuple[float, float] = (0.3, 0.7)) -> float:
        """
        Finds the threshold within the given bounds that minimizes the given metric attribute
        for a single image, leaves the image reprocessed at that optimal threshold, and returns
        the optimal threshold value.

        Args:
            image (Image): The image to optimize.
            metric_attribute (str): Name of the Image attribute to minimize.
            bounds (tuple[float, float]): (min, max) threshold values to search within.

        Returns:
            float: The optimal threshold value, or None if optimization failed.
        """

        try:
            result = minimize_scalar(
                lambda t: self.evaluate_metric_at_threshold(image, t, metric_attribute),
                bounds=bounds, method="bounded", options={"xatol": 1e-4}
            )
            optimal_threshold = result.x
            self._reprocess_image_at_threshold(image, optimal_threshold)
            return optimal_threshold
        except Exception as e:
            self.window.show_error_message(f"Error has occurred while optimizing threshold for image: {e}")
            return None

    def compute_target_cd(self) -> tuple[float, list[Image]]:
        """
        Computes the shared target CD (half the average pitch across selected, processed
        images with valid pitch/CD estimates), for use by both the "Auto Threshold" and
        "Discrete Auto Threshold" calibration flows.

        Assumes a first processing pass (with threshold 0.5) has already populated pitch and
        CD estimates for the selected images.

        Returns:
            tuple[float, list[Image]]: (target_cd, candidate_images).

        Raises:
            RuntimeError: If there are no processed images with valid pitch/CD estimates.
        """

        candidate_images = [
            image for image in self.get_selected_processed_images()
            if image.pitch_estimate is not None and not np.isnan(image.pitch_estimate)
            and image.critical_dimension_estimate is not None and not np.isnan(image.critical_dimension_estimate)
        ]
        if not candidate_images:
            raise RuntimeError("No processed images with valid pitch and CD estimates were found.")

        average_pitch = np.mean([image.pitch_estimate for image in candidate_images])
        return average_pitch / 2, candidate_images

    def calibrate_threshold_for_image(self, image: Image, target_cd: float,
                                       bounds: tuple[float, float] = (0.01, 0.99)) -> float:
        """
        Calibrates a single image's threshold so its own average CD matches target_cd, leaves
        the image reprocessed at that threshold, and returns the calibrated threshold value.

        Args:
            image (Image): The image to calibrate.
            target_cd (float): The CD value to match.
            bounds (tuple[float, float]): (min, max) threshold values to search within.

        Returns:
            float: The calibrated threshold value.
        """

        def cd_error(threshold: float) -> float:
            return self.evaluate_cd_at_threshold(image, threshold) - target_cd

        try:
            threshold = brentq(cd_error, bounds[0], bounds[1], xtol=1e-4)
        except ValueError:
            threshold = minimize_scalar(
                lambda t: abs(cd_error(t)), bounds=bounds, method="bounded",
                options={"xatol": 1e-4}
            ).x

        self._reprocess_image_at_threshold(image, threshold)
        return threshold

    def auto_threshold(self) -> float:
        """
        Calibrates the threshold so that the average critical dimension of the image closest
        to half the average pitch matches half the average pitch exactly.

        Assumes a first processing pass (with threshold 0.5) has already populated pitch and
        CD estimates for the selected images.

        Returns:
            float: The calibrated threshold value.

        Raises:
            RuntimeError: If there are no processed images with valid pitch/CD estimates.
        """

        target_cd, candidate_images = self.compute_target_cd()

        target_image = min(candidate_images, key=lambda image: abs(image.critical_dimension_estimate - target_cd))

        def cd_error(threshold: float) -> float:
            return self.evaluate_cd_at_threshold(target_image, threshold) - target_cd

        try:
            threshold = brentq(cd_error, 0.01, 0.99, xtol=1e-4)
        except ValueError:
            threshold = minimize_scalar(
                lambda t: abs(cd_error(t)), bounds=(0.01, 0.99), method="bounded",
                options={"xatol": 1e-4}
            ).x

        self.window.threshold_line_edit.setText(f"{threshold:.4f}")
        return threshold

    def update_progress_bar(self, number_processed_images: int) -> None:
        """
        Updates the progress bar and status label to reflect the number of processed images.

        Args:
            number_processed_images (int): The number of images that have been processed so far.
        """

        self.window.image_progressBar.setValue(number_processed_images)
        self.window.status_label.setText(f'Processing {number_processed_images} of {self.number_selected_images}')
        QtWidgets.QApplication.processEvents()

    def get_number_selected_images(self) -> None:
        """
        Iterates through the images list and counts how many images are selected to be processed in the table.
        """

        number_selected_images = 0
        for image in self.images_list.images_list:
            if self.table.item(image.id, 0).checkState() == Qt.CheckState.Checked:
                number_selected_images += 1
        self.number_selected_images = number_selected_images
