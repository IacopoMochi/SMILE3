import os
from pathlib import Path

from PyQt6 import QtWidgets, uic
from PyQt6.QtCore import Qt
from pyqtgraph import PlotWidget
from PyQt6.QtWidgets import QMessageBox, QTableWidgetItem
from PyQt6.QtGui import QIntValidator, QDoubleValidator

from app.models.images_list import ImagesList
from app.controllers.table_controller import TableController
from app.utils.display_calculation_result_images import ResultImagesManager
from app.view.display_image import ImageDisplayManager
from app.controllers.folder_image_loader import FolderImageLoader
from app.controllers.processing_controller import ProcessingController, METRIC_ATTRIBUTE_BY_LABEL
from app.models.average_image import AverageImage
from app.controllers.data_export_controller import DataExporter
from app.utils.table_clipboard import enable_copy_to_clipboard



class MainWindow(QtWidgets.QMainWindow):
    """
    Main window class for the application that handles UI setup, image loading,
    processing, and displaying results.
    """

    def __init__(self):
        super(MainWindow, self).__init__()
        uiPath = str(Path(__file__).parent.parent / "ui/window.ui")
        uic.loadUi(uiPath, self)

        self.init_ui()
        self.init_ui_for_roi()
        self.init_classes()
        self.setup_connections()

    def init_classes(self):
        """
        Initialize the main window class.
        """

        self.images_list = ImagesList()
        self.average_image = AverageImage(self.images_list, self.table)
        self.image_loader = FolderImageLoader(self.images_list, self)
        self.table_controller = TableController(self.table)
        self.image_display_manager = ImageDisplayManager(self.widget_parameters_tab, self.widget_lines_tab)
        self.result_images_manager = ResultImagesManager(self.widget_parameters_tab, self.widget_lines_tab,
                                                         self.widget_metric_tab, self)
        self.processing_controller = ProcessingController(self, self.images_list, self.table)
        self.average_image = None
        self.data_exporter = DataExporter(self.images_list, self)

    def init_ui(self) -> None:
        """
        Finds and initializes UI components.
        """

        self.push_button_image_folder = self.findChild(QtWidgets.QPushButton, "pushButton_ImageFolder")
        self.push_button_process_images = self.findChild(QtWidgets.QPushButton, "process_lines_button")
        self.push_button_recalculate_metrics = self.findChild(QtWidgets.QPushButton, "recalculate_metrics_button")
        self.push_button_auto_threshold = self.findChild(QtWidgets.QPushButton, "auto_threshold_button")
        self.push_button_discrete_auto_threshold = self.findChild(QtWidgets.QPushButton, "discrete_auto_threshold_button")
        self.push_button_optimize_threshold = self.findChild(QtWidgets.QPushButton, "optimize_threshold_button")
        self.optimize_metric_combo = self.findChild(QtWidgets.QComboBox, "optimize_metric_combo")
        self.optimize_metric_combo.addItems(list(METRIC_ATTRIBUTE_BY_LABEL.keys()))
        self.optimize_threshold_min = self.findChild(QtWidgets.QLineEdit, "optimize_threshold_min_line_edit")
        self.optimize_threshold_max = self.findChild(QtWidgets.QLineEdit, "optimize_threshold_max_line_edit")
        self.optimize_threshold_min.setValidator(QDoubleValidator(0.0, 1.0, 4))
        self.optimize_threshold_max.setValidator(QDoubleValidator(0.0, 1.0, 4))
        self.push_button_process_images.setEnabled(False)
        self.push_button_recalculate_metrics.setEnabled(False)
        self.push_button_auto_threshold.setEnabled(False)
        self.push_button_discrete_auto_threshold.setEnabled(False)
        self.push_button_optimize_threshold.setEnabled(False)
        self.push_button_pause = self.findChild(QtWidgets.QPushButton, "pushButton_6")
        self.push_button_resume = self.findChild(QtWidgets.QPushButton, "pushButton_8")
        self.push_button_stop = self.findChild(QtWidgets.QPushButton, "pushButton_7")
        self.push_button_pause.setEnabled(False)
        self.push_button_resume.setEnabled(False)
        self.push_button_stop.setEnabled(False)
        self.table = self.findChild(QtWidgets.QTableWidget, "linesTable")
        enable_copy_to_clipboard(self.table)
        self.widget_parameters_tab = self.findChild(PlotWidget, "line_image_view_parameters")
        self.widget_lines_tab = self.findChild(PlotWidget, "line_image_view")
        self.widget_metric_tab = self.findChild(PlotWidget, "metric_plot")
        self.push_button_export_data = self.findChild(QtWidgets.QPushButton, "export_data")
        self.push_button_select_all = self.findChild(QtWidgets.QPushButton, "pushButton_selectAll")
        self.push_button_select_none = self.findChild(QtWidgets.QPushButton, "pushButton_selectNone")
        self.edge_search_range = self.findChild(QtWidgets.QRadioButton, "EdgeRange_button")
        self.edge_search_CD_fraction = self.findChild(QtWidgets.QRadioButton, "CDfraction_button")
        self.pixel_size = self.findChild(QtWidgets.QLineEdit, "pixelSize_line_edit")
        self.pixel_size.setValidator(QDoubleValidator())
        self.t_max = self.findChild(QtWidgets.QLineEdit, "t_max_line_edit")
        self.t_min = self.findChild(QtWidgets.QLineEdit, "t_min_line_edit")
        self.t_max.setValidator(QDoubleValidator())
        self.t_min.setValidator(QDoubleValidator())

        self.LineEdgePSD = self.findChild(QtWidgets.QRadioButton, "LineEdgePSD")
        self.LineWidthPSD = self.findChild(QtWidgets.QRadioButton, "LineWidthPSD")
        self.LeadingEdgePSD = self.findChild(QtWidgets.QRadioButton, "LeadingEdgePSD")
        self.TrailingEdgePSD = self.findChild(QtWidgets.QRadioButton, "TrailingEdgePSD")
        self.Histogram = self.findChild(QtWidgets.QRadioButton, "histogram")
        self.LineWidthHHCF = self.findChild(QtWidgets.QRadioButton, "LineWidthHHCF")
        self.LineEdgeHHCF = self.findChild(QtWidgets.QRadioButton, "LineEdgeHHCF")
        self.LeadingEdgeHHCF = self.findChild(QtWidgets.QRadioButton, "LeadingEdgeHHCF")
        self.TrailingEdgeHHCF = self.findChild(QtWidgets.QRadioButton, "TrailingEdgeHHCF")
        self.DisplayData = self.findChild(QtWidgets.QCheckBox,"metric_original_data")
        self.DisplayFit = self.findChild(QtWidgets.QCheckBox, "metric_model_fit")
        self.DisplayDataUnbiased = self.findChild(QtWidgets.QCheckBox,"metric_data_unbiased")
        self.DisplayFitUnbiased = self.findChild(QtWidgets.QCheckBox,"metric_model_fit_unbiased")
        self.MaxEdgeSpike = self.findChild(QtWidgets.QLineEdit,"MaxSpike")
        self.batch_mode_checkbox = self.findChild(QtWidgets.QCheckBox, "checkBox_4")

    def init_ui_for_roi(self) -> None:

        self.x1_widget = self.findChild(QtWidgets.QLineEdit, "X1")
        self.x2_widget = self.findChild(QtWidgets.QLineEdit, "X2")
        self.y1_widget = self.findChild(QtWidgets.QLineEdit, "Y1")
        self.y2_widget = self.findChild(QtWidgets.QLineEdit, "Y2")


    def setup_connections(self) -> None:
        """
        Sets up push-buttons and signal-slot connections for UI components.
        """

        self.push_button_image_folder.pressed.connect(self.prepare_image)
        self.push_button_process_images.pressed.connect(self.on_process_images_pressed)
        self.push_button_recalculate_metrics.pressed.connect(self.on_recalculate_pressed)
        self.push_button_auto_threshold.pressed.connect(self.on_auto_threshold_pressed)
        self.push_button_discrete_auto_threshold.pressed.connect(self.on_discrete_auto_threshold_pressed)
        self.push_button_optimize_threshold.pressed.connect(self.on_optimize_threshold_pressed)
        self.push_button_pause.pressed.connect(self.on_pause_pressed)
        self.push_button_resume.pressed.connect(self.on_resume_pressed)
        self.push_button_stop.pressed.connect(self.on_stop_pressed)

        #self.table.cell.connect(self.display_corresponding_images)
        self.table.itemSelectionChanged.connect(self.display_corresponding_images)
        self.LineEdgePSD.clicked.connect(self.display_corresponding_images)
        self.LineWidthPSD.clicked.connect(self.display_corresponding_images)
        self.LeadingEdgePSD.clicked.connect(self.display_corresponding_images)
        self.TrailingEdgePSD.clicked.connect(self.display_corresponding_images)
        self.Histogram.clicked.connect(self.display_corresponding_images)
        self.LineWidthHHCF.clicked.connect(self.display_corresponding_images)
        self.LineEdgeHHCF.clicked.connect(self.display_corresponding_images)
        self.LeadingEdgeHHCF.clicked.connect(self.display_corresponding_images)
        self.TrailingEdgeHHCF.clicked.connect(self.display_corresponding_images)
        self.edge_search_CD_fraction.clicked.connect(self.switch_edge_search_method_range2CD)
        self.edge_search_range.clicked.connect(self.switch_edge_search_method_CD2range)
        self.pixel_size.textEdited.connect(self.store_pixel_size)

        self.table.itemChanged.connect(self.check_selection)

        self.push_button_export_data.pressed.connect(self.data_exporter.export_data)

        self.push_button_select_all.pressed.connect(self.select_all_images)
        self.push_button_select_none.pressed.connect(self.unselect_all_images)

        self.table_controller.error_signal.connect(self.show_error_message)
        self.image_display_manager.error_signal.connect(self.show_error_message)

    def store_pixel_size(self) -> None:
        print('Update the current image Pixel size')
        # print("f{self.pixel_size.text + 10}")
        # self.images_list.images_list[self.images_list.active_image].pixel_size = self.pixel_size.text()

    def switch_edge_search_method_CD2range(self):
        """
        Sets the edge search method to "range"
        """
        self.edge_search_CD_fraction.setChecked(False)
        self.edge_search_range.setChecked(True)

    def switch_edge_search_method_range2CD(self):
        """
        Sets the edge search method to "CD fraction"
        """
        self.edge_search_CD_fraction.setChecked(True)
        self.edge_search_range.setChecked(False)


    def prepare_image(self) -> None:
        """
        Loads images from a folder and updates the UI with loaded images.

        Only the files directly inside the selected folder are loaded - subfolders
        are never scanned here. In batch mode, each subfolder is instead discovered
        and processed independently later, in process_folder_batch().
        """

        self.clean_tab()
        self.image_loader.load_images_from_folder(recursive=False)
        for image in self.images_list.images_list:
            self.image_display_manager.display_image_on_parameters_tab(image)
            self.image_display_manager.set_roi(self.x1_widget, self.x2_widget, self.y1_widget, self.y2_widget)
            self.image_display_manager.display_image_on_lines_tab(image)
        self.table_controller.update_with_image(self.images_list)
        self.push_button_discrete_auto_threshold.setEnabled(bool(self.images_list.images_list))

        if self.batch_mode_checkbox.isChecked():
            subfolders = self.image_loader.get_image_subfolders(self.image_loader.folder_path)
            if subfolders:
                self.push_button_process_images.setEnabled(True)
                self.status_label.setText(f"Batch mode: {len(subfolders)} folder(s) with images found.")
            else:
                self.show_error_message(f"No images found under {self.image_loader.folder_path}")
        elif self.images_list.images_list:
            self.push_button_process_images.setEnabled(True)
        else:
            self.show_error_message(
                f"No images found directly in {self.image_loader.folder_path}. "
                "Enable batch mode to include subfolders."
            )

    def _set_processing_controls_running(self) -> None:
        """
        Puts the UI into "a process is running" state: disables all five processing-trigger
        buttons (Start Processing, Recalculate, Auto Threshold, Discrete Auto Threshold,
        Optimize Threshold) so a paused run can't be re-entered through another trigger,
        enables Stop and Pause, disables Resume, and clears any stale pause/stop flags left
        over from a previous run.
        """

        self.processing_controller.paused = False
        self.processing_controller.stop_requested = False
        self.push_button_process_images.setEnabled(False)
        self.push_button_recalculate_metrics.setEnabled(False)
        self.push_button_auto_threshold.setEnabled(False)
        self.push_button_discrete_auto_threshold.setEnabled(False)
        self.push_button_optimize_threshold.setEnabled(False)
        self.push_button_pause.setEnabled(True)
        self.push_button_resume.setEnabled(False)
        self.push_button_stop.setEnabled(True)

    def _set_processing_controls_idle(self) -> None:
        """
        Restores the UI to its idle state after a process finishes, errors out, or is
        stopped: re-enables the five processing-trigger buttons and disables
        Pause/Resume/Stop.
        """

        self.processing_controller.paused = False
        self.processing_controller.stop_requested = False
        self.push_button_process_images.setEnabled(True)
        self.push_button_recalculate_metrics.setEnabled(True)
        self.push_button_auto_threshold.setEnabled(True)
        self.push_button_discrete_auto_threshold.setEnabled(True)
        self.push_button_optimize_threshold.setEnabled(True)
        self.push_button_pause.setEnabled(False)
        self.push_button_resume.setEnabled(False)
        self.push_button_stop.setEnabled(False)
        self.status_label.setText('Ready')

    def on_pause_pressed(self) -> None:
        """
        Handles the "Pause" button: pauses the currently running processing loop at its
        next per-image checkpoint.
        """

        self.processing_controller.paused = True
        self.push_button_pause.setEnabled(False)
        self.push_button_resume.setEnabled(True)

    def on_resume_pressed(self) -> None:
        """
        Handles the "Resume" button: resumes a paused processing loop.
        """

        self.processing_controller.paused = False
        self.push_button_resume.setEnabled(False)
        self.push_button_pause.setEnabled(True)

    def on_stop_pressed(self) -> None:
        """
        Handles the "Stop" button: requests the currently running processing loop to stop at
        its next per-image checkpoint. Works even if the loop is currently paused.
        """

        self.processing_controller.stop_requested = True
        self.push_button_pause.setEnabled(False)
        self.push_button_resume.setEnabled(False)
        self.push_button_stop.setEnabled(False)

    def on_process_images_pressed(self) -> None:
        """
        Handles the "Process Images" button: runs batch mode across subfolders
        if the batch mode checkbox is ticked, otherwise processes the currently
        loaded images as usual.
        """

        self._set_processing_controls_running()
        if self.batch_mode_checkbox.isChecked():
            self.process_folder_batch(auto_threshold=False)
        else:
            self.process_image(recalculate_metrics=False)
        self._set_processing_controls_idle()

    def on_recalculate_pressed(self) -> None:
        """
        Handles the "Recalculate" button: recomputes post-processing/multi-taper/metrics for
        already-processed selected images without re-running edge detection.
        """

        self._set_processing_controls_running()
        self.process_image(recalculate_metrics=True)
        self._set_processing_controls_idle()

    def on_auto_threshold_pressed(self) -> None:
        """
        Handles the "Auto Threshold" button: runs batch mode across subfolders
        if the batch mode checkbox is ticked, otherwise auto-calibrates the
        threshold for the currently loaded images as usual.
        """

        self._set_processing_controls_running()
        if self.batch_mode_checkbox.isChecked():
            self.process_folder_batch(auto_threshold=True)
        else:
            self.auto_threshold()
        self._set_processing_controls_idle()

    def process_folder_batch(self, auto_threshold: bool) -> None:
        """
        Recursively sweeps every subfolder (of the folder selected via "Select
        images folder") that directly contains images, treating each one as an
        independent image set: loads just that subfolder's images, processes them
        (or auto-calibrates the threshold) exactly as the single-folder workflow
        does, and exports the results to an xlsx file in that same subfolder -
        named "<subfolder>_threshold_<value>.xlsx" or "<subfolder>_auto_threshold.xlsx",
        matching the naming used for manual single-folder exports.

        Args:
            auto_threshold (bool): If True, calibrates the threshold per subfolder
                (like the "Auto Threshold" button). If False, processes at the
                threshold currently set in the threshold field (like "Process Images").
        """

        root_folder = self.image_loader.folder_path
        if not root_folder:
            self.show_error_message("Select an image folder before running batch mode.")
            return

        subfolders = self.image_loader.get_image_subfolders(root_folder)
        if not subfolders:
            self.show_error_message(f"No images found under {root_folder}")
            return

        for subfolder in subfolders:
            self.status_label.setText(f"Batch: {os.path.basename(subfolder)}")
            if self.processing_controller.checkpoint():
                break

            self.clean_tab()
            self.image_loader.load_images_from_path(subfolder, recursive=False)
            self.table_controller.update_with_image(self.images_list)
            if not self.images_list.images_list:
                continue

            if auto_threshold:
                self.auto_threshold()
                suffix = "auto_threshold"
            else:
                self.process_image(recalculate_metrics=False)
                suffix = f"threshold_{self.threshold_line_edit.text()}"

            folder_name = os.path.basename(os.path.normpath(subfolder))
            output_path = os.path.join(subfolder, f"{folder_name}_{suffix}.xlsx")
            self.data_exporter.export_data_to_file(output_path)

            if self.processing_controller.stop_requested:
                break

        self.status_label.setText('Ready')

    def process_image(self, recalculate_metrics=False) -> None:
        """
        Processes selected images and updates the UI with results.
        """

        self.processing_controller.get_number_selected_images()
        self.processing_controller.set_up_progress_bar()

        number_processed_images = 0

        for row in range(len(self.images_list.images_list) - 1):
            if self.table.item(row, 0).checkState() != Qt.CheckState.Checked:
                [self.table.setItem(row, column, QTableWidgetItem("")) for column in range(3, self.table.columnCount())]
                self.table.setItem(row, 1, QTableWidgetItem("No"))

        for image in self.images_list.images_list:
            if self.table.item(image.id, 0).checkState() == Qt.CheckState.Checked:

                if recalculate_metrics:
                    if image.processed:
                        self.processing_controller.recalculate_metrics(image)
                    else:
                        self.table.item(image.id, 0).setCheckState(Qt.CheckState.Unchecked)
                        self.processing_controller.number_selected_images -= 1
                        self.processing_controller.set_up_progress_bar()

                else:
                    self.processing_controller.process_image(image)

                if image.processed:
                    self.table_controller.update_with_processed_image(image)
                    number_processed_images += 1
                    self.processing_controller.update_progress_bar(number_processed_images)
                    self.table_controller.mark_image_as_processed(image.id)
                    self.result_images_manager.display_profiles_on_lines_tab(image)
                    self.result_images_manager.display_profiles_on_parameters_tab(image)
                    self.result_images_manager.display_plot_on_metric_tab(image)
                    if self.processing_controller.checkpoint():
                        break

        self.average_image = AverageImage(self.images_list, self.table)
        self.average_image.prepare_average_image(
            use_multi_taper=self.radioButton_26.isChecked(),
            taper_function=self.comboBox_2.currentText(),
            number_of_tapers=int(self.lineEdit_16.text()),
        )
        self.table_controller.add_average_image(self.average_image)
        self.result_images_manager.display_plot_on_metric_tab(self.average_image.image)
        QtWidgets.QApplication.processEvents()
        self.status_label.setText('Ready')

    def on_discrete_auto_threshold_pressed(self) -> None:
        """
        Handles the "Discrete Auto Threshold" button: computes a single target CD (half the
        average pitch across selected images), then independently calibrates each selected
        image's own threshold so its CD matches that shared target.
        """

        self._set_processing_controls_running()

        if self.processing_controller.has_unprocessed_selected_images():
            self.threshold_line_edit.setText("0.5")
            self.process_image(recalculate_metrics=False)
            if self.processing_controller.stop_requested:
                self._set_processing_controls_idle()
                return

        try:
            target_cd, candidate_images = self.processing_controller.compute_target_cd()
        except RuntimeError as e:
            self.show_error_message(str(e))
            self._set_processing_controls_idle()
            return

        self.processing_controller.number_selected_images = len(candidate_images)
        self.processing_controller.set_up_progress_bar()

        for number_processed_images, image in enumerate(candidate_images, start=1):
            self.processing_controller.calibrate_threshold_for_image(image, target_cd)

            self.table_controller.update_with_processed_image(image)
            self.processing_controller.update_progress_bar(number_processed_images)
            self.result_images_manager.display_profiles_on_lines_tab(image)
            self.result_images_manager.display_profiles_on_parameters_tab(image)
            self.result_images_manager.display_plot_on_metric_tab(image)
            if self.processing_controller.checkpoint():
                break

        self.average_image = AverageImage(self.images_list, self.table)
        self.average_image.prepare_average_image(
            use_multi_taper=self.radioButton_26.isChecked(),
            taper_function=self.comboBox_2.currentText(),
            number_of_tapers=int(self.lineEdit_16.text()),
        )
        self.table_controller.add_average_image(self.average_image)
        self.result_images_manager.display_plot_on_metric_tab(self.average_image.image)
        QtWidgets.QApplication.processEvents()

        self._set_processing_controls_idle()

    def on_optimize_threshold_pressed(self) -> None:
        """
        Handles the "Optimize Threshold" button: for each selected, already-processed image,
        finds (independently) the threshold value that minimizes the metric chosen in the
        combo box, and refreshes the table/plots with the result.
        """

        metric_attribute = METRIC_ATTRIBUTE_BY_LABEL[self.optimize_metric_combo.currentText()]

        try:
            threshold_min = float(self.optimize_threshold_min.text())
            threshold_max = float(self.optimize_threshold_max.text())
        except ValueError:
            self.show_error_message("Threshold min/max must be valid numbers.")
            return
        if not (0.0 <= threshold_min < threshold_max <= 1.0):
            self.show_error_message("Threshold min must be less than max, both between 0 and 1.")
            return

        self._set_processing_controls_running()

        candidate_images = self.processing_controller.get_selected_processed_images()
        self.processing_controller.number_selected_images = len(candidate_images)
        self.processing_controller.set_up_progress_bar()

        for number_processed_images, image in enumerate(candidate_images, start=1):
            self.processing_controller.optimize_threshold_for_image(
                image, metric_attribute, bounds=(threshold_min, threshold_max))

            self.table_controller.update_with_processed_image(image)
            self.processing_controller.update_progress_bar(number_processed_images)
            self.result_images_manager.display_profiles_on_lines_tab(image)
            self.result_images_manager.display_profiles_on_parameters_tab(image)
            self.result_images_manager.display_plot_on_metric_tab(image)
            if self.processing_controller.checkpoint():
                break

        self.average_image = AverageImage(self.images_list, self.table)
        self.average_image.prepare_average_image(
            use_multi_taper=self.radioButton_26.isChecked(),
            taper_function=self.comboBox_2.currentText(),
            number_of_tapers=int(self.lineEdit_16.text()),
        )
        self.table_controller.add_average_image(self.average_image)
        self.result_images_manager.display_plot_on_metric_tab(self.average_image.image)
        QtWidgets.QApplication.processEvents()

        self._set_processing_controls_idle()

    def auto_threshold(self) -> None:
        """
        Calibrates the threshold automatically: processes all selected images with a threshold
        of 0.5, finds the image whose average CD is closest to half the average pitch, adjusts
        the threshold so that image's CD matches that target, then reprocesses all selected
        images with the calibrated threshold.
        """

        self.threshold_line_edit.setText("0.5")
        self.process_image(recalculate_metrics=False)
        if self.processing_controller.stop_requested:
            return

        try:
            self.processing_controller.auto_threshold()
        except RuntimeError as e:
            self.show_error_message(str(e))
            return

        self.process_image(recalculate_metrics=False)

    def display_corresponding_images(self) -> None:
        """
        Displays images and metrics corresponding to the selected table row.
        """
        row = self.table.currentRow()
        if row == -1:
            print("No image selected")
        elif row <= len(self.images_list.images_list) - 1:
            image = self.images_list.images_list[row]
            self.pixel_size.setText(f"{image.pixel_size}")

            if image.processed:

                if self.table.item(row, 0).checkState() == Qt.CheckState.Checked:
                    self.image_display_manager.display_image_on_lines_tab(image)
                    self.image_display_manager.display_image_on_parameters_tab(image)
                    self.result_images_manager.display_profiles_on_lines_tab(image)
                    self.result_images_manager.display_profiles_on_parameters_tab(image)
                    self.result_images_manager.display_plot_on_metric_tab(image)
                else:
                    self.widget_parameters_tab.clear()
                    self.widget_lines_tab.clear()
                    self.widget_metric_tab.clear()

            else:
                self.image_display_manager.display_image_on_lines_tab(image)
                self.image_display_manager.display_image_on_parameters_tab(image)
                self.image_display_manager.set_roi(self.x1_widget, self.x2_widget, self.y1_widget, self.y2_widget)
                self.widget_metric_tab.clear()

        else:
            average_image = AverageImage(self.images_list, self.table)
            average_image.prepare_average_image(
                use_multi_taper=self.radioButton_26.isChecked(),
                taper_function=self.comboBox_2.currentText(),
                number_of_tapers=int(self.lineEdit_16.text()),
            )
            self.widget_parameters_tab.clear()
            self.widget_lines_tab.clear()
            if hasattr(average_image,"image"):
                self.result_images_manager.display_plot_on_metric_tab(average_image.image)

    def check_selection(self):
        """
        Check if any image is selected. If not, disable the process button.
        """

        if self.push_button_stop.isEnabled():
            # A process is currently running/paused (Stop is only enabled then) - table
            # updates fired from within that run must not re-enable the trigger buttons.
            return

        any_selected = False
        for image in self.images_list.images_list:
            if self.table.item(image.id, 0).checkState() == Qt.CheckState.Checked:
                any_selected = True
                break
        self.push_button_process_images.setEnabled(any_selected)

    def select_all_images(self):
        for image in self.images_list.images_list:
            if self.table.item(image.id, 0).checkState() == Qt.CheckState.Unchecked:
                self.table.item(image.id, 0).setCheckState(Qt.CheckState.Checked)
                image.selected = True

    def unselect_all_images(self):
        for image in self.images_list.images_list:
            if self.table.item(image.id, 0).checkState() == Qt.CheckState.Checked:
                self.table.item(image.id, 0).setCheckState(Qt.CheckState.Unchecked)
                image.selected = False

    def show_error_message(self, message: str) -> None:
        """
        Displays an error message in a message box.
        """

        error_dialog = QMessageBox()
        error_dialog.setIcon(QMessageBox.Icon.Critical)
        error_dialog.setText(message)
        error_dialog.setWindowTitle("Error")
        error_dialog.exec()

    def clean_tab(self) -> None:
        """
        Clears the images list and table contents.
        """

        self.images_list.images_list = []
        self.table.clearContents()
        self.widget_lines_tab.clear()
        self.widget_parameters_tab.clear()
        self.widget_metric_tab.clear()
        self.processing_controller.update_progress_bar(0)
        self.push_button_recalculate_metrics.setEnabled(False)





