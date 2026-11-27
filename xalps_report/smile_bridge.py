"""
Bridge between the X-ALPS report companion and SMILE.

SMILE is driven through its own MainWindow, so the operator sets the analysis
parameters with SMILE's normal controls (ROI, threshold, edge fit, PSD model, ...) and
the images are processed by exactly the same pipeline as in the SMILE application.

Each exposed field (one pitch + dose, possibly several SEM images) is loaded into SMILE
and processed as its own image set, so SMILE's "average" result for that set combines
the edges of all images of the field, i.e. it is the per-field measurement.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from PyQt6 import QtWidgets
from PyQt6.QtCore import pyqtSignal

from app.controllers.main_window_controller import MainWindow
from app.models.image_container import Image
from app.processors.parameters_collector import gather_parameters

from xalps_report.naming import FieldGroup, ImageInfo
from xalps_report.snapshots import render_snapshot


@dataclass(frozen=True)
class Metric:
    key: str           # SMILE Image attribute
    label: str
    unit: str = 'nm'
    decimals: int = 2


# Every metric collected from SMILE, in report order. Roughness values are 3 sigma.
METRICS: tuple[Metric, ...] = (
    Metric('number_of_lines', 'Lines', '', 0),
    Metric('pitch_estimate', 'Pitch'),
    Metric('critical_dimension_estimate', 'CD'),
    Metric('critical_dimension_std_estimate', 'CD std'),
    Metric('unbiased_LWR_fit', 'LWR unbiased fit'),
    Metric('unbiased_LWR', 'LWR unbiased'),
    Metric('biased_LWR', 'LWR biased'),
    Metric('standard_LWR', 'LWR standard'),
    Metric('unbiased_LER_fit', 'LER unbiased fit'),
    Metric('unbiased_LER', 'LER unbiased'),
    Metric('biased_LER', 'LER biased'),
    Metric('standard_LER', 'LER standard'),
    Metric('unbiased_LER_Leading_fit', 'Leading LER unbiased fit'),
    Metric('standard_LER_Leading', 'Leading LER standard'),
    Metric('unbiased_LER_Trailing_fit', 'Trailing LER unbiased fit'),
    Metric('standard_LER_Trailing', 'Trailing LER standard'),
)
METRICS_BY_KEY = {metric.key: metric for metric in METRICS}
DEFAULT_REPORT_METRICS = ('number_of_lines', 'pitch_estimate', 'critical_dimension_estimate',
                          'critical_dimension_std_estimate', 'unbiased_LWR_fit', 'unbiased_LWR',
                          'unbiased_LER_fit', 'unbiased_LER')


@dataclass
class ImageResult:
    info: ImageInfo
    processed: bool = False
    metrics: dict[str, float | None] = field(default_factory=dict)
    pixel_size: float | None = None
    snapshot_path: str | None = None
    errors: list[str] = field(default_factory=list)


@dataclass
class FieldResult:
    group: FieldGroup
    images: list[ImageResult] = field(default_factory=list)
    average: dict[str, float | None] = field(default_factory=dict)
    note: str = ''          # caveat about the field average, if any

    @property
    def processed_images(self) -> list[ImageResult]:
        return [image for image in self.images if image.processed]


@dataclass
class PitchResult:
    pitch: int
    fields: list[FieldResult] = field(default_factory=list)
    parameters: dict[str, object] = field(default_factory=dict)

    @property
    def images(self) -> list[ImageResult]:
        return [image for field_result in self.fields for image in field_result.images]


@dataclass
class RunResult:
    pitches: list[PitchResult] = field(default_factory=list)
    cancelled: bool = False


# ---------------------------------------------------------------------------------------
# Parameter snapshots
# ---------------------------------------------------------------------------------------

# Widgets that are not analysis parameters, or that the companion controls itself
_EXCLUDED_WIDGETS = {
    'pixelSize_line_edit',   # always read from each image's header
    'checkBox_4',            # SMILE batch mode: the companion does its own batching
}

ParameterSnapshot = dict[str, object]


class XalpsSmileWindow(MainWindow):
    """
    SMILE's main window with an extra toolbar for the X-ALPS companion: the operator
    tunes the parameters on the loaded images, then saves them for one pitch or for all.
    While the companion runs an analysis, SMILE's error dialogs are collected instead of
    being shown one by one.
    """

    parameters_saved = pyqtSignal(object, object)  # (pitch or None for all pitches, snapshot)

    def __init__(self):
        super().__init__()
        self.setWindowTitle('SMILE — X-ALPS analysis parameters')
        self._collected_errors: list[str] | None = None
        self._editing_pitch: int | None = None
        self._build_xalps_toolbar()

    # --- toolbar -------------------------------------------------------------------------

    def _build_xalps_toolbar(self) -> None:
        toolbar = QtWidgets.QToolBar('X-ALPS report', self)
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        self._toolbar_label = QtWidgets.QLabel()
        self._toolbar_label.setContentsMargins(6, 0, 12, 0)
        toolbar.addWidget(self._toolbar_label)
        self._save_pitch_action = toolbar.addAction('Use for this pitch',
                                                    lambda: self._emit_parameters(self._editing_pitch))
        toolbar.addAction('Use for all pitches', lambda: self._emit_parameters(None))
        toolbar.addSeparator()
        toolbar.addAction('Close', self.hide)

    def _emit_parameters(self, pitch: int | None) -> None:
        self.parameters_saved.emit(pitch, self.snapshot_parameters())
        target = f'pitch {pitch} nm' if pitch is not None else 'all pitches'
        self.status_label.setText(f'Parameters saved for {target}')

    def edit_parameters_for(self, pitch: int, images: list[ImageInfo], snapshot: ParameterSnapshot | None) -> None:
        """
        Loads the given images and parameters into SMILE and shows the window, so the
        operator can tune the parameters for that pitch.
        """

        self._editing_pitch = pitch
        self._toolbar_label.setText(f'<b>X-ALPS</b> — editing parameters for pitch <b>{pitch} nm</b> '
                                    f'({len(images)} image(s) loaded)')
        self._save_pitch_action.setText(f'Use for pitch {pitch} nm')
        if snapshot:
            self.restore_parameters(snapshot)
        self.load_files(images)
        self.show()
        self.raise_()
        self.activateWindow()

    # --- errors --------------------------------------------------------------------------

    def show_error_message(self, message: str) -> None:
        if self._collected_errors is not None:
            self._collected_errors.append(message)
        else:
            super().show_error_message(message)

    def take_errors(self) -> list[str]:
        errors, self._collected_errors = self._collected_errors or [], []
        return errors

    # --- loading -------------------------------------------------------------------------

    def load_files(self, images: list[ImageInfo]) -> None:
        """
        Loads exactly the given files into SMILE (all selected), the same way SMILE's
        folder loader does, without its folder dialog.
        """

        self.clean_tab()
        self.batch_mode_checkbox.setChecked(False)
        for info in images:
            image = Image(len(self.images_list.images_list), info.folder, info.file_name)
            try:
                image.load_image()
                gather_parameters(self, image)
            except Exception as e:  # unreadable file: report it and keep going
                self.show_error_message(f'Could not load {info.file_name}: {e}')
                continue
            self.images_list.add_image_to_list(image)
            self.pixel_size.setText(f'{image.pixel_size}')

        self.table_controller.update_with_image(self.images_list)
        if self.images_list.images_list:
            first = self.images_list.images_list[0]
            self.image_display_manager.display_image_on_parameters_tab(first)
            self.image_display_manager.set_roi(self.x1_widget, self.x2_widget, self.y1_widget, self.y2_widget)
            self._sync_roi_with_fields()
            self.image_display_manager.display_image_on_lines_tab(first)
        has_images = bool(self.images_list.images_list)
        self.push_button_process_images.setEnabled(has_images)
        self.push_button_auto_threshold.setEnabled(has_images)
        self.push_button_discrete_auto_threshold.setEnabled(has_images)

    def _sync_roi_with_fields(self) -> None:
        """Places SMILE's ROI rectangle at the X1/X2/Y1/Y2 currently in the fields."""

        roi = self.image_display_manager.roi
        try:
            x1, x2 = float(self.x1_widget.text()), float(self.x2_widget.text())
            y1, y2 = float(self.y1_widget.text()), float(self.y2_widget.text())
        except ValueError:
            return
        if roi is not None and x2 > x1 and y2 > y1:
            roi.setPos((x1, y1), finish=False)
            roi.setSize((x2 - x1, y2 - y1), finish=False)

    # --- parameters ----------------------------------------------------------------------

    def _parameter_widgets(self):
        for widget_type in (QtWidgets.QLineEdit, QtWidgets.QCheckBox, QtWidgets.QRadioButton,
                            QtWidgets.QComboBox, QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox):
            for widget in self.findChildren(widget_type):
                name = widget.objectName()
                if name and not name.startswith('qt_') and name not in _EXCLUDED_WIDGETS:
                    yield name, widget

    def snapshot_parameters(self) -> ParameterSnapshot:
        """Captures the state of every SMILE parameter widget, keyed by object name."""

        snapshot: ParameterSnapshot = {}
        for name, widget in self._parameter_widgets():
            if isinstance(widget, QtWidgets.QComboBox):
                snapshot[name] = widget.currentText()
            elif isinstance(widget, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
                snapshot[name] = widget.value()
            elif isinstance(widget, QtWidgets.QLineEdit):
                snapshot[name] = widget.text()
            else:
                snapshot[name] = widget.isChecked()
        return snapshot

    def restore_parameters(self, snapshot: ParameterSnapshot) -> None:
        """Restores a snapshot taken by snapshot_parameters (unknown keys are ignored)."""

        for name, widget in self._parameter_widgets():
            if name not in snapshot:
                continue
            value = snapshot[name]
            if isinstance(widget, QtWidgets.QComboBox):
                index = widget.findText(str(value))
                if index >= 0:
                    widget.setCurrentIndex(index)
            elif isinstance(widget, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
                widget.setValue(value)
            elif isinstance(widget, QtWidgets.QLineEdit):
                widget.setText(str(value))
            elif isinstance(widget, QtWidgets.QRadioButton):
                # Radio buttons are exclusive: checking the selected one unchecks the rest
                if value:
                    widget.setChecked(True)
            else:
                widget.setChecked(bool(value))
        self._sync_roi_with_fields()

    def describe_processing_options(self) -> dict[str, object]:
        """Processing options that are not part of SMILE's per-image parameters dict."""

        multi_taper = self.radioButton_26.isChecked()
        options = {
            'Edge distortion correction': self.edge_distortion_correction.isChecked(),
            'Multi-taper PSD': multi_taper,
        }
        if multi_taper:
            options['Taper function'] = self.comboBox_2.currentText()
            options['Number of tapers'] = self.lineEdit_16.text()
        return options


def save_parameter_preset(path: str, default: ParameterSnapshot | None,
                          per_pitch: dict[int, ParameterSnapshot]) -> None:
    with open(path, 'w') as f:
        json.dump({'default': default, 'per_pitch': {str(k): v for k, v in per_pitch.items()}}, f, indent=2)


def load_parameter_preset(path: str) -> tuple[ParameterSnapshot | None, dict[int, ParameterSnapshot]]:
    with open(path) as f:
        data = json.load(f)
    return data.get('default'), {int(k): v for k, v in data.get('per_pitch', {}).items()}


# ---------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------

def run_analysis(window: XalpsSmileWindow,
                 plan: dict[int, list[FieldGroup]],
                 parameters_by_pitch: dict[int, ParameterSnapshot | None],
                 snapshot_folder: str,
                 overlay_edges: bool = True,
                 progress: Callable[[int, str], None] | None = None,
                 should_stop: Callable[[], bool] = lambda: False) -> RunResult:
    """
    Processes every field of plan with SMILE, one field at a time.

    Args:
        window: The SMILE window to drive (it does not need to be visible).
        plan: pitch -> fields to analyse (each field holding only the selected images).
        parameters_by_pitch: SMILE parameter snapshot to use for each pitch (None keeps the
            window's current parameters).
        snapshot_folder: Folder where PNG snapshots are written.
        overlay_edges: Draw the detected edges on the snapshots.
        progress: Called as progress(images_done, description) before each field and at the end.
        should_stop: Polled between fields; True stops the run (results so far are kept).

    Returns:
        The collected results; cancelled is True if the run was stopped early.
    """

    os.makedirs(snapshot_folder, exist_ok=True)
    result = RunResult()
    images_done = 0
    window._collected_errors = []
    try:
        for pitch, fields in plan.items():
            snapshot = parameters_by_pitch.get(pitch)
            if snapshot:
                window.restore_parameters(snapshot)
            pitch_result = PitchResult(pitch=pitch)
            result.pitches.append(pitch_result)

            for group in fields:
                if should_stop():
                    result.cancelled = True
                    return result
                if progress:
                    progress(images_done, f'Pitch {pitch} nm — field {group.label} ({len(group.images)} image(s))')
                field_result = _process_field(window, group, snapshot_folder, overlay_edges)
                pitch_result.fields.append(field_result)
                if not pitch_result.parameters:
                    pitch_result.parameters = _describe_parameters(window)
                images_done += len(group.images)

            if not pitch_result.parameters:
                pitch_result.parameters = _describe_parameters(window)
        result.cancelled = should_stop()
        if progress:
            progress(images_done, 'Done')
        return result
    finally:
        window._collected_errors = None


def _process_field(window: XalpsSmileWindow, group: FieldGroup, snapshot_folder: str,
                   overlay_edges: bool) -> FieldResult:
    field_result = FieldResult(group=group)
    window.load_files(group.images)
    load_errors = window.take_errors()
    loaded = {image.file_name: image for image in window.images_list.images_list}

    if loaded:
        window._set_processing_controls_running()
        try:
            window.process_image(recalculate_metrics=False)
        except Exception as e:  # SMILE fails to build the average when no image was processed
            window.show_error_message(f'{e}')
        finally:
            window._set_processing_controls_idle()
    processing_errors = window.take_errors()

    for info in group.images:
        image = loaded.get(info.file_name)
        image_result = ImageResult(info=info)
        field_result.images.append(image_result)
        if image is None:
            image_result.errors = [e for e in load_errors if info.file_name in e] or ['Could not be loaded']
            continue
        image_result.processed = bool(image.processed)
        image_result.pixel_size = _as_float(image.pixel_size)
        if image.processed:
            image_result.metrics = _collect_metrics(image)
        else:
            image_result.errors = processing_errors or ['Not processed']
        snapshot_path = os.path.join(snapshot_folder, os.path.splitext(info.file_name)[0] + '.png')
        try:
            render_snapshot(image, snapshot_path, overlay_edges=overlay_edges)
            image_result.snapshot_path = snapshot_path
        except Exception as e:
            image_result.errors.append(f'Snapshot failed: {e}')

    processed = [image for image in loaded.values() if image.processed]
    average = getattr(window.average_image, 'image', None)
    if processed and average is not None and average.processed:
        field_result.average = _collect_metrics(average)
        if len(processed) > 1:
            expected_lines = sum(image.number_of_lines or 0 for image in processed)
            if average.number_of_lines != expected_lines:
                field_result.note = ('Images have different profile lengths: SMILE could not combine them, '
                                     'the field values are those of the first image only.')
        if len(processed) < len(group.images):
            field_result.note = (field_result.note + ' ' if field_result.note else '') + \
                f'Field values from {len(processed)} of {len(group.images)} images.'
    return field_result


def _collect_metrics(image: Image) -> dict[str, float | None]:
    return {metric.key: _as_float(getattr(image, metric.key, None)) for metric in METRICS}


def _as_float(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(value) else value


def _describe_parameters(window: XalpsSmileWindow) -> dict[str, object]:
    """SMILE's parameters of the last processed image, plus the global processing options."""

    parameters: dict[str, object] = {}
    for image in window.images_list.images_list:
        if image.parameters:
            parameters = {key: (value.item() if isinstance(value, np.generic) else value)
                          for key, value in image.parameters.items() if key != 'PixelSize'}
            break
    parameters.update(window.describe_processing_options())
    return parameters
