"""
The X-ALPS report companion window: choose a folder of X-ALPS SEM images, pick the
images to analyse (grouped by pitch and field), set the SMILE analysis parameters per
pitch in SMILE itself, then run the analysis and write the report.
"""
from __future__ import annotations

import datetime as _dt
import os

import numpy as np
from PIL import Image as PILImage
from PyQt6 import QtWidgets
from PyQt6.QtCore import QSettings, Qt, QUrl
from PyQt6.QtGui import QDesktopServices, QImage, QPixmap

from xalps_report.dose_table import DEFAULT_TOOL_FACTOR, DoseTable, find_dose_tables, read_dose_table
from xalps_report.naming import ImageInfo, group_by_pitch, scan_folder
from xalps_report.report_writer import ReportInfo, write_report
from xalps_report.sem_metadata import summarize_acquisition
from xalps_report.smile_bridge import (DEFAULT_REPORT_METRICS, METRICS, ParameterSnapshot, XalpsSmileWindow,
                                       load_parameter_preset, run_analysis, save_parameter_preset)

_ROLE_INFO = Qt.ItemDataRole.UserRole          # ImageInfo on image items
_ROLE_PITCH = Qt.ItemDataRole.UserRole + 1     # pitch on every item
_ROLE_GROUP = Qt.ItemDataRole.UserRole + 2     # FieldGroup on field items
_COLUMN_NAME, _COLUMN_COUNT, _COLUMN_PARAMETERS = range(3)


class CompanionWindow(QtWidgets.QMainWindow):

    def __init__(self, folder: str | None = None):
        super().__init__()
        self.setWindowTitle('SMILE — X-ALPS report')
        self.resize(1150, 760)
        self.settings = QSettings('PSI', 'SMILE3-XALPS')
        self.images: list[ImageInfo] = []
        self.default_parameters: ParameterSnapshot | None = None
        self.pitch_parameters: dict[int, ParameterSnapshot] = {}
        self._smile: XalpsSmileWindow | None = None
        self._cancelled = False
        self.dose_table: DoseTable | None = None
        self._dose_candidates: list[str] = []

        self._build_ui()
        self._restore_settings()
        if folder:
            self.load_folder(folder)

    # --- UI --------------------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)

        folder_row = QtWidgets.QHBoxLayout()
        folder_row.addWidget(QtWidgets.QLabel('SEM image folder:'))
        self.folder_edit = QtWidgets.QLineEdit()
        self.folder_edit.setReadOnly(True)
        folder_row.addWidget(self.folder_edit, 1)
        browse = QtWidgets.QPushButton('Browse…')
        browse.clicked.connect(self.choose_folder)
        folder_row.addWidget(browse)
        layout.addLayout(folder_row)

        splitter = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, 1)

        # Left: image tree + selection helpers
        left = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(['Pitch / field / image', 'Selected', 'Parameters'])
        self.tree.setColumnWidth(_COLUMN_NAME, 250)
        self.tree.setColumnWidth(_COLUMN_COUNT, 70)
        self.tree.itemChanged.connect(self._on_item_changed)
        self.tree.currentItemChanged.connect(self._on_current_item_changed)
        left_layout.addWidget(self.tree, 1)
        selection_row = QtWidgets.QHBoxLayout()
        for text, state in (('Select all', True), ('Select none', False)):
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(lambda _=False, s=state: self._set_all_checked(s))
            selection_row.addWidget(button)
        first_only = QtWidgets.QPushButton('Only image #1 of each field')
        first_only.clicked.connect(self._select_first_images_only)
        selection_row.addWidget(first_only)
        left_layout.addLayout(selection_row)
        self.unrecognized_label = QtWidgets.QLabel()
        self.unrecognized_label.setWordWrap(True)
        self.unrecognized_label.setStyleSheet('color: #9a5b00')
        left_layout.addWidget(self.unrecognized_label)
        splitter.addWidget(left)

        # Middle: preview
        preview_box = QtWidgets.QGroupBox('Preview')
        preview_layout = QtWidgets.QVBoxLayout(preview_box)
        self.preview_label = QtWidgets.QLabel('Select an image')
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(320, 240)
        self.preview_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                         QtWidgets.QSizePolicy.Policy.Ignored)
        preview_layout.addWidget(self.preview_label, 1)
        self.preview_info = QtWidgets.QLabel()
        self.preview_info.setWordWrap(True)
        self.preview_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        preview_layout.addWidget(self.preview_info)
        splitter.addWidget(preview_box)

        # Right: parameters + report options
        right = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)

        parameters_box = QtWidgets.QGroupBox('SMILE analysis parameters')
        parameters_layout = QtWidgets.QVBoxLayout(parameters_box)
        explanation = QtWidgets.QLabel(
            'Opens SMILE with the selected images of the highlighted pitch. Set ROI, threshold, '
            'edge fit, etc. there (you can also test-process), then click "Use for this pitch" or '
            '"Use for all pitches" in SMILE\'s X-ALPS toolbar.')
        explanation.setWordWrap(True)
        parameters_layout.addWidget(explanation)
        self.edit_parameters_button = QtWidgets.QPushButton('Set parameters in SMILE…')
        self.edit_parameters_button.clicked.connect(self.edit_parameters)
        parameters_layout.addWidget(self.edit_parameters_button)
        preset_row = QtWidgets.QHBoxLayout()
        for text, slot in (('Load preset…', self.load_preset), ('Save preset…', self.save_preset),
                           ('Reset', self.reset_parameters)):
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(slot)
            preset_row.addWidget(button)
        parameters_layout.addLayout(preset_row)
        right_layout.addWidget(parameters_box)

        report_box = QtWidgets.QGroupBox('Report')
        form = QtWidgets.QFormLayout(report_box)
        self.title_edit = QtWidgets.QLineEdit()
        form.addRow('Title:', self.title_edit)
        self.operator_edit = QtWidgets.QLineEdit()
        form.addRow('Operator:', self.operator_edit)
        self.notes_edit = QtWidgets.QPlainTextEdit()
        self.notes_edit.setPlaceholderText('Resist, process conditions, remarks…')
        self.notes_edit.setFixedHeight(64)
        form.addRow('Notes:', self.notes_edit)
        output_row = QtWidgets.QHBoxLayout()
        self.output_edit = QtWidgets.QLineEdit()
        self.output_edit.setPlaceholderText('<image folder>/xalps_report')
        output_row.addWidget(self.output_edit, 1)
        output_browse = QtWidgets.QPushButton('…')
        output_browse.clicked.connect(self.choose_output_folder)
        output_row.addWidget(output_browse)
        form.addRow('Output folder:', output_row)
        dose_row = QtWidgets.QHBoxLayout()
        self.dose_edit = QtWidgets.QLineEdit()
        self.dose_edit.setPlaceholderText('xil…_run_…_….dat (found automatically one folder up)')
        self.dose_edit.editingFinished.connect(lambda: self._load_dose_table(self.dose_edit.text()))
        dose_row.addWidget(self.dose_edit, 1)
        dose_browse = QtWidgets.QPushButton('…')
        dose_browse.clicked.connect(self.choose_dose_table)
        dose_row.addWidget(dose_browse)
        form.addRow('Dose table:', dose_row)
        self.tool_factor_spin = QtWidgets.QDoubleSpinBox()
        self.tool_factor_spin.setDecimals(4)
        self.tool_factor_spin.setRange(0.0001, 100.0)
        self.tool_factor_spin.setSingleStep(0.01)
        self.tool_factor_spin.setValue(DEFAULT_TOOL_FACTOR)
        self.tool_factor_spin.setToolTip('Dose on the wafer = dose in the table (D column) × tool factor')
        self.tool_factor_spin.valueChanged.connect(self._on_tool_factor_changed)
        form.addRow('Dose tool factor:', self.tool_factor_spin)
        self.dose_status = QtWidgets.QLabel()
        self.dose_status.setWordWrap(True)
        form.addRow(self.dose_status)
        self.overlay_checkbox = QtWidgets.QCheckBox('Draw detected edges on snapshots')
        self.overlay_checkbox.setChecked(True)
        form.addRow(self.overlay_checkbox)
        self.pdf_checkbox = QtWidgets.QCheckBox('Also write PDF')
        self.pdf_checkbox.setChecked(True)
        form.addRow(self.pdf_checkbox)
        self.metrics_list = QtWidgets.QListWidget()
        self.metrics_list.setFixedHeight(150)
        for metric in METRICS:
            item = QtWidgets.QListWidgetItem(metric.label + (f' ({metric.unit})' if metric.unit else ''))
            item.setData(Qt.ItemDataRole.UserRole, metric.key)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if metric.key in DEFAULT_REPORT_METRICS
                               else Qt.CheckState.Unchecked)
            self.metrics_list.addItem(item)
        form.addRow('Table columns:', self.metrics_list)
        right_layout.addWidget(report_box)
        right_layout.addStretch(1)

        self.run_button = QtWidgets.QPushButton('Analyse and create report')
        self.run_button.setMinimumHeight(36)
        self.run_button.setEnabled(False)
        self.run_button.clicked.connect(self.run)
        right_layout.addWidget(self.run_button)
        splitter.addWidget(right)
        splitter.setSizes([420, 380, 350])

        self.statusBar().showMessage('Choose a folder of X-ALPS SEM images')

    def _restore_settings(self) -> None:
        self.operator_edit.setText(self.settings.value('operator', ''))
        self.output_edit.setText(self.settings.value('output_folder', ''))
        self.tool_factor_spin.setValue(float(self.settings.value('tool_factor', DEFAULT_TOOL_FACTOR)))
        saved_metrics = self.settings.value('metrics')
        if saved_metrics:
            saved_metrics = set(saved_metrics if isinstance(saved_metrics, list) else [saved_metrics])
            for row in range(self.metrics_list.count()):
                item = self.metrics_list.item(row)
                item.setCheckState(Qt.CheckState.Checked if item.data(Qt.ItemDataRole.UserRole) in saved_metrics
                                   else Qt.CheckState.Unchecked)

    def _save_settings(self) -> None:
        self.settings.setValue('operator', self.operator_edit.text())
        self.settings.setValue('output_folder', self.output_edit.text())
        self.settings.setValue('tool_factor', self.tool_factor_spin.value())
        self.settings.setValue('metrics', list(self._selected_metrics()))

    # --- folder & tree ---------------------------------------------------------------------

    def choose_folder(self) -> None:
        start = self.folder_edit.text() or self.settings.value('last_folder', '')
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, 'Select X-ALPS SEM image folder', start)
        if folder:
            self.load_folder(folder)

    def load_folder(self, folder: str) -> None:
        self.images, unrecognized = scan_folder(folder)
        self.settings.setValue('last_folder', folder)
        self.folder_edit.setText(folder)
        self._populate_tree()
        if unrecognized:
            shown = ', '.join(unrecognized[:8]) + (' …' if len(unrecognized) > 8 else '')
            self.unrecognized_label.setText(
                f'{len(unrecognized)} TIFF file(s) not following the X-ALPS naming convention '
                f'(xil<yymmdd><run>-d<dose>-p<pitch>-<n>.tif) are ignored: {shown}')
        else:
            self.unrecognized_label.clear()

        exposures = sorted({info.exposure_id for info in self.images})
        self._dose_candidates = find_dose_tables(folder, exposures[0] if len(exposures) == 1 else None)
        found = self._dose_candidates[0] if self._dose_candidates else ''
        self.dose_edit.setText(found)
        self._load_dose_table(found)
        self.title_edit.setText(f'X-ALPS exposure {", ".join(exposures)}' if exposures else '')
        pitches = sorted({info.pitch for info in self.images})
        self.statusBar().showMessage(
            f'{len(self.images)} X-ALPS image(s), pitch(es): {", ".join(f"{p} nm" for p in pitches) or "none"}')
        self._update_run_button()

    # --- dose table ------------------------------------------------------------------------

    def choose_dose_table(self) -> None:
        start = self.dose_edit.text() or os.path.dirname(self.folder_edit.text() or '')
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Select X-ALPS dose table', start,
                                                        'Dose tables (*.dat);;All files (*)')
        if path:
            self.dose_edit.setText(path)
            self._load_dose_table(path)

    def _load_dose_table(self, path: str) -> None:
        self.dose_table = None
        if path:
            try:
                self.dose_table = read_dose_table(path, self.tool_factor_spin.value())
            except (OSError, ValueError) as e:
                self.dose_status.setText(f'<span style="color:#b3261e">Cannot read dose table: {e}</span>')
                self._refresh_field_labels()
                return
        self._update_dose_status()
        self._refresh_field_labels()

    def _on_tool_factor_changed(self, value: float) -> None:
        if self.dose_table is not None:
            self.dose_table.tool_factor = value
            self._update_dose_status()
            self._refresh_field_labels()

    def _update_dose_status(self) -> None:
        if self.dose_table is None:
            self.dose_status.setText('No dose table: the report shows dose numbers (d#) only.')
            return
        numbers = {info.dose for info in self.images}
        missing = sorted(numbers - set(self.dose_table.nominal))
        text = f'{len(self.dose_table.nominal)} doses in {self.dose_table.file_name}'
        if len(self._dose_candidates) > 1 and self.dose_table.path == self._dose_candidates[0]:
            text += (f'<br><span style="color:#b3261e">{len(self._dose_candidates)} dose tables found: '
                     'check this is the right one, or choose another with …</span>')
        if missing:
            text += (f'<br><span style="color:#b3261e">Not in the table: '
                     f'{", ".join(f"d{n}" for n in missing)}</span>')
        self.dose_status.setText(text)

    def _dose_text(self, number: int) -> str:
        value = self.dose_table.dose(number) if self.dose_table else None
        return '' if value is None else f'{value:.3g} mJ/cm²'

    def _field_text(self, group) -> str:
        dose = self._dose_text(group.dose)
        return f'Field {group.label}  ' + (f'{dose}  ' if dose else '') + f'({group.first.exposure_id})'

    def _refresh_field_labels(self) -> None:
        self.tree.blockSignals(True)
        for i in range(self.tree.topLevelItemCount()):
            pitch_item = self.tree.topLevelItem(i)
            for j in range(pitch_item.childCount()):
                field_item = pitch_item.child(j)
                group = field_item.data(_COLUMN_NAME, _ROLE_GROUP)
                if group is not None:
                    field_item.setText(_COLUMN_NAME, self._field_text(group))
        self.tree.blockSignals(False)

    def _populate_tree(self) -> None:
        self.tree.blockSignals(True)
        self.tree.clear()
        for pitch, fields in group_by_pitch(self.images).items():
            pitch_item = self._new_item(self.tree, f'Pitch {pitch} nm', pitch)
            for group in fields:
                field_item = self._new_item(pitch_item, self._field_text(group), pitch)
                field_item.setData(_COLUMN_NAME, _ROLE_GROUP, group)
                for info in group.images:
                    image_item = self._new_item(field_item, f'#{info.index}   {info.file_name}', pitch)
                    image_item.setData(_COLUMN_NAME, _ROLE_INFO, info)
                    image_item.setCheckState(_COLUMN_NAME, Qt.CheckState.Checked)
            pitch_item.setExpanded(True)
        self.tree.blockSignals(False)
        self._refresh_counts()
        self._refresh_parameter_column()

    @staticmethod
    def _new_item(parent, text: str, pitch: int) -> QtWidgets.QTreeWidgetItem:
        item = QtWidgets.QTreeWidgetItem(parent, [text])
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsAutoTristate)
        item.setCheckState(_COLUMN_NAME, Qt.CheckState.Checked)
        item.setData(_COLUMN_NAME, _ROLE_PITCH, pitch)
        return item

    def _image_items(self, parent: QtWidgets.QTreeWidgetItem | None = None):
        """Image items in tree order (pitch, dose, image number)."""
        roots = [parent] if parent else [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        stack = list(reversed(roots))
        while stack:
            item = stack.pop()
            if item.data(_COLUMN_NAME, _ROLE_INFO) is not None:
                yield item
            stack.extend(item.child(i) for i in reversed(range(item.childCount())))

    def selected_images(self, pitch: int | None = None) -> list[ImageInfo]:
        return [item.data(_COLUMN_NAME, _ROLE_INFO) for item in self._image_items()
                if item.checkState(_COLUMN_NAME) == Qt.CheckState.Checked
                and (pitch is None or item.data(_COLUMN_NAME, _ROLE_PITCH) == pitch)]

    def _set_all_checked(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for i in range(self.tree.topLevelItemCount()):
            self.tree.topLevelItem(i).setCheckState(_COLUMN_NAME, state)

    def _select_first_images_only(self) -> None:
        for item in self._image_items():
            first = item.data(_COLUMN_NAME, _ROLE_INFO).index == min(
                item.parent().child(i).data(_COLUMN_NAME, _ROLE_INFO).index for i in range(item.parent().childCount()))
            item.setCheckState(_COLUMN_NAME, Qt.CheckState.Checked if first else Qt.CheckState.Unchecked)

    def _on_item_changed(self, item, column) -> None:
        if column == _COLUMN_NAME:
            self._refresh_counts()
            self._update_run_button()

    def _refresh_counts(self) -> None:
        self.tree.blockSignals(True)
        for i in range(self.tree.topLevelItemCount()):
            self._refresh_count(self.tree.topLevelItem(i))
        self.tree.blockSignals(False)

    def _refresh_count(self, item) -> tuple[int, int]:
        if item.data(_COLUMN_NAME, _ROLE_INFO) is not None:
            return int(item.checkState(_COLUMN_NAME) == Qt.CheckState.Checked), 1
        selected = total = 0
        for i in range(item.childCount()):
            s, t = self._refresh_count(item.child(i))
            selected, total = selected + s, total + t
        item.setText(_COLUMN_COUNT, f'{selected}/{total}')
        return selected, total

    def _refresh_parameter_column(self) -> None:
        for i in range(self.tree.topLevelItemCount()):
            item = self.tree.topLevelItem(i)
            pitch = item.data(_COLUMN_NAME, _ROLE_PITCH)
            if pitch in self.pitch_parameters:
                text = 'set for this pitch'
            elif self.default_parameters:
                text = 'common'
            else:
                text = 'not set (SMILE defaults)'
            item.setText(_COLUMN_PARAMETERS, text)

    def _update_run_button(self) -> None:
        self.run_button.setEnabled(bool(self.selected_images()))

    def _current_pitch(self) -> int | None:
        item = self.tree.currentItem() or self.tree.topLevelItem(0)
        return item.data(_COLUMN_NAME, _ROLE_PITCH) if item else None

    # --- preview ---------------------------------------------------------------------------

    def _on_current_item_changed(self, current, _previous) -> None:
        info = current.data(_COLUMN_NAME, _ROLE_INFO) if current else None
        if info is None:
            return
        try:
            with PILImage.open(info.path) as image:
                image.thumbnail((900, 900))
                data = np.ascontiguousarray(np.asarray(image.convert('L')))
            qimage = QImage(data.data, data.shape[1], data.shape[0], data.strides[0], QImage.Format.Format_Grayscale8)
            self._preview_pixmap = QPixmap.fromImage(qimage.copy())
            self._rescale_preview()
        except Exception as e:
            self._preview_pixmap = None
            self.preview_label.setText(f'Cannot preview: {e}')
        acquisition = summarize_acquisition([info.path])
        lines = [f'<b>{info.file_name}</b>',
                 f'Exposure {info.exposure_id} ({info.date:%Y-%m-%d} run {info.run})' if info.date
                 else f'Exposure {info.exposure_id}',
                 f'Dose d{info.dose}' + (f' ({self._dose_text(info.dose)})' if self._dose_text(info.dose) else '')
                 + f' · pitch {info.pitch} nm · image #{info.index}']
        lines += [f'{key}: {value}' for key, value in acquisition.items()]
        self.preview_info.setText('<br>'.join(lines))

    def _rescale_preview(self) -> None:
        pixmap = getattr(self, '_preview_pixmap', None)
        if pixmap is not None:
            self.preview_label.setPixmap(pixmap.scaled(self.preview_label.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                                       Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rescale_preview()

    # --- parameters ------------------------------------------------------------------------

    def smile_window(self) -> XalpsSmileWindow:
        if self._smile is None:
            self._smile = XalpsSmileWindow()
            self._smile.parameters_saved.connect(self._on_parameters_saved)
        return self._smile

    def edit_parameters(self) -> None:
        pitch = self._current_pitch()
        if pitch is None:
            QtWidgets.QMessageBox.information(self, 'No images', 'Choose a folder of X-ALPS images first.')
            return
        images = self.selected_images(pitch) or [i for i in self.images if i.pitch == pitch]
        self.smile_window().edit_parameters_for(pitch, images, self.parameters_for(pitch))

    def parameters_for(self, pitch: int) -> ParameterSnapshot | None:
        return self.pitch_parameters.get(pitch, self.default_parameters)

    def _on_parameters_saved(self, pitch: int | None, snapshot: ParameterSnapshot) -> None:
        if pitch is None:
            self.default_parameters = snapshot
            self.pitch_parameters.clear()
            self.statusBar().showMessage('Parameters set for all pitches')
        else:
            self.pitch_parameters[pitch] = snapshot
            self.statusBar().showMessage(f'Parameters set for pitch {pitch} nm')
        self._refresh_parameter_column()

    def load_preset(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Load parameter preset',
                                                        self.settings.value('preset_folder', ''), 'JSON (*.json)')
        if not path:
            return
        try:
            self.default_parameters, self.pitch_parameters = load_parameter_preset(path)
        except (OSError, ValueError) as e:
            QtWidgets.QMessageBox.critical(self, 'Cannot load preset', str(e))
            return
        self.settings.setValue('preset_folder', os.path.dirname(path))
        self._refresh_parameter_column()
        self.statusBar().showMessage(f'Loaded parameters from {os.path.basename(path)}')

    def save_preset(self) -> None:
        if not (self.default_parameters or self.pitch_parameters):
            QtWidgets.QMessageBox.information(self, 'No parameters', 'Set the parameters in SMILE first.')
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save parameter preset',
                                                        self.settings.value('preset_folder', ''), 'JSON (*.json)')
        if path:
            save_parameter_preset(path, self.default_parameters, self.pitch_parameters)
            self.settings.setValue('preset_folder', os.path.dirname(path))

    def reset_parameters(self) -> None:
        self.default_parameters, self.pitch_parameters = None, {}
        self._refresh_parameter_column()

    # --- run -------------------------------------------------------------------------------

    def choose_output_folder(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, 'Report output folder',
                                                            self.output_edit.text() or self.folder_edit.text())
        if folder:
            self.output_edit.setText(folder)

    def _selected_metrics(self) -> tuple[str, ...]:
        return tuple(self.metrics_list.item(row).data(Qt.ItemDataRole.UserRole)
                     for row in range(self.metrics_list.count())
                     if self.metrics_list.item(row).checkState() == Qt.CheckState.Checked)

    def run(self) -> None:
        selected = self.selected_images()
        if not selected:
            return
        self._save_settings()
        plan = group_by_pitch(selected)
        smile = self.smile_window()
        smile.hide()

        # Pitches without their own parameters use the common set, or else whatever is in
        # SMILE right now - captured once, so one pitch's parameters never leak into the next.
        fallback = self.default_parameters or smile.snapshot_parameters()
        parameters_by_pitch = {pitch: self.pitch_parameters.get(pitch, fallback) for pitch in plan}

        exposure = '_'.join(sorted({info.exposure_id for info in selected}))
        stamp = _dt.datetime.now().strftime('%Y%m%d-%H%M%S')
        output_root = self.output_edit.text() or os.path.join(self.folder_edit.text(), 'xalps_report')
        output_folder = os.path.join(output_root, f'{exposure}_{stamp}')

        progress = QtWidgets.QProgressDialog('Starting SMILE…', 'Stop', 0, len(selected), self)
        progress.setWindowTitle('X-ALPS analysis')
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        self._cancelled = False

        def on_cancel():
            self._cancelled = True
            smile.processing_controller.stop_requested = True
        progress.canceled.connect(on_cancel)

        def on_progress(done: int, text: str):
            progress.setValue(done)
            progress.setLabelText(text)
            QtWidgets.QApplication.processEvents()

        self.setEnabled(False)
        try:
            result = run_analysis(smile, plan, parameters_by_pitch, os.path.join(output_folder, 'snapshots'),
                                  overlay_edges=self.overlay_checkbox.isChecked(),
                                  progress=on_progress, should_stop=lambda: self._cancelled)
            if result.cancelled:
                answer = QtWidgets.QMessageBox.question(
                    self, 'Analysis stopped', 'The analysis was stopped. Create a report with the fields '
                    'processed so far?')
                if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                    return
            progress.setLabelText('Writing report…')
            QtWidgets.QApplication.processEvents()
            os.makedirs(output_folder, exist_ok=True)
            save_parameter_preset(os.path.join(output_folder, 'smile_parameters.json'),
                                  self.default_parameters or fallback, self.pitch_parameters)
            info = ReportInfo(title=self.title_edit.text() or 'X-ALPS report', operator=self.operator_edit.text(),
                              notes=self.notes_edit.toPlainText().strip(), source_folder=self.folder_edit.text(),
                              metrics=self._selected_metrics() or DEFAULT_REPORT_METRICS,
                              dose_table=self.dose_table)
            paths = write_report(result, info, output_folder, f'{exposure}_report',
                                 write_pdf=self.pdf_checkbox.isChecked())
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, 'Report failed', f'{type(e).__name__}: {e}')
            return
        finally:
            progress.close()
            self.setEnabled(True)

        self._report_done(result, paths, output_folder)

    def _report_done(self, result, paths: dict[str, str], output_folder: str) -> None:
        images = [image for pitch in result.pitches for image in pitch.images]
        failed = [image for image in images if not image.processed]
        message = QtWidgets.QMessageBox(self)
        message.setWindowTitle('Report created')
        message.setIcon(QtWidgets.QMessageBox.Icon.Warning if failed else QtWidgets.QMessageBox.Icon.Information)
        text = f'{len(images) - len(failed)} of {len(images)} image(s) analysed.\n\nReport written to:\n{output_folder}'
        if failed:
            text += f'\n\n{len(failed)} image(s) could not be processed; see the report for the errors.'
        message.setText(text)
        open_button = message.addButton('Open report', QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        folder_button = message.addButton('Show folder', QtWidgets.QMessageBox.ButtonRole.ActionRole)
        message.addButton(QtWidgets.QMessageBox.StandardButton.Close)
        message.exec()
        if message.clickedButton() is open_button:
            QDesktopServices.openUrl(QUrl.fromLocalFile(paths['html']))
        elif message.clickedButton() is folder_button:
            QDesktopServices.openUrl(QUrl.fromLocalFile(output_folder))

    def closeEvent(self, event) -> None:
        self._save_settings()
        if self._smile is not None:
            self._smile.close()
        super().closeEvent(event)
