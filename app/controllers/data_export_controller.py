import copy
import os
from PyQt6 import QtWidgets
from app.models.images_list import ImagesList
from app.models.average_image import AverageImage
from app.models.image_container import Image
from PyQt6.QtCore import QSettings
import pandas as pd
import numpy as np
import xlsxwriter

class DataExporter:
    """
    A class to export the precessed data to a file in EXCEL or CSV format
    """
    #def __init__(self, images_list: ImagesList, average_image: AverageImage, window):
    def __init__(self, images_list: ImagesList, window):
        self.images_list = images_list
        #self.average_image = average_image
        self.window = window
        self.settings = QSettings("PSI", "SMILE3")

    def select_target_file(self):
        filename, filters = QtWidgets.QFileDialog.getSaveFileName()
        return filename

    def gather_parameter_for_exporting(self):
        parameters_of_the_first_image = self.images_list.images_list[0].parameters
        parameters = copy.copy(parameters_of_the_first_image)
        for key in parameters_of_the_first_image:
            parameters[key] = [parameters_of_the_first_image[key]]
        for processed_image in self.images_list.images_list:
            image_parameters = processed_image.parameters
            for key in image_parameters:
                if key in parameters:
                    parameters[key].append(image_parameters[key])
        return parameters

    def gather_data_for_exporting(self):
        selected = []
        image_name = []
        processed = []
        number_of_lines = []
        pitch = []
        cd_average = []
        cd_std = []
        unbiased_LWR_fit = []
        biased_LWR = []
        unbiased_LWR = []
        standard_LWR = []
        unbiased_LER_fit = []
        biased_LER = []
        unbiased_LER = []
        standard_LER = []
        unbiased_LER_leading_fit = []
        biased_LER_leading = []
        unbiased_LER_leading = []
        standard_LER_leading = []
        unbiased_LER_trailing_fit = []
        biased_LER_trailing = []
        unbiased_LER_trailing = []
        standard_LER_trailing = []
        line_width_HHCF = []

        for processed_image in self.images_list.images_list:
            selected.append(processed_image.selected)
            processed.append(processed_image.processed)
            number_of_lines.append(processed_image.number_of_lines)
            image_name.append(processed_image.file_name)
            pitch.append(processed_image.pitch_estimate)
            cd_average.append(processed_image.critical_dimension_estimate)
            cd_std.append(processed_image.critical_dimension_std_estimate)
            unbiased_LWR_fit.append(processed_image.unbiased_LWR_fit)
            unbiased_LWR.append(processed_image.unbiased_LWR)
            biased_LWR.append(processed_image.biased_LWR)
            standard_LWR.append(processed_image.standard_LWR)
            unbiased_LER_fit.append(processed_image.unbiased_LER_fit)
            unbiased_LER.append(processed_image.unbiased_LER)
            biased_LER.append(processed_image.biased_LER)
            standard_LER.append(processed_image.standard_LER)
            unbiased_LER_leading_fit.append(processed_image.unbiased_LER_Leading_fit)
            unbiased_LER_leading.append(processed_image.unbiased_LER_Leading)
            biased_LER_leading.append(processed_image.biased_LER_Leading)
            standard_LER_leading.append(processed_image.standard_LER_Leading)
            unbiased_LER_trailing_fit.append(processed_image.unbiased_LER_Trailing_fit)
            unbiased_LER_trailing.append(processed_image.unbiased_LER_Trailing)
            biased_LER_trailing.append(processed_image.biased_LER_Trailing)
            standard_LER_trailing.append(processed_image.standard_LER_Trailing)
            line_width_HHCF.append(processed_image.LW_HHCF)
        # Add the metrics calculated on all the images at the same time (if the "average" image has been calculated)
        selected.append("")
        processed.append("")
        number_of_lines.append(self.window.average_image.image.number_of_lines)
        image_name.append("Average")
        pitch.append(self.window.average_image.image.pitch_estimate)
        cd_average.append(self.window.average_image.image.critical_dimension_estimate)
        cd_std.append(self.window.average_image.image.critical_dimension_std_estimate)
        unbiased_LWR_fit.append(self.window.average_image.image.unbiased_LWR_fit)
        unbiased_LWR.append(self.window.average_image.image.unbiased_LWR)
        biased_LWR.append(self.window.average_image.image.biased_LWR)
        standard_LWR.append(self.window.average_image.image.standard_LWR)
        unbiased_LER_fit.append(self.window.average_image.image.unbiased_LER_fit)
        unbiased_LER.append(self.window.average_image.image.unbiased_LER)
        biased_LER.append(self.window.average_image.image.biased_LER)
        standard_LER.append(self.window.average_image.image.standard_LER)
        unbiased_LER_leading_fit.append(self.window.average_image.image.unbiased_LER_Leading_fit)
        unbiased_LER_leading.append(self.window.average_image.image.unbiased_LER_Leading)
        biased_LER_leading.append(self.window.average_image.image.biased_LER_Leading)
        standard_LER_leading.append(self.window.average_image.image.standard_LER_Leading)
        unbiased_LER_trailing_fit.append(self.window.average_image.image.unbiased_LER_Trailing_fit)
        unbiased_LER_trailing.append(self.window.average_image.image.unbiased_LER_Trailing)
        biased_LER_trailing.append(self.window.average_image.image.biased_LER_Trailing)
        standard_LER_trailing.append(self.window.average_image.image.standard_LER_Trailing)
        line_width_HHCF.append(self.window.average_image.image.LW_HHCF)
        metrics = {
            "Selected": selected,
            "Processed": processed,
            "Name": image_name,
            "Number of lines": number_of_lines,
            "Pitch": pitch,
            "CD Average ": cd_average,
            "CD std ": cd_std,
            "Unbiased LWR fit": unbiased_LWR_fit,
            "Unbiased LWR": unbiased_LWR,
            "Biased LWR": biased_LWR,
            "Standard LWR": standard_LWR,

            "Unbiased LER fit": unbiased_LER_fit,
            "Unbiased LER": unbiased_LER,
            "Biased LER": biased_LER,
            "Standard LER": standard_LER,

            "Standard leading-edge LER": standard_LER_leading,
            "Unbiased leading-edge LER fit": unbiased_LER_leading_fit,
            "Unbiased leading-edge LER": unbiased_LER_leading,
            "Biased leading-edge LER": biased_LER_leading,

            "Standard trailing-edge LER": standard_LER_trailing,
            "Unbiased trailing-edge LER fit": unbiased_LER_trailing_fit,
            "Unbiased trailing-edge LER": unbiased_LER_trailing,
            "Biased trailing-edge LER": biased_LER_trailing,

            "Line width HHCF": line_width_HHCF
        }

        # load data into a DataFrame object:
        return metrics

    def export_data(self):
        filename = self.select_target_file()
        self.export_data_to_file(filename)

    @staticmethod
    def _sheet_name(image: Image, suffix: str) -> str:
        """
        Builds an Excel-legal worksheet name for the given image and suffix (e.g. ' - PSD').

        Excel caps worksheet names at 31 characters and forbids the characters []:*?/\\, so
        long image file names are truncated and those characters stripped. The image's id is
        prefixed so truncated names stay unique even when file names only differ near the end
        (e.g. "...-s12-1.tif" vs "...-s12-2.tif").
        """

        base_name = os.path.splitext(image.file_name)[0]
        for forbidden_char in '[]:*?/\\':
            base_name = base_name.replace(forbidden_char, '_')
        base_name = f"{image.id}-{base_name}"

        max_base_length = 31 - len(suffix)
        return base_name[:max_base_length] + suffix

    def export_data_to_file(self, filename: str) -> None:
        line_metrics = pd.DataFrame(self.gather_data_for_exporting())
        parameters = pd.DataFrame(self.gather_parameter_for_exporting())

        with pd.ExcelWriter(filename, engine='xlsxwriter') as writer:
            line_metrics.to_excel(writer, sheet_name='Line_Metrics')
            parameters.to_excel(writer, sheet_name='Parameters')
            writer.sheets["Line_Metrics"].autofit()
            writer.sheets["Parameters"].autofit()
            for processed_image in self.images_list.images_list:
                if not processed_image.processed:
                    continue

                # Collect HHCF data
                height_height_correlation_function_data = {
                    "Distance": processed_image.distance[0:len(processed_image.LW_HHCF)],
                    "Line width HHCF": processed_image.LW_HHCF
                }
                # Collect PSD data
                power_spectral_density_data = {
                    "Frequency": processed_image.frequency,
                    "PSD LWR": processed_image.LWR_PSD,
                    "PSD LWR unbiased": processed_image.LWR_PSD_unbiased,
                    "PSD_LWR_fit": processed_image.LWR_PSD_fit,
                    "PSD_LWR_fit_unbiased": processed_image.LWR_PSD_fit_unbiased,
                    "PSD LER": processed_image.LER_PSD,
                    "PSD LER unbiased": processed_image.LER_PSD_unbiased,
                    "PSD_LER_fit": processed_image.LER_PSD_fit,
                    "PSD_LER_fit_unbiased": processed_image.LER_PSD_fit_unbiased,
                    "PSD LER Leading Edge": processed_image.LER_Leading_PSD,
                    "PSD LER Leading Edge unbiased": processed_image.LER_Leading_PSD_unbiased,
                    "PSD_LER_Leading Edge fit": processed_image.LER_Leading_PSD_fit,
                    "PSD_LER_Leading Edge fit_unbiased": processed_image.LER_Leading_PSD_fit_unbiased,
                    "PSD LER Trailing Edge": processed_image.LER_Trailing_PSD,
                    "PSD LER Trailing Edge unbiased": processed_image.LER_Trailing_PSD_unbiased,
                    "PSD_LER_Trailing Edge fit": processed_image.LER_Trailing_PSD_fit,
                    "PSD_LER_Trailing Edge fit_unbiased": processed_image.LER_Trailing_PSD_fit_unbiased
                }
                if self.window.export_PSD_CheckBox.isChecked():
                    psd_sheet_name = self._sheet_name(processed_image, ' - PSD')
                    hhcf_sheet_name = self._sheet_name(processed_image, ' - HHCF')
                    pd.DataFrame(power_spectral_density_data).to_excel(writer, sheet_name=psd_sheet_name)
                    writer.sheets[psd_sheet_name].autofit()
                    pd.DataFrame(height_height_correlation_function_data).to_excel(writer, sheet_name=hhcf_sheet_name)
                    writer.sheets[hhcf_sheet_name].autofit()

                if self.window.export_edges_CheckBox.isChecked():
                    # Collect Edges Profiles
                    leading_edges = np.transpose(processed_image.consolidated_leading_edges)
                    trailing_edges = np.transpose(processed_image.consolidated_trailing_edges)
                    edges = np.empty((leading_edges.shape[0], leading_edges.shape[1] + trailing_edges.shape[1]), dtype=leading_edges.dtype)
                    edges[:, ::2] = leading_edges
                    edges[:, 1::2] = trailing_edges
                    sheet_name = self._sheet_name(processed_image, ' - Edges')
                    pd.DataFrame(edges).to_excel(writer, sheet_name=sheet_name, startrow=2, header=False)
                    workbook = writer.book
                    cell_line_format = workbook.add_format()
                    cell_line_format.set_align('center')
                    cell_line_format.set_bold()
                    worksheet = writer.sheets[sheet_name]
                    number_of_edges = np.size(edges,1)
                    worksheet.write(0,0,'Line')
                    worksheet.write(1, 0, 'Edge')
                    for column in np.arange(number_of_edges):
                        if np.mod(column,2) == 0:
                            worksheet.write(1, 1+column, "Leading", cell_line_format)
                            worksheet.merge_range(0, column+1, 0, column+2, column/2, cell_line_format)
                        else:
                            worksheet.write(1, 1 + column, "Trailing", cell_line_format)
                    worksheet.autofit()





