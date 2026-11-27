from typing import Callable, Union, Tuple, Any, Iterable

# from matplotlib import pyplot as plt

from numpy import ndarray
from scipy.optimize import minimize, Bounds
from scipy.signal import medfilt2d, find_peaks
from scipy.signal.windows import dpss
import numpy as np
from skimage.transform import radon, rotate
from scipy.optimize import curve_fit
from scipy.ndimage import histogram, gaussian_filter1d
from copy import deepcopy, copy

from app.utils.poly import _poly11, poly11, binary_image_histogram_model, gaussian_profile
from app.utils.psd import Palasantzas_2_minimize, Palasantzas_2_beta, Palasantzas_2b
from app.utils.hhcf import hhcf_, hhcf_minimize

from app.utils.processors_service import edge_consolidation, edge_mean_subtraction
from app.utils.edge_fit_diagnostics import save_preprocessing_diagnostic_plot

class PreProcessor:
    """
    Class for preprocessing images, including cropping, rotating, and normalizing.
    """

    def __init__(self, image):
        self.image = image

    def crop_and_rotate_image(self) -> np.ndarray:
        """
        Crops and rotates the image to align it for further processing.
        """
        x1, x2 = int(self.image.parameters["X1"]), int(self.image.parameters["X2"])
        y1, y2 = int(self.image.parameters["Y1"]), int(self.image.parameters["Y2"])

        image = self.image.image.astype(np.float64)
        image_cropped = image[x1:x2, y1:y2]
        theta = np.linspace(85.0, 95.0, 50, endpoint=False)
        radius = np.min(np.array(image_cropped.shape)) / 2 - 2
        dim1, dim2 = image_cropped.shape
        x, y = np.meshgrid(
            np.linspace(-dim2 / 2 + 1, dim2 / 2 - 1, dim2),
            np.linspace(-dim1 / 2 + 1, dim1 / 2 - 1, dim1)
        )
        circle = np.array((x * x + y * y) < (radius * radius))
        sinogram = radon(image_cropped * circle.astype(int), theta=theta)
        R = np.sum(np.power(sinogram, 2), 0)
        max_id = np.argmax(R)

        # order=0 (nearest-neighbor) keeps pixel values exact and avoids resampling artifacts
        rotated_image = rotate(image, -float(theta[max_id]) + 90, order=0, preserve_range=True)
        image_rotated_cropped = rotated_image[x1:x2, y1:y2]
        return image_rotated_cropped

    def remove_brightness_gradient(self) -> np.ndarray:
        """
        Removes the brightness gradient from the image.
        """
        image = self.crop_and_rotate_image()
        brightness_map = image > np.median(image)
        x, y = np.meshgrid(
            np.linspace(-1, 1, image.shape[1]), np.linspace(-1, 1, image.shape[0])
        )
        image_array = image[brightness_map]
        xdata = (x[brightness_map], y[brightness_map])
        parameters_initial_guess = [0, 0, np.median(image_array)]

        optimized_parameters, _ = curve_fit(
            _poly11, xdata, image_array, parameters_initial_guess
        )

        brightness = poly11((x, y), optimized_parameters)
        image_flattened = image - brightness
        image_flattened[image_flattened < 0] = 0

        return image_flattened

    def normalize_image(self) -> None:
        """
        Normalizes the image.
        """
        #image = self.remove_brightness_gradient()
        image_original = self.image.image
        image = self.crop_and_rotate_image()

        image_mean = np.mean(medfilt2d(image, kernel_size=3))
        image_max = np.mean(image[image > image_mean]) * self.image.parameters["Tmax"]
        image_min = np.mean(image[image < image_mean]) * self.image.parameters["Tmin"]
        image_normalized = (image - image_min) / (image_max - image_min)
        image_normalized[image_normalized < 0] = 0
        if self.image.parameters["SaveDiagnostics"]:
            save_preprocessing_diagnostic_plot(self.image, image_original, image, image_normalized)
        self.image.processed_image = image_normalized

    def calculate_histogram_parameters(self) -> None:
        """
        Calculates histogram parameters of the normalized image.
        """

        histogram_values = histogram(self.image.image, 0, 255, 256)
        nonzero_histogram_values = histogram_values[histogram_values > 0]
        intensity = np.linspace(0, 1, 256)
        nonzero_intensity = intensity[histogram_values > 0]
        self.image.intensity_histogram = nonzero_histogram_values
        self.image.intensity_values = nonzero_intensity

        max_value = np.max(histogram_values)

        # Smooth histogram before peak detection to suppress noise
        smooth_window = max(3, len(histogram_values) // 25)
        smoothed = np.convolve(histogram_values, np.ones(smooth_window) / smooth_window, mode='same')

        # Detect peaks in the smoothed histogram
        min_peak_distance = max(8, len(smoothed) // 20)
        peak_indices, _ = find_peaks(
            smoothed,
            height=0.05 * max_value,
            distance=min_peak_distance,
            prominence=0.02 * max_value,
        )

        # Keep the 3 tallest peaks, sorted by position
        if len(peak_indices) > 3:
            top3 = np.argsort(smoothed[peak_indices])[-3:]
            peak_indices = np.sort(peak_indices[top3])

        n_peaks = len(peak_indices)

        def _width_estimate(hist, idx):
            # Estimate Gaussian width from FWHM around the peak.
            # Model uses exp(-((x-mu)/w)^2) so FWHM = 2*sqrt(ln(2))*w.
            half_max = hist[idx] / 2
            left, right = idx, idx
            while left > 0 and hist[left] > half_max:
                left -= 1
            while right < len(hist) - 1 and hist[right] > half_max:
                right += 1
            fwhm = (right - left) / len(hist)
            return max(fwhm / (2.0 * np.sqrt(np.log(2.0))), 0.01)

        # Build data-driven initial guess from detected peaks
        if n_peaks >= 3:
            beta0 = tuple(
                v for i in peak_indices
                for v in (float(smoothed[i]), float(intensity[i]), _width_estimate(smoothed, i))
            )
        elif n_peaks == 2:
            i0, i2 = peak_indices[0], peak_indices[1]
            i1 = (i0 + i2) // 2
            beta0 = (
                float(smoothed[i0]), float(intensity[i0]), _width_estimate(smoothed, i0),
                float(smoothed[i1]), float(intensity[i1]), _width_estimate(smoothed, i1),
                float(smoothed[i2]), float(intensity[i2]), _width_estimate(smoothed, i2),
            )
        elif n_peaks == 1:
            i0 = peak_indices[0]
            mu = float(intensity[i0])
            beta0 = (
                float(smoothed[i0]), mu, _width_estimate(smoothed, i0),
                max_value / 2, float(np.clip(mu + 0.3, 0.05, 0.95)), 0.1,
                max_value / 3, float(np.clip(mu - 0.3, 0.05, 0.95)), 0.1,
            )
        else:
            beta0 = (max_value / 2, 0.2, 0.1, max_value / 2, 0.8, 0.1, max_value / 2, 0.5, 0.1)

        low_bounds = [0, 0, 0.005, 0, 0, 0.005, 0, 0, 0.005]
        high_bounds = [max_value * 1.5, 1, 1, max_value * 1.5, 1, 1, max_value * 1.5, 1, 2]

        # Ensure initial guess is within bounds
        beta0 = tuple(np.clip(v, low_bounds[i], high_bounds[i]) for i, v in enumerate(beta0))

        # Try robust bounded methods; fall back to initial guess if both fail
        beta = None
        for method in ('trf', 'dogbox'):
            try:
                result, _ = curve_fit(
                    binary_image_histogram_model,
                    self.image.intensity_values,
                    self.image.intensity_histogram,
                    p0=beta0,
                    bounds=(low_bounds, high_bounds),
                    maxfev=100000,
                    method=method,
                )
                beta = result
                break
            except RuntimeError:
                continue

        if beta is None:
            beta = np.array(beta0)

        # Ensure Gaussians are ordered by center position (low → medium → high)
        order = np.argsort([beta[1], beta[4], beta[7]])
        beta = np.concatenate([beta[int(i) * 3:int(i) * 3 + 3] for i in order])

        self.image.intensity_histogram_gaussian_fit_parameters = beta
        self.image.intensity_histogram_low = gaussian_profile(intensity, *beta[0:3])
        self.image.intensity_histogram_high = gaussian_profile(intensity, *beta[6:9])
        self.image.intensity_histogram_medium = gaussian_profile(intensity, *beta[3:6])
        self.image.lines_snr = np.abs(beta[1] - beta[4]) / (
            0.5 * (beta[2] + beta[5]) * 2 * np.sqrt(-2 * np.log(0.5))
        )


class EdgeDetector:
    """
    Class for detecting and analyzing edges in an image.
    """

    def __init__(self, image):
        self.image = image

    def edge_detection(self, new_edges: np.ndarray, edges_profiles: np.ndarray,
                        edge_label: str = None) -> np.ndarray:
        """
        Detects edges using polynomial, linear, threshold, or bright edge fitting.

        Args:
            edge_label: when given (e.g. "leading"/"trailing"), the fit data for the middle
                row of the central line is recorded on self.image.edge_fit_diagnostics[edge_label]
                for later diagnostic plotting.
        """

        cnt = -1
        image_size = self.image.processed_image.shape
        #print(self.image.parameters["EdgeSearchMethodRange"])
        #print(self.image.parameters["EdgeSearchMethodCDFraction"])
        if self.image.parameters["EdgeSearchMethodRange"]:
            edge_range = self.image.parameters["EdgeRange"]
        elif self.image.parameters["EdgeSearchMethodCDFraction"]:
            edge_range = np.round(self.image.parameters["CDFraction"] * self.image.pitch_estimate / 2)

        #print(edge_range)

        central_line_index = (len(new_edges) - 1) // 2
        middle_row = image_size[1] // 2

        for edge in new_edges:
            cnt = cnt + 1
            for row in range(0, image_size[1]):
                segment_start = int(np.max([0, edge - edge_range]))
                segment_end = int(np.min([edge + edge_range, image_size[0]]))
                x = np.arange(segment_start, segment_end)
                segment = self.image.processed_image[segment_start:segment_end, row]
                capture_diagnostic = (
                    edge_label is not None and cnt == central_line_index and row == middle_row
                )
                if self.image.parameters["Edge_fit_function"] == "polynomial":
                    p = np.polyfit(x, segment, 4)
                    fit_coefficients = p.copy() if capture_diagnostic else None
                    p[-1] = p[-1] - np.double(self.image.parameters["Threshold"])
                    r = np.roots(p)
                    r = r[np.imag(r) == 0]
                    if len(r) > 0:
                        edge_position = r[np.argmin(np.abs(r - (segment_start + segment_end) / 2))]
                        r = np.real(edge_position)
                        if r > segment_end:
                            edge_position = segment_end
                        elif r < segment_start:
                            edge_position = segment_start
                        else:
                            edge_position = r
                        edges_profiles[cnt, row] = edge_position
                    if capture_diagnostic:
                        self._record_edge_fit_diagnostic(
                            edge_label, cnt, row, x, segment, fit_coefficients, "polynomial",
                            edges_profiles[cnt, row]
                        )

                elif self.image.parameters["Edge_fit_function"] == "linear":
                    p = np.polyfit(x, segment, 1)
                    fit_coefficients = p.copy() if capture_diagnostic else None
                    p[-1] = p[-1] - np.double(self.image.parameters["Threshold"])
                    r = np.roots(p)
                    r = r[np.imag(r) == 0]
                    if len(r) == 1:
                        if r > segment_end:
                            edge_position = segment_end
                        elif r < segment_start:
                            edge_position = segment_start
                        else:
                            edge_position = r
                        edges_profiles[cnt, row] = np.real(edge_position)
                    if capture_diagnostic:
                        self._record_edge_fit_diagnostic(
                            edge_label, cnt, row, x, segment, fit_coefficients, "linear",
                            edges_profiles[cnt, row]
                        )
                elif self.image.parameters["Edge_fit_function"] == "threshold":
                    # # This needs to be improved
                    # a = np.argmin(np.abs(segment - np.double(self.image.parameters["Threshold"])))
                    # edge_position = x[a]
                    # edges_profiles[cnt, row] = np.real(edge_position)
                    edges_profiles[cnt, row] = edge
                    if capture_diagnostic:
                        self._record_edge_fit_diagnostic(
                            edge_label, cnt, row, x, segment, None, "threshold",
                            edges_profiles[cnt, row]
                        )
                elif self.image.parameters["Edge_fit_function"] == "bright_edge":
                    print("Add code for bright edge finding")
        return edges_profiles

    def _record_edge_fit_diagnostic(self, edge_label, line_index, row, x, segment,
                                     fit_coefficients, fit_function, edge_position) -> None:
        """
        Stores the data needed to plot the edge fit for one (line, row) location, so that
        save_edge_fit_diagnostic_plots() can later render it without re-running the fit.
        """

        if getattr(self.image, "edge_fit_diagnostics", None) is None:
            self.image.edge_fit_diagnostics = {}

        self.image.edge_fit_diagnostics[edge_label] = {
            "line_index": line_index,
            "row": row,
            "x": x,
            "segment": segment,
            "fit_coefficients": fit_coefficients,
            "fit_function": fit_function,
            "threshold": np.double(self.image.parameters["Threshold"]),
            "edge_position": edge_position,
        }

    def filter_and_reduce_noise(self) -> np.ndarray:
        """
        Filters the image to reduce noise using median filtering, then collapses it into an
        averaged row-sum profile.
        """

        median_filter_kernel = 5
        filtered_image = medfilt2d(self.image.processed_image, median_filter_kernel)
        image_sum = np.sum(filtered_image, 1)
        return image_sum

    def detect_peaks(self) -> tuple[np.ndarray, tuple[np.ndarray, dict]]:
        """
        Detects peaks in the derivative of the averaged profile.

        The derivative is computed with a derivative-of-Gaussian filter rather than a plain
        np.gradient, so smoothing and differentiation happen in a single, scale-consistent step.
        This suppresses sub-edge-width texture (e.g. lines whose rims are brighter than their
        centers) that would otherwise show up as spurious extra derivative peaks next to the
        true edge.
        """

        image_sum = self.filter_and_reduce_noise()
        image_sum_derivative = gaussian_filter1d(image_sum, self.image.parameters["ProfileSmoothingSigma"], order=1)

        peaks = find_peaks(np.abs(image_sum_derivative), distance=self.image.parameters["MinPeakDistance"],
                           prominence=self.image.parameters["MinPeakProminence"])
        return image_sum_derivative, peaks

    def classify_edges(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Classifies edges into leading and trailing edges.
        """

        image_sum_derivative, peaks = self.detect_peaks()
        edge_locations = peaks[0]
        if np.size(edge_locations) > 4:
            edge_locations = edge_locations[2:-2]
        leading_edges = np.array([])
        trailing_edges = np.array([])
        if self.image.parameters["brightEdge"]:
            print("Bright edge peak detection to be added here")
        else:
            for n in edge_locations:
                if self.image.parameters["tone_positive_radiobutton"]:
                    if image_sum_derivative[n] > 0:
                        leading_edges = np.append(leading_edges, n)
                    else:
                        trailing_edges = np.append(trailing_edges, n)
                else:
                    if image_sum_derivative[n] < 0:
                        leading_edges = np.append(leading_edges, n)
                    else:
                        trailing_edges = np.append(trailing_edges, n)

        return leading_edges, trailing_edges

    def find_leading_and_trailing_edges(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Finds leading and trailing edges, ensuring each trailing edge has a corresponding leading edge.
        """

        leading_edges, trailing_edges = self.classify_edges()
        new_leading_edges = np.array([])
        new_trailing_edges = np.array([])
        for n in leading_edges:
            ve = trailing_edges > n
            if len(trailing_edges[ve]) > 0:
                new_leading_edges = np.append(new_leading_edges, n)
                new_trailing_edges = np.append(new_trailing_edges, trailing_edges[ve][0])

        return new_leading_edges, new_trailing_edges

    def determine_edge_profiles(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Determines leading and trailing edge profiles.
        """

        new_leading_edges, new_trailing_edges = self.find_leading_and_trailing_edges()

        self.image.initial_leading_edges = new_leading_edges
        self.image.initial_trailing_edges = new_trailing_edges

        # Compute pitch_estimate from rough peak positions before calling edge_detection,
        # which needs it when EdgeSearchMethodCDFraction is active.
        if len(new_leading_edges) > 1:
            self.image.pitch_estimate = float(np.mean(np.diff(new_leading_edges)))
        elif len(new_trailing_edges) > 1:
            self.image.pitch_estimate = float(np.mean(np.diff(new_trailing_edges)))
        else:
            self.image.pitch_estimate = np.nan

        image_size = self.image.processed_image.shape
        leading_edges_profiles_param = np.nan * np.zeros([len(new_leading_edges), image_size[1]])
        trailing_edges_profiles_param = np.nan * np.zeros([len(new_trailing_edges), image_size[1]])

        leading_edges_profiles = self.edge_detection(new_leading_edges, leading_edges_profiles_param, "leading")
        trailing_edges_profiles = self.edge_detection(new_trailing_edges, trailing_edges_profiles_param, "trailing")

        return leading_edges_profiles, trailing_edges_profiles

    def find_edges(self) -> None:
        """
        Consolidating and centering leading and trailing edges.
        """

        self.image.leading_edges, self.image.trailing_edges = self.determine_edge_profiles()

        method = "interpolation"

        leading_edges_consolidation = edge_consolidation(self.image.leading_edges, method)
        self.image.consolidated_leading_edges = leading_edges_consolidation[0]
        self.image.leading_edges_consolidation = leading_edges_consolidation[1]

        trailing_edges_consolidation = edge_consolidation(self.image.trailing_edges, method)
        self.image.consolidated_trailing_edges = trailing_edges_consolidation[0]
        self.image.trailing_edges_consolidation = trailing_edges_consolidation[1]



        self.image.zero_mean_leading_edge_profiles = edge_mean_subtraction(
            self.image.consolidated_leading_edges)
        self.image.zero_mean_trailing_edge_profiles = edge_mean_subtraction(
            self.image.consolidated_trailing_edges)

        self.copy_base_attributes()

        profiles_shape = self.image.leading_edges.shape
        lines_number = profiles_shape[0]

        self.image.number_of_lines = lines_number

        # self.image.critical_dimension = self.image.trailing_edges - self.image.leading_edges
        # self.image.critical_dimension_std_estimate = np.std(np.nanmedian(self.image.critical_dimension, 1))
        # self.image.critical_dimension_estimate = np.mean(np.nanmedian(self.image.critical_dimension, 1))
        #
        # self.image.pitch_estimate = (np.mean(
        #     np.nanmedian(self.image.leading_edges[1:] - self.image.leading_edges[0:-1], 1)) + np.mean(
        #     np.nanmedian(self.image.trailing_edges[1:] - self.image.trailing_edges[0:-1], 1))) / 2

        if len(self.image.leading_edges) > 1:
            pass
        else:
            self.image.pitch_estimate = np.nan

    def copy_base_attributes(self):
        self.image.basic_consolidated_leading_edges = copy(self.image.consolidated_leading_edges)
        self.image.basic_consolidated_trailing_edges = copy(self.image.consolidated_trailing_edges)
        self.image.basic_zero_mean_leading_edge_profiles = copy(self.image.zero_mean_leading_edge_profiles)
        self.image.basic_zero_mean_trailing_edge_profiles = copy(self.image.zero_mean_trailing_edge_profiles)


class PostProcessor:
    """
    Class for calculating post processed consolidated edges, the operation aim at noise reduction.
    This class is optional by checkbox "Edge distortion correction"
    """

    def __init__(self, image):
        self.image = image

    def post_processing(self, use_post_processing=False):
        """
        Perform post-processing on the image.

        This method either restores the post-processed edges from the cache if available,
        or computes and stores them in the cache. It restores base attributes if post-processing
        is not applied.

        Args:
            use_post_processing (bool): Flag to determine if post-processing should be applied.
                                        Defaults to False.
        """

        if use_post_processing:
            if self.image.post_processing_cache:
                self.restore_cache()
            else:
                self.remove_spikes()
                self.remove_common_mode_distortion()
                self.calculate_new_post_processed_zero_mean_edges()
                self.store_cache()
        else:
            self.restore_base_attributes()

    def remove_spikes(self):
        """
                Remove the spikes from the consolidated edges and create a spike map

        """

        leading_edges = self.image.consolidated_leading_edges
        trailing_edges = self.image.consolidated_trailing_edges
        spike_threshold = self.image.parameters["Spike_Threshold"]

        spike_filtered_leading_edges = np.zeros(np.shape(leading_edges))
        spike_filtered_trailing_edges = np.zeros(np.shape(leading_edges))
        leading_edges_spikes = np.zeros(np.shape(leading_edges)) * np.nan
        trailing_edges_spikes = np.zeros(np.shape(leading_edges)) * np.nan

        # print("I am removing the spikes from "+ self.image.file_name)
        # print(f"spike threshold set to {spike_threshold}")

        # Leading edges
        edge_number = -1
        for edge in leading_edges:
            edge_length = len(edge)
            new_edge = deepcopy(edge)
            spike_map = np.zeros(np.shape(edge)) * np.nan
            edge_number += 1
            for edge_index in range(0, edge_length):
                if edge_index == 0:
                    if abs(new_edge[edge_index] - new_edge[edge_index + 1]) > spike_threshold:
                        new_edge[edge_index] = edge[edge_index + 1]
                        spike_map[edge_index] = edge[edge_index + 1]
                elif edge_index == edge_length-1:
                    if abs(new_edge[edge_index] - new_edge[edge_index - 1]) > spike_threshold:
                        new_edge[edge_index] = edge[edge_index - 1]
                        spike_map[edge_index] = edge[edge_index - 1]
                else:
                    if (abs(new_edge[edge_index] - (new_edge[edge_index-1])) > spike_threshold) or (abs(new_edge[edge_index] - (new_edge[edge_index+1])) > spike_threshold):
                        new_edge[edge_index] = 0.5*(edge[edge_index-1] + edge[edge_index+1])

                        spike_map[edge_index-1] = edge[edge_index-1]
                        spike_map[edge_index] = 0.5 * (edge[edge_index - 1] + edge[edge_index + 1])
                        spike_map[edge_index+1] = edge[edge_index+1]
                spike_filtered_leading_edges[edge_number, :] = new_edge
                leading_edges_spikes[edge_number, :] = spike_map

        # Trailing edges
        edge_number = -1
        for edge in trailing_edges:
            edge_length = len(edge)
            new_edge = deepcopy(edge)
            spike_map = np.zeros(np.shape(edge)) * np.nan
            edge_number += 1
            for edge_index in range(0, edge_length):
                if edge_index == 0:
                    if abs(new_edge[edge_index] - new_edge[edge_index + 1]) > spike_threshold:
                        new_edge[edge_index] = edge[edge_index + 1]
                        spike_map[edge_index] = edge[edge_index + 1]
                elif edge_index == edge_length-1:
                    if abs(new_edge[edge_index] - new_edge[edge_index - 1]) > spike_threshold:
                        new_edge[edge_index] = edge[edge_index - 1]
                        spike_map[edge_index] = edge[edge_index - 1]
                else:
                    if abs(new_edge[edge_index] - 0.5 * (new_edge[edge_index-1] + new_edge[edge_index+1])) > spike_threshold:
                        new_edge[edge_index] = 0.5*(edge[edge_index-1] + edge[edge_index+1])

                        spike_map[edge_index - 1] = edge[edge_index - 1]
                        spike_map[edge_index] = 0.5 * (edge[edge_index - 1] + edge[edge_index + 1])
                        spike_map[edge_index + 1] = edge[edge_index + 1]

                spike_filtered_trailing_edges[edge_number, :] = new_edge
                trailing_edges_spikes[edge_number, :] = spike_map

        self.image.consolidated_leading_edges = spike_filtered_leading_edges
        self.image.leading_edges_spikes = leading_edges_spikes

        self.image.consolidated_trailing_edges = spike_filtered_trailing_edges
        self.image.trailing_edges_spikes = trailing_edges_spikes

    def remove_common_mode_distortion(self):
        """
        Removes the low-frequency distortion trend shared by all edges of the image (e.g. stage
        drift, scan/stitching artifacts), as opposed to genuine edge roughness which is largely
        uncorrelated between edges.

        Leading and trailing edges are pooled into a single average edge, since the distortion is
        assumed to affect both edge types the same way. That average is low-pass filtered (only
        Fourier components with wavelength >= a user-defined fraction of the profile length are
        kept) to obtain the common-mode trend, which is then subtracted from every individual
        leading and trailing edge.
        """

        leading_edges = self.image.consolidated_leading_edges
        trailing_edges = self.image.consolidated_trailing_edges
        profile_length = leading_edges.shape[1]
        length_scale_fraction = self.image.parameters["Distortion_correction_length_scale"]
        length_scale = max(length_scale_fraction * profile_length, 1)

        average_edge = np.mean(np.vstack((leading_edges, trailing_edges)), axis=0)
        spectrum = np.fft.rfft(average_edge)
        cutoff_bin = max(int(profile_length / length_scale), 1)
        spectrum[0] = 0  # preserve the average absolute position; only remove the varying trend
        spectrum[cutoff_bin + 1:] = 0
        common_mode_trend = np.fft.irfft(spectrum, n=profile_length)

        self.image.consolidated_leading_edges = leading_edges - common_mode_trend
        self.image.consolidated_trailing_edges = trailing_edges - common_mode_trend

    def calculate_new_post_processed_zero_mean_edges(self):
        """
        Calculate new post-processed zero-mean edges, based on post-processed consolidated edges.
        """

        self.image.zero_mean_leading_edge_profiles = edge_mean_subtraction(self.image.consolidated_leading_edges)
        self.image.zero_mean_trailing_edge_profiles = edge_mean_subtraction(self.image.consolidated_trailing_edges)

    def restore_base_attributes(self):
        """
        This method restores the leading and trailing edge profiles to their basic, pre-processed state.
        """

        self.image.consolidated_leading_edges = self.image.basic_consolidated_leading_edges
        self.image.consolidated_trailing_edges = self.image.basic_consolidated_trailing_edges
        self.image.zero_mean_leading_edge_profiles = self.image.basic_zero_mean_leading_edge_profiles
        self.image.zero_mean_trailing_edge_profiles = self.image.basic_zero_mean_trailing_edge_profiles

    def store_cache(self):
        """
        This method saves the current post-processed leading and trailing edge profiles
        to the image's post-processing cache.
        """

        self.image.post_processing_cache = (
            copy(self.image.consolidated_leading_edges),
            copy(self.image.consolidated_trailing_edges),
            copy(self.image.zero_mean_leading_edge_profiles),
            copy(self.image.zero_mean_trailing_edge_profiles),
        )

    def restore_cache(self):
        """
        This method restores the post-processed leading and trailing edge profiles
        from the image's post-processing cache.
        """

        (self.image.consolidated_leading_edges,
         self.image.consolidated_trailing_edges,
         self.image.zero_mean_leading_edge_profiles,
         self.image.zero_mean_trailing_edge_profiles) = self.image.post_processing_cache


class MultiTaper:
    def __init__(self, image):
        self.image = image

    def multi_taper(self, use_multi_taper=False):
        """
        Apply multi-taper processing to the image.

        This method either restores the multi-taper processed edges from the cache if available,
        or computes and stores them in the cache.

        Args:
            use_multi_taper (bool): Flag to determine if multi-taper processing should be applied.
                                    Defaults to False.
        """

        if use_multi_taper:
            if self.image.multi_taper_cache:
                self.restore_cache()
            else:
                self.calculate_new_multi_taper_consolidated_edges()
                self.calculate_new_multi_taper_zero_mean_edges()
                self.store_cache()
        # calculate_new_multi_taper_consolidated_edges() is not implemented yet, so there is
        # nothing multi-taper-specific to undo when disabled: leave the edges exactly as
        # post_processing() produced them rather than resetting them to the pre-post-processing
        # "basic" edges (restore_base_attributes() is kept below for when this is implemented).

    def calculate_new_multi_taper_consolidated_edges(self):
        pass  # TODO: Implement the function to apply multi-taper and save the results in the image container

    def calculate_new_multi_taper_zero_mean_edges(self):
        """
        Calculate new zero-mean edges after multi-taper process, based on consolidated edges after multi-taper processing.
        """

        self.image.zero_mean_leading_edge_profiles = edge_mean_subtraction(self.image.consolidated_leading_edges)
        self.image.zero_mean_trailing_edge_profiles = edge_mean_subtraction(self.image.consolidated_trailing_edges)

    def restore_base_attributes(self):
        """
        This method restores the leading and trailing edge profiles to their basic, state without multi-taper processing.
        """

        self.image.consolidated_leading_edges = self.image.basic_consolidated_leading_edges
        self.image.consolidated_trailing_edges = self.image.basic_consolidated_trailing_edges
        self.image.zero_mean_leading_edge_profiles = self.image.basic_zero_mean_leading_edge_profiles
        self.image.zero_mean_trailing_edge_profiles = self.image.basic_zero_mean_trailing_edge_profiles

    def store_cache(self):
        """
        This method saves the current multi-taper processed leading and trailing edge profiles
        to the image's multi-taper processing cache.
        """

        self.image.multi_taper_cache = (
            copy(self.image.consolidated_leading_edges),
            copy(self.image.consolidated_trailing_edges),
            copy(self.image.zero_mean_leading_edge_profiles),
            copy(self.image.zero_mean_trailing_edge_profiles),
        )

    def restore_cache(self):
        """
        This method restores the multi-taper processed leading and trailing edge profiles
        from the image's multi-taper processing cache.
        """

        (self.image.consolidated_leading_edges,
         self.image.consolidated_trailing_edges,
         self.image.zero_mean_leading_edge_profiles,
         self.image.zero_mean_trailing_edge_profiles) = self.image.multi_taper_cache


class MetricCalculator:
    """
    Class for calculating metrics related to edge profiles and image precision
    that will later serve for plotting on metric tab.
    """

    def __init__(self, image):
        self.image = image

    def calculate_and_fit_hhcf(self, input_data: np.ndarray) -> tuple[
        ndarray, Any, np.ndarray]:
        """
                Calculates and fits the Height-Height Correlation Function (HHCF) of input data.

                Args:
                - input_data (np.ndarray): The lines edges.

                Returns:
                - tuple: A tuple containing the HHCF, the HHCF fit parameters and the fitted HHCF.
                """
        hhcf_length = int(np.size(input_data,1)/2)
        hhcf = np.zeros((np.size(input_data, 0), hhcf_length))
        for n in range(0, np.size(input_data, 0)):
            profile = input_data[n, :]
            for m in range(1, hhcf_length):
                hhcf[n, m] = np.mean(abs(profile[0:-m]-profile[m:]))
                #hhcf[n, m] = np.mean((profile[0:-m] - profile[m:]) ** 2)
        height_height_correlation_function = np.mean(hhcf,0)

        background = 2*np.mean(height_height_correlation_function[0:10])
        sigma2 = np.abs(np.mean(height_height_correlation_function[-100:])-background)
        x = np.arange(0, np.size(height_height_correlation_function))
        beta0 = np.array([1, 20, 1, 0.645])
        beta_min = [0.1, 2, 0.5, 0]
        beta_max = [7, 500, 2, 5]
        beta, _ = curve_fit(
            hhcf_,
            x,
            height_height_correlation_function,
            #sigma=(1+np.arange(0,len(x))),
            p0=beta0,
            bounds=(beta_min, beta_max),
            maxfev=100000,
            method="dogbox"
        )
        #fitted_hhcf = hhcf_(x, *beta)
        fitted_hhcf = hhcf_(x, *beta0)

        return fitted_hhcf, height_height_correlation_function, beta

    def setup_frequency(self) -> None:
        """
        Sets up the frequency domain parameters based on image pixel size and profile length. It also stores the profile
        length coordinate in the property called distance.

        """

        self.image.pixel_size = self.image.parameters["PixelSize"]
        Fs = 1 / self.image.pixel_size
        s = np.shape(self.image.consolidated_leading_edges)
        profiles_length = s[1]
        num_freq_bins = profiles_length // 2 + 1
        self.image.frequency = 1000 * np.linspace(0, Fs / 2, num_freq_bins)
        self.image.distance = self.image.pixel_size * np.arange(0, profiles_length)

        # self.image.frequency = 1000 * np.arange(0, Fs / 2 + Fs / profiles_length, Fs / profiles_length)

    def select_psd_model(self) -> tuple[Union[Callable, None], Union[Callable, None], Union[Callable, None]]:
        """
        Selects the appropriate Power Spectral Density (PSD) model based on user parameters.

        Returns:
        - tuple: A tuple containing three callable functions representing the selected PSD model,
                 its beta parameters optimizer, and an alternative model function.
        """

        selected_model = self.image.parameters["PSD_model"]
        valid_models = {"Palasantzas 2", "Palasantzas 1", "Integral", "Gaussian", "Floating alpha", "No white noise"}
        if selected_model in valid_models:
            model = Palasantzas_2_minimize
            model_beta = Palasantzas_2_beta
            model_2 = Palasantzas_2b
        else:
            raise ValueError('Please select valid model')

        return model, model_beta, model_2

    def calculate_and_fit_psd(self, input_data: np.ndarray, use_multi_taper: bool = False,
                               taper_function: str = 'Slepian', number_of_tapers: int = 4) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculates and fits Power Spectral Density (PSD) of input data.

        Args:
        - input_data (np.ndarray): Input data for which PSD is to be calculated.
        - use_multi_taper (bool): If True, estimate the PSD by averaging periodograms computed
          with a family of orthogonal tapers (multitaper method) instead of a single rectangular
          window. Defaults to False.
        - taper_function (str): Which taper family to use when use_multi_taper is True. Only
          'Slepian' (DPSS) is currently implemented.
        - number_of_tapers (int): Number of tapers (Kmax) to use when use_multi_taper is True.

        Returns:
        - tuple: A tuple containing PSD, PSD fit parameters, fitted PSD, unbiased PSD,
                 and fitted unbiased PSD.
        """

        sigma = np.mean(np.nanstd(input_data, 0))
        model, model_beta, model_2 = self.select_psd_model()
        n_points = input_data.shape[1]
        kmax = int(number_of_tapers)

        if use_multi_taper:
            if taper_function != 'Slepian':
                raise NotImplementedError(f"Multitaper with '{taper_function}' tapers is not implemented")
            NW = (kmax + 1) / 2
            tapers = dpss(n_points, NW, Kmax=kmax)  # default norm=2 -> unit-energy tapers
            psd_per_taper = np.stack(
                [np.abs(np.fft.rfft(input_data * taper)) ** 2 for taper in tapers]
            )
            PSD = np.nanmean(psd_per_taper, axis=(0, 1)) / n_points
        else:
            psd = np.abs(np.fft.rfft(input_data)) ** 2
            PSD = np.nanmean(psd, 0)
            PSD /= n_points ** 2

        if n_points % 2 == 0:
            PSD[1:-1] *= 2
        else:
            PSD[1:] *= 2
        PSD[0] = PSD[1]

        if use_multi_taper:
            # Each DPSS taper has a main-lobe bandwidth of ~2*NW bins, so a steep near-DC
            # roughness peak leaks into the first few bins far more than a single rectangular
            # window would. Flatten those bins to the first frequency past the main lobe.
            cutoff = min(kmax + 1, len(PSD) - 1)
            PSD[:cutoff] = PSD[cutoff]

        beta0, beta_min, beta_max = model_beta(self, PSD)
        bounds = Bounds(lb=beta_min, ub=beta_max)
        optimized_parameters = minimize(
            model,
            beta0,
            method='Nelder-Mead',
            options={'maxiter': 10000, 'xatol': 1e-10, 'fatol': 1e-10},
            args=(self.image.frequency, PSD),
            bounds=bounds
        )

        PSD_fit_parameters = optimized_parameters['x']
        if self.image.parameters["PSD_model"] == "Palasantzas 2":
            sig2, inv_Lc, Nl, alpha, a = PSD_fit_parameters
            print(
                "Palasantzas 2 fit parameters: "
                f"sigma^2={sig2:.6g}, Lc={1 / inv_Lc:.6g}, Nl={Nl:.6g}, alpha={alpha:.6g}, a={a:.6g}"
            )
        PSD_fit = model_2(self.image.frequency, optimized_parameters['x'])
        beta = PSD_fit_parameters.copy()
        PSD_unbiased = PSD - beta[2]
        beta[2] = 0
        PSD_fit_unbiased = model_2(self.image.frequency, beta)

        sigma_standard = 3 * sigma
        biased_sigma = 3 * np.sqrt(np.sum(PSD))
        unbiased_sigma = 3 * np.sqrt(np.sum(PSD_unbiased))
        unbiased_sigma_fit = 3 * np.sqrt(np.sum(PSD_fit_unbiased))


        return PSD, PSD_fit_parameters, PSD_fit, PSD_unbiased, PSD_fit_unbiased, unbiased_sigma, biased_sigma, sigma_standard, unbiased_sigma_fit

    def calculate_metrics(self, use_multi_taper: bool = False, taper_function: str = 'Slepian',
                           number_of_tapers: int = 4) -> None:
        """
        Calculates various metrics related to edge profiles and PSD (Power Spectral Density).

        Args:
        - use_multi_taper (bool): If True, PSD estimates use the multitaper method.
        - taper_function (str): Taper family to use when use_multi_taper is True.
        - number_of_tapers (int): Number of tapers (Kmax) to use when use_multi_taper is True.
        """
        # CD and pitch
        self.image.critical_dimension = self.image.consolidated_trailing_edges - self.image.consolidated_leading_edges
        self.image.critical_dimension_std_estimate = np.std(
            np.nanmedian(self.image.critical_dimension, 1)) * self.image.pixel_size
        self.image.critical_dimension_estimate = np.mean(
            np.nanmedian(self.image.critical_dimension, 1)) * self.image.pixel_size

        self.image.pitch_estimate = np.median((
            np.nanmedian(self.image.consolidated_leading_edges[1:] - self.image.consolidated_leading_edges[0:-1], 1),
            np.nanmedian(self.image.consolidated_trailing_edges[1:] - self.image.consolidated_trailing_edges[0:-1],
                         1))) * self.image.pixel_size
        # LWR PSD
        line_width = np.abs(
            self.image.consolidated_leading_edges - self.image.consolidated_trailing_edges) * self.image.pixel_size

        (self.image.LWR_PSD,
         self.image.LWR_PSD_fit_parameters,
         self.image.LWR_PSD_fit,
         self.image.LWR_PSD_unbiased,
         self.image.LWR_PSD_fit_unbiased,
         self.image.unbiased_LWR,
         self.image.biased_LWR,
         self.image.standard_LWR,
         self.image.unbiased_LWR_fit) = self.calculate_and_fit_psd(
            line_width, use_multi_taper, taper_function, number_of_tapers)

        # LER PSD
        all_edges = np.vstack((self.image.zero_mean_leading_edge_profiles * self.image.pixel_size,
                               self.image.zero_mean_trailing_edge_profiles * self.image.pixel_size))

        (self.image.LER_PSD,
         self.image.LER_PSD_fit_parameters,
         self.image.LER_PSD_fit,
         self.image.LER_PSD_unbiased,
         self.image.LER_PSD_fit_unbiased,
         self.image.unbiased_LER,
         self.image.biased_LER,
         self.image.standard_LER,
         self.image.unbiased_LER_fit) = self.calculate_and_fit_psd(
            all_edges, use_multi_taper, taper_function, number_of_tapers)

        # Leading edges LER
        leading_edges = self.image.zero_mean_leading_edge_profiles * self.image.pixel_size

        (self.image.LER_Leading_PSD,
         self.image.LER_Leading_PSD_fit_parameters,
         self.image.LER_Leading_PSD_fit,
         self.image.LER_Leading_PSD_unbiased,
         self.image.LER_Leading_PSD_fit_unbiased,
         self.image.unbiased_LER_Leading,
         self.image.biased_LER_Leading,
         self.image.standard_LER_Leading,
         self.image.unbiased_LER_Leading_fit) = self.calculate_and_fit_psd(
            leading_edges, use_multi_taper, taper_function, number_of_tapers)

        # Trailing edges LER
        trailing_edges = self.image.zero_mean_trailing_edge_profiles * self.image.pixel_size

        (self.image.LER_Trailing_PSD,
         self.image.LER_Trailing_PSD_fit_parameters,
         self.image.LER_Trailing_PSD_fit,
         self.image.LER_Trailing_PSD_unbiased,
         self.image.LER_Trailing_PSD_fit_unbiased,
         self.image.unbiased_LER_Trailing,
         self.image.biased_LER_Trailing,
         self.image.standard_LER_Trailing,
         self.image.unbiased_LER_Trailing_fit) = self.calculate_and_fit_psd(
            trailing_edges, use_multi_taper, taper_function, number_of_tapers)

        # Line width HHCF
        (self.image.LW_HHCF_fit,
         self.image.LW_HHCF,
         self.image.LW_HHCF_parameters) = self.calculate_and_fit_hhcf(line_width)

        # Line edge HHCF
        (self.image.Lines_edge_HHCF_fit,
         self.image.Lines_edge_HHCF,
         self.image.Lines_edge_HHCF_parameters) = self.calculate_and_fit_hhcf(all_edges)

        # Line leading edge HHCF
        (self.image.Lines_leading_edges_HHCF_fit,
         self.image.Lines_leading_edges_HHCF,
         self.image.Lines_leading_edges_HHCF_parameters) = self.calculate_and_fit_hhcf(leading_edges)

        # Line trailing edge HHCF
        (self.image.Lines_trailing_edges_HHCF_fit,
         self.image.Lines_trailing_edges_HHCF,
         self.image.Lines_trailing_edges_HHCF_parameters) = self.calculate_and_fit_hhcf(trailing_edges)

        #print(self.image.LW_HHCF_parameters)