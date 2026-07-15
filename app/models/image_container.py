from app.processors.image_loader import ImageLoader
from app.processors.image_processors import PreProcessor, EdgeDetector, MetricCalculator, PostProcessor, MultiTaper
from app.utils.edge_fit_diagnostics import save_edge_fit_diagnostic_plots


class Image:
    """
    A container class to represent and process an image with methods for loading, preprocessing,
    edge detection, and metric calculation. The actual functionality is delegated to various
    helper classes.
    """

    def __init__(self, id, path, file_name):
        self.zero_mean_leading_edge_profiles = None
        self.zero_mean_trailing_edge_profiles = None
        self.LWR_PSD = None
        self.LWR_PSD_fit_parameters = None
        self.LWR_PSD_fit = None
        self.LWR_PSD_fit_unbiased = None
        self.LWR_PSD_unbiased = None
        self.LWR_3s = None
        self.LWR = None
        self.LWR_fit_parameters = None
        self.LWR_fit = None
        self.LWR_fit_unbiased = None
        self.LWR_unbiased = None
        self.unbiased_LWR = None
        self.unbiased_LWR_fit = None
        self.biased_LWR = None
        self.standard_LWR = None

        self.LER_PSD = None
        self.LER_PSD_fit_parameters = None
        self.LER_PSD_fit = None
        self.LER_PSD_fit_unbiased = None
        self.LER_PSD_unbiased = None
        self.LER_3s = None
        self.LER = None
        self.LER_fit_parameters = None
        self.LER_fit = None
        self.LER_fit_unbiased = None
        self.LER_unbiased = None
        self.unbiased_LER = None
        self.unbiased_LER_fit = None
        self.biased_LER = None
        self.standard_LER = None

        self.LER_Leading_PSD = None
        self.LER_Leading_PSD_fit_parameters = None
        self.LER_Leading_PSD_fit = None
        self.LER_Leading_PSD_fit_unbiased = None
        self.LER_Leading_PSD_unbiased = None
        self.LER_Leading_3s = None
        self.LER_Leading = None
        self.LER_Leading_fit_parameters = None
        self.LER_Leading_fit = None
        self.LER_Leading_fit_unbiased = None
        self.LER_Leading_unbiased = None
        self.unbiased_LER_Leading = None
        self.unbiased_LER_Leading_fit = None
        self.biased_LER_Leading = None
        self.standard_LER_Leading = None

        self.LER_Trailing_PSD = None
        self.LER_Trailing_PSD_fit_parameters = None
        self.LER_Trailing_PSD_fit = None
        self.LER_Trailing_PSD_fit_unbiased = None
        self.LER_Trailing_PSD_unbiased = None
        self.LER_Trailing_3s = None
        self.LER_Trailing = None
        self.LER_Trailing_fit_parameters = None
        self.LER_Trailing_fit = None
        self.LER_Trailing_fit_unbiased = None
        self.LER_Trailing_unbiased = None
        self.unbiased_LER_Trailing = None
        self.unbiased_LER_Trailing_fit = None
        self.biased_LER_Trailing = None
        self.standard_LER_Trailing = None
        self.LW_HHCF = None
        self.LW_HHCF_fit = None
        self.LW_HHCF_parameters = None
        self.Lines_edge_HHCF = None
        self.Lines_edge_HHCF_fit = None
        self.Lines_edge_HHCF_parameters = None
        self.Leading_edge_HHCF = None
        self.Leading_edge_HHCF_fit = None
        self.Leading_edge_HHCF_parameters = None
        self.Trailing_edge_HHCF = None
        self.Trailing_edge_HHCF_fit = None
        self.Trailing_edge_HHCF_parameters = None

        self.consolidated_leading_edges = None
        self.consolidated_trailing_edges = None
        self.pitch_estimate = None
        self.parameters = None
        self.leading_edges = None
        self.trailing_edges = None
        self.initial_leading_edges = None
        self.initial_trailing_edges = None
        self.number_of_lines = None
        self.critical_dimension = None
        self.critical_dimension_std_estimate = None
        self.critical_dimension_estimate = None
        self.pixel_size = None
        self.metrics = None
        self.processed_image = None
        self.selected_image = True
        self.intensity_histogram = None
        self.intensity_values = None
        self.intensity_histogram_low = None
        self.intensity_histogram_high = None
        self.intensity_histogram_medium = None

        self.file_name = file_name
        self.folder = path
        self.frequency = None
        self.distance = None
        self.id = id
        self.selected = True
        self.processed = False
        self.image = None

        # store original values to restore after additional operations on consolidated edges
        self.basic_consolidated_leading_edges = None
        self.basic_consolidated_trailing_edges = None
        self.basic_zero_mean_leading_edge_profiles = None
        self.basic_zero_mean_trailing_edge_profiles = None

        # caches
        self.post_processing_cache = None
        self.multi_taper_cache = None

        # fit data for the middle row of the central line, captured during find_edges()
        self.edge_fit_diagnostics = None

    def load_image(self) -> None:
        """
        A method that calls ImageLoader class for loading the image and rotates it.
        """

        image_loader = ImageLoader(self.folder, self.file_name)
        self.image, self.pixel_size = image_loader.load_image()

    def pre_processing(self) -> None:
        """
        A method that calls PreProcessing class for preprocessing images, including cropping, rotating, and normalizing.
        """

        pre_processor = PreProcessor(self)
        pre_processor.remove_brightness_gradient()
        pre_processor.normalize_image()
        pre_processor.calculate_histogram_parameters()

    def find_edges(self) -> None:
        """
        A method that calls EdgeDetector class for detecting and analyzing edges in an image.
        """

        edge_detector = EdgeDetector(self)
        edge_detector.find_edges()

        # Newly detected edges invalidate any previously cached post-processing/multi-taper
        # results (e.g. from a prior threshold), otherwise post_processing()/multi_taper()
        # would silently restore stale, pre-recalibration edges instead of recomputing them.
        self.post_processing_cache = None
        self.multi_taper_cache = None

    def save_edge_fit_diagnostics(self) -> None:
        """
        Saves a PNG diagnostic plot of the edge fit for the middle row of the central line,
        for each edge type ("leading"/"trailing") found by find_edges().
        """

        save_edge_fit_diagnostic_plots(self)

    def calculate_metrics(self, use_multi_taper: bool = False, taper_function: str = 'Slepian',
                           number_of_tapers: int = 4) -> None:
        """
        A method that calls MetricCalculator for calculating the metrics of the image.

        Args:
            use_multi_taper (bool): If True, PSD estimates use the multitaper method.
            taper_function (str): Taper family to use when use_multi_taper is True.
            number_of_tapers (int): Number of tapers (Kmax) to use when use_multi_taper is True.
        """

        metric_calculator = MetricCalculator(self)
        metric_calculator.setup_frequency()
        metric_calculator.calculate_metrics(use_multi_taper, taper_function, number_of_tapers)

    def post_processing(self, use_post_processing=False):
        """
        A method that calls PostProcessing class for calculating post-process consolidated edges.

        Args:
            use_post_processing (bool): Flag to determine if post-processing should be applied.
                                    Defaults to False.
        """

        post_processor = PostProcessor(self)
        post_processor.post_processing(use_post_processing)

    def multi_taper(self, use_multi_taper=False):
        """
        A method that calls MultiTaper class for calculating consolidated edges in multi-taper process.

        Args:
            use_multi_taper (bool): Flag to determine if multi-taper processing should be applied.
                                    Defaults to False.
        """

        multi_taper = MultiTaper(self)
        multi_taper.multi_taper(use_multi_taper)
