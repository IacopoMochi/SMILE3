import pytest

pytest.importorskip('PyQt6')

from xalps_report.dose_table import DoseTable
from xalps_report.naming import group_by_pitch, parse_file_name
from xalps_report.report_writer import dose_to_size
from xalps_report.smile_bridge import FieldResult, PitchResult


def _pitch(cd_by_dose: dict[int, float | None], pitch: int = 32) -> PitchResult:
    names = [f'xil220901g-d{d}-p{pitch}-1.tif' for d in cd_by_dose]
    result = PitchResult(pitch)
    for group in group_by_pitch([parse_file_name(n) for n in names])[pitch]:
        cd = cd_by_dose[group.dose]
        result.fields.append(FieldResult(group, average={} if cd is None else {'critical_dimension_estimate': cd}))
    return result


def test_interpolates_between_bracketing_doses_in_mj():
    table = DoseTable('x.dat', {1: 10, 2: 20, 3: 30})          # x 0.3 -> 3, 6, 9 mJ/cm2
    estimate = dose_to_size(_pitch({1: 12, 2: 15, 3: 18}), table)
    assert estimate.unit == 'mJ/cm²' and estimate.target_cd == 16
    assert estimate.value == pytest.approx(6 + 3 / 3)          # 16 nm is 1/3 of the way from 15 to 18
    assert not estimate.extrapolated


def test_decreasing_cd_and_dose_numbers_without_table():
    estimate = dose_to_size(_pitch({1: 20, 3: 12}))
    assert estimate.unit == 'd#'
    assert estimate.value == pytest.approx(2.0)


def test_extrapolates_from_nearest_points_and_flags_it():
    estimate = dose_to_size(_pitch({1: 10, 2: 12, 3: 14}))
    assert estimate.extrapolated
    assert estimate.value == pytest.approx(4.0)


def test_needs_two_doses_with_a_cd():
    assert dose_to_size(_pitch({1: 15, 2: None})) is None


def test_falls_back_to_dose_numbers_if_table_misses_a_dose():
    assert dose_to_size(_pitch({1: 12, 2: 20}), DoseTable('x.dat', {1: 10})).unit == 'd#'
