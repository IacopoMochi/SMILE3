import pytest

from xalps_report.dose_table import DEFAULT_TOOL_FACTOR, find_dose_table, find_dose_tables, read_dose_table

_TABLE = """X-ALPS exposure log
Mask: XIL-32
F    D    X    Y    MASK Z    Shutter (ms)
1\t10.0\t0.0\t0.0\t1.25\t120
2    12.5    1.0    0.0    1.25    150
10   40     9.0    0.0    1.25    480

end of table
"""


def test_read_dose_table_applies_tool_factor(tmp_path):
    path = tmp_path / 'xil220901g_run_000123_101500.dat'
    path.write_text(_TABLE)
    table = read_dose_table(str(path))
    assert table.tool_factor == DEFAULT_TOOL_FACTOR == 0.3
    assert table.nominal == {1: 10.0, 2: 12.5, 10: 40.0}
    assert table.dose(2) == pytest.approx(3.75)
    assert table.dose(3) is None
    assert table.exposure_id == 'xil220901g'
    table.tool_factor = 1.0
    assert table.dose(10) == 40.0


def test_read_dose_table_without_header_fails(tmp_path):
    path = tmp_path / 'xil220901g_run_000123_101500.dat'
    path.write_text('1 10\n2 12\n')
    with pytest.raises(ValueError):
        read_dose_table(str(path))


def test_find_dose_table_one_folder_up_prefers_exposure(tmp_path):
    images = tmp_path / 'sem'
    images.mkdir()
    for name in ['xil220901g_run_000123_101500.dat', 'xil220901h_run_000124_111500.dat', 'other.dat']:
        (tmp_path / name).write_text(_TABLE)
    assert find_dose_table(str(images), 'xil220901g').endswith('xil220901g_run_000123_101500.dat')
    assert find_dose_table(str(images), 'xil220901z').endswith('xil220901h_run_000124_111500.dat')


def test_find_dose_table_falls_back_to_image_folder(tmp_path):
    images = tmp_path / 'sem'
    images.mkdir()
    assert find_dose_table(str(images)) is None
    (images / 'xil220901g_run_000123_101500.dat').write_text(_TABLE)
    assert find_dose_table(str(images)).endswith('xil220901g_run_000123_101500.dat')


def test_find_dose_tables_ranks_plain_exposure_name_and_latest_run_first(tmp_path):
    images = tmp_path / 'sem'
    images.mkdir()
    names = ['xil261114a_offset_p20_g152_run_103041_616977.dat', 'xil261114a_run_090000_000001.dat',
             'xil261114a_run_100000_000002.dat', 'xil261113c_run_150126_119910.dat']
    for name in names:
        (tmp_path / name).write_text(_TABLE)
    ranked = [p.rsplit("/", 1)[1] for p in find_dose_tables(str(images), "xil261114a")]
    assert ranked == ['xil261114a_run_100000_000002.dat', 'xil261114a_run_090000_000001.dat',
                      'xil261114a_offset_p20_g152_run_103041_616977.dat', 'xil261113c_run_150126_119910.dat']
