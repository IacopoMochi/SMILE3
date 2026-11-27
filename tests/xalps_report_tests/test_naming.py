import datetime

import pytest

from xalps_report.naming import group_by_pitch, parse_file_name, scan_folder


def test_parse_standard_name():
    info = parse_file_name('/data/xil220901g-d12-p32-2.tif')
    assert (info.date_code, info.run, info.dose, info.pitch, info.index, info.extra) == \
        ('220901', 'g', 12, 32, 2, '')
    assert info.exposure_id == 'xil220901g'
    assert info.date == datetime.date(2022, 9, 1)
    assert info.file_name == 'xil220901g-d12-p32-2.tif'
    assert info.field_label == 'd12'


@pytest.mark.parametrize('name', ['xil220901g-d1-p32-1.tif', 'XIL220901G-D01-P032-1.TIFF'])
def test_parse_accepts_digit_count_and_case_variants(name):
    info = parse_file_name(name)
    assert (info.dose, info.pitch, info.index, info.run) == (1, 32, 1, 'g')


def test_parse_keeps_extra_tag_segments_in_the_field():
    info = parse_file_name('xil220901g-d3-p32-s4-1.tif')
    assert (info.dose, info.pitch, info.index, info.extra) == (3, 32, 1, 's4')
    assert info.field_key != parse_file_name('xil220901g-d3-p32-s2-1.tif').field_key


@pytest.mark.parametrize('name', [
    'xil220901-d12-p32-1.tif',        # missing run letter
    'xil22091g-d12-p32-1.tif',        # 5-digit date
    'xil220901g_d12_f32_1.tif',       # other separator / field naming
    'xil220901g-d12-p32.tif',         # missing image number
    'xil220901g-d12-p32-1.png',       # not a TIFF
    'random.tif',
])
def test_parse_rejects_other_names(name):
    assert parse_file_name(name) is None


def test_invalid_date_code_still_parses():
    info = parse_file_name('xil221399a-d1-p40-1.tif')
    assert info is not None and info.date is None


def test_group_by_pitch_sorts_pitches_doses_and_images():
    names = ['xil220901g-d10-p40-1.tif', 'xil220901g-d2-p32-2.tif', 'xil220901g-d2-p40-1.tif',
             'xil220901g-d2-p32-1.tif', 'xil220901g-d10-p32-1.tif']
    grouped = group_by_pitch([parse_file_name(n) for n in names])
    assert list(grouped) == [32, 40]
    assert [f.dose for f in grouped[32]] == [2, 10]          # numeric, not text, order
    assert [i.index for i in grouped[32][0].images] == [1, 2]
    assert [f.dose for f in grouped[40]] == [2, 10]


def test_scan_folder_splits_recognized_and_unrecognized(tmp_path):
    for name in ['xil220901g-d1-p32-1.tif', 'xil220901g-d1-p32-1.txt', 'notes.tif', 'sub']:
        (tmp_path / name).mkdir() if name == 'sub' else (tmp_path / name).write_bytes(b'')
    (tmp_path / 'sub' / 'xil220901g-d2-p32-1.tif').write_bytes(b'')
    recognized, unrecognized = scan_folder(str(tmp_path))
    assert [i.file_name for i in recognized] == ['xil220901g-d1-p32-1.tif']
    assert unrecognized == ['notes.tif']
