"""
Parsing and grouping of X-ALPS SEM image file names.

X-ALPS SEM images follow the convention

    xil<yymmdd><run>-d<dose>-p<pitch>-<index>.tif

e.g. ``xil220901g-d12-p32-2.tif``:

    220901  exposure date (yymmdd)          -> 2022-09-01
    g       letter identifying the exposure run on that date
    d12     exposure dose number
    p32     nominal line pitch in nm
    2       SEM image number; numbers > 1 are additional images of the same field

Dose and pitch are usually written with two digits, but any number of digits is
accepted (``d1``, ``d013``). Optional extra tag segments between the pitch and the
image number (e.g. the ``-s4`` of simulated data sets, ``xil220901g-d3-p32-s4-1.tif``)
are tolerated; they are kept in ``ImageInfo.extra`` and treated as part of the field,
so images that only differ by such a tag are never averaged together.
"""
from __future__ import annotations

import datetime as _dt
import os
import re
from collections import OrderedDict
from dataclasses import dataclass, field

IMAGE_EXTENSIONS = ('.tif', '.tiff')

_NAME_PATTERN = re.compile(
    r'^xil(?P<date>\d{6})(?P<run>[a-z])'
    r'-d(?P<dose>\d+)'
    r'-p(?P<pitch>\d+)'
    r'(?P<extra>(?:-[a-z][a-z0-9]*)*)'
    r'-(?P<index>\d+)'
    r'\.tiff?$',
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ImageInfo:
    """Information encoded in an X-ALPS SEM image file name."""

    path: str
    date_code: str          # 'yymmdd' as written in the file name
    run: str                # exposure run letter (lower case)
    dose: int
    pitch: int              # nominal pitch, nm
    index: int              # SEM image number within the field
    extra: str = ''         # optional extra tag segments, e.g. 's4' (without leading '-')

    @property
    def file_name(self) -> str:
        return os.path.basename(self.path)

    @property
    def folder(self) -> str:
        return os.path.dirname(self.path)

    @property
    def exposure_id(self) -> str:
        """Wafer exposure identifier, e.g. 'xil220901g'."""
        return f"xil{self.date_code}{self.run}"

    @property
    def date(self) -> _dt.date | None:
        """Exposure date, or None if the yymmdd code is not a valid calendar date."""
        try:
            return _dt.datetime.strptime(self.date_code, '%y%m%d').date()
        except ValueError:
            return None

    @property
    def field_key(self) -> tuple:
        """Images sharing this key were taken on the same exposed field."""
        return self.exposure_id, self.pitch, self.dose, self.extra

    @property
    def field_label(self) -> str:
        """Short label of the field, e.g. 'd12' or 'd12 s4'."""
        return f"d{self.dose}" + (f" {self.extra.replace('-', ' ')}" if self.extra else '')


def parse_file_name(path: str) -> ImageInfo | None:
    """
    Parses an X-ALPS SEM file name.

    Args:
        path: File path or bare file name.

    Returns:
        The parsed ImageInfo, or None if the name does not follow the X-ALPS convention.
    """

    match = _NAME_PATTERN.match(os.path.basename(path))
    if match is None:
        return None
    return ImageInfo(
        path=path,
        date_code=match['date'],
        run=match['run'].lower(),
        dose=int(match['dose']),
        pitch=int(match['pitch']),
        index=int(match['index']),
        extra=match['extra'].lstrip('-').lower(),
    )


@dataclass
class FieldGroup:
    """All SEM images taken on one exposed field (same exposure, pitch, dose)."""

    images: list[ImageInfo] = field(default_factory=list)

    @property
    def first(self) -> ImageInfo:
        return self.images[0]

    @property
    def label(self) -> str:
        return self.first.field_label

    @property
    def dose(self) -> int:
        return self.first.dose


def scan_folder(folder: str) -> tuple[list[ImageInfo], list[str]]:
    """
    Lists the TIFF files directly inside folder (subfolders are not scanned).

    Returns:
        (recognized, unrecognized): parsed X-ALPS images sorted by pitch, dose and image
        number, and the names of TIFF files that do not follow the naming convention.
    """

    recognized, unrecognized = [], []
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith(IMAGE_EXTENSIONS) or name.startswith('.'):
            continue
        info = parse_file_name(os.path.join(folder, name))
        if info is None:
            unrecognized.append(name)
        else:
            recognized.append(info)
    recognized.sort(key=_sort_key)
    return recognized, unrecognized


def group_by_pitch(images: list[ImageInfo]) -> 'OrderedDict[int, list[FieldGroup]]':
    """
    Groups images by nominal pitch, then by field (dose), both in ascending order.

    Returns:
        OrderedDict mapping pitch -> list of FieldGroup sorted by dose; the images of each
        field are sorted by image number.
    """

    fields: dict[tuple, FieldGroup] = {}
    for info in sorted(images, key=_sort_key):
        fields.setdefault(info.field_key, FieldGroup()).images.append(info)

    by_pitch: OrderedDict[int, list[FieldGroup]] = OrderedDict()
    for key in sorted(fields, key=lambda k: (k[1], k[2], k[0], k[3])):
        by_pitch.setdefault(key[1], []).append(fields[key])
    return by_pitch


def _sort_key(info: ImageInfo) -> tuple:
    return info.pitch, info.dose, info.exposure_id, info.extra, info.index
