"""
X-ALPS exposure dose tables.

The exposure tool writes, usually one folder up from the SEM image folder, a text file

    xil<yymmdd><run>_run_<######>_<######>.dat

with a table of the exposed fields:

    F    D    X    Y    MASK Z    Shutter (ms)
    1    12.5 ...

The first column (F) is the dose number used in the image file names (``-d<F>-``), the
second (D) the nominal dose in mJ/cm^2. The dose delivered on the wafer is D times the
tool factor (default 0.3).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

DEFAULT_TOOL_FACTOR = 0.3

_FILE_PATTERN = re.compile(r'^(?P<exposure>xil\w+?)_run_\w+\.dat$', re.IGNORECASE)


@dataclass
class DoseTable:
    """Nominal dose (mJ/cm^2, before the tool factor) per dose number."""

    path: str
    nominal: dict[int, float] = field(default_factory=dict)
    tool_factor: float = DEFAULT_TOOL_FACTOR

    @property
    def file_name(self) -> str:
        return os.path.basename(self.path)

    @property
    def exposure_id(self) -> str | None:
        """Exposure the file belongs to, e.g. 'xil220901g', from its name."""
        match = _FILE_PATTERN.match(self.file_name)
        return match['exposure'].lower() if match else None

    def dose(self, number: int) -> float | None:
        """Dose in mJ/cm^2 (tool factor applied) of dose number, or None if not in the table."""
        nominal = self.nominal.get(number)
        return None if nominal is None else nominal * self.tool_factor


def read_dose_table(path: str, tool_factor: float = DEFAULT_TOOL_FACTOR) -> DoseTable:
    """
    Reads a dose table file.

    Lines before the header (the line starting with the column names 'F' and 'D') are
    ignored, as are lines after it whose first two columns are not numbers.

    Raises:
        ValueError: if the file has no header or no dose rows.
    """

    with open(path, encoding='utf-8', errors='replace') as f:
        lines = f.read().splitlines()

    header = next((i for i, line in enumerate(lines) if line.split()[:2] == ['F', 'D']), None)
    if header is None:
        raise ValueError(f'{os.path.basename(path)}: no "F  D  X  Y ..." header line')

    nominal = {}
    for line in lines[header + 1:]:
        columns = line.split()
        if len(columns) < 2:
            continue
        try:
            number, dose = int(float(columns[0])), float(columns[1])
        except ValueError:
            continue
        nominal[number] = dose
    if not nominal:
        raise ValueError(f'{os.path.basename(path)}: no dose rows below the header')
    return DoseTable(path=path, nominal=nominal, tool_factor=tool_factor)


def find_dose_tables(image_folder: str, exposure_id: str | None = None) -> list[str]:
    """
    Candidate dose tables of an image folder, best first: those in the folder one level
    up, or else in the image folder itself. With exposure_id ('xil261109a'), files of that
    exposure come first, plain ``<exposure>_run_…`` names before tagged ones such as
    ``<exposure>_offset_0_g160_run_…``, and the most recent run first within each.
    """

    candidates = []
    for folder in (os.path.dirname(os.path.abspath(image_folder)), image_folder):
        try:
            names = os.listdir(folder)
        except OSError:
            continue
        candidates = [os.path.join(folder, n) for n in names if _FILE_PATTERN.match(n)]
        if candidates:
            break

    def rank(path: str) -> tuple:
        exposure = _FILE_PATTERN.match(os.path.basename(path))['exposure'].lower()
        target = (exposure_id or '').lower()
        return (not (target and exposure.startswith(target)), exposure != target, _reversed(os.path.basename(path)))

    return sorted(candidates, key=rank)


def find_dose_table(image_folder: str, exposure_id: str | None = None) -> str | None:
    """The best candidate of find_dose_tables, or None if there is none."""
    candidates = find_dose_tables(image_folder, exposure_id)
    return candidates[0] if candidates else None


def _reversed(text: str) -> tuple:
    """Sort key ordering text in descending order."""
    return tuple(-ord(c) for c in text)
