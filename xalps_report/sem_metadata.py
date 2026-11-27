"""
Reads the optional Hitachi SEM sidecar file (<image name>.txt, '[SemImageFile]' INI-like
format) that the X-ALPS SEM writes next to each TIFF, to show acquisition conditions in
the report. Missing or unreadable sidecars are silently ignored.
"""
from __future__ import annotations

import os
import re

# Sidecar keys shown in the report, with their display labels
REPORTED_KEYS = {
    'InstructName': 'SEM',
    'Date': 'Acquisition date',
    'AcceleratingVoltage': 'Accelerating voltage',
    'DecelerationVoltage': 'Deceleration voltage',
    'Magnification': 'Magnification',
    'PixelSize': 'Pixel size (nm)',
    'DataSize': 'Image size (px)',
    'SignalName': 'Signal',
    'WorkingDistance': 'Working distance',
    'EmissionCurrent': 'Emission current',
    'ScanSpeed': 'Scan speed',
}

_NUMBER_WITH_UNIT = re.compile(r'^\s*(?P<number>[-+]?\d+(?:\.\d+)?)\s*(?P<unit>[^\d\s].*)?$')


def read_sidecar(image_path: str) -> dict[str, str]:
    """
    Returns the key/value pairs of the sidecar file of image_path, or {} if there is none.
    """

    sidecar = os.path.splitext(image_path)[0] + '.txt'
    if not os.path.isfile(sidecar):
        return {}
    values = {}
    try:
        with open(sidecar, encoding='latin-1') as f:
            for line in f:
                key, sep, value = line.partition('=')
                if sep and not key.startswith(('[', ';', '#')):
                    values[key.strip()] = value.strip()
    except OSError:
        return {}
    return values


def summarize_acquisition(image_paths: list[str]) -> dict[str, str]:
    """
    Summarizes the reported sidecar keys over a set of images: a single value when all
    images agree, otherwise the distinct values joined by ' / '.
    """

    collected: dict[str, list[str]] = {}
    for path in image_paths:
        sidecar = read_sidecar(path)
        for key, label in REPORTED_KEYS.items():
            value = sidecar.get(key)
            if value and value not in collected.setdefault(label, []):
                collected[label].append(value)
    return {label: _summarize_values(values) for label, values in collected.items() if values}


def _summarize_values(values: list[str]) -> str:
    """'v' if all equal; 'min – max unit' for numbers sharing a unit; else the values joined."""

    if len(values) == 1:
        return values[0]
    parsed = [_NUMBER_WITH_UNIT.match(value) for value in values]
    if all(parsed) and len({match['unit'] for match in parsed}) == 1:
        numbers = [float(match['number']) for match in parsed]
        unit = parsed[0]['unit']
        return f"{min(numbers):g} – {max(numbers):g}{' ' + unit if unit else ''}"
    return ' / '.join(values) if len(values) <= 3 else f"{' / '.join(values[:3])} / … ({len(values)} values)"
