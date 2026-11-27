"""
X-ALPS SEM report companion for SMILE.

Interactive (default):
    python -m xalps_report [IMAGE_FOLDER]

Unattended, e.g. to re-run a report with saved parameters (all images of the folder,
parameters from a preset saved by the interactive mode or found in a previous report
folder as smile_parameters.json):
    python -m xalps_report IMAGE_FOLDER --batch --preset smile_parameters.json [--output DIR]

Run from the SMILE repository root (or with it on PYTHONPATH).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import os
import sys

if sys.platform == 'darwin':
    os.environ.pop('DISPLAY', None)  # as in app/main.py: XQuartz's DISPLAY confuses Qt's plugin loader

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from PyQt6 import QtWidgets  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='python -m xalps_report', description=__doc__.split('\n\n')[0])
    parser.add_argument('folder', nargs='?', help='folder of X-ALPS SEM images')
    parser.add_argument('--batch', action='store_true', help='analyse all images without the GUI')
    parser.add_argument('--preset', help='SMILE parameter preset (JSON) for --batch')
    parser.add_argument('--output', help='report output folder (default: <folder>/xalps_report)')
    parser.add_argument('--operator', default='', help='operator name shown in the report')
    parser.add_argument('--no-pdf', action='store_true', help='do not write the PDF')
    parser.add_argument('--dose-table', help='dose table xil…_run_…_….dat (default: looked for one folder up)')
    parser.add_argument('--tool-factor', type=float, default=None,
                        help='dose on wafer = table dose × tool factor (default: 0.3)')
    args = parser.parse_args(argv)

    app = QtWidgets.QApplication(sys.argv[:1])
    if args.batch:
        if not args.folder:
            parser.error('--batch needs an image folder')
        return run_batch(args)

    from xalps_report.companion_window import CompanionWindow
    window = CompanionWindow(args.folder)
    window.show()
    return app.exec()


def run_batch(args) -> int:
    from xalps_report.dose_table import DEFAULT_TOOL_FACTOR, find_dose_tables, read_dose_table
    from xalps_report.naming import group_by_pitch, scan_folder
    from xalps_report.report_writer import ReportInfo, write_report
    from xalps_report.smile_bridge import (XalpsSmileWindow, load_parameter_preset, run_analysis,
                                           save_parameter_preset)

    images, unrecognized = scan_folder(args.folder)
    if unrecognized:
        print(f'Ignoring {len(unrecognized)} file(s) not following the X-ALPS naming convention')
    if not images:
        print(f'No X-ALPS SEM images in {args.folder}', file=sys.stderr)
        return 1

    exposures = sorted({info.exposure_id for info in images})
    candidates = [] if args.dose_table else find_dose_tables(args.folder, exposures[0] if len(exposures) == 1 else None)
    dose_path = args.dose_table or (candidates[0] if candidates else None)
    if len(candidates) > 1:
        print(f'{len(candidates)} dose tables found, using the first (choose another with --dose-table):')
        for path in candidates:
            print(f'  {path}')
    tool_factor = DEFAULT_TOOL_FACTOR if args.tool_factor is None else args.tool_factor
    dose_table = None
    if dose_path:
        try:
            dose_table = read_dose_table(dose_path, tool_factor)
            print(f'Dose table: {dose_path} (tool factor {tool_factor:g})')
            missing = sorted({info.dose for info in images} - set(dose_table.nominal))
            if missing:
                print(f'Dose numbers not in the dose table: {", ".join(f"d{n}" for n in missing)}')
        except (OSError, ValueError) as e:
            if args.dose_table:
                print(f'Cannot read dose table: {e}', file=sys.stderr)
                return 1
            print(f'Ignoring dose table: {e}')
    else:
        print('No dose table found: the report shows dose numbers only')

    window = XalpsSmileWindow()  # never shown
    default, per_pitch = load_parameter_preset(args.preset) if args.preset else (None, {})
    fallback = default or window.snapshot_parameters()
    plan = group_by_pitch(images)
    parameters_by_pitch = {pitch: per_pitch.get(pitch, fallback) for pitch in plan}

    exposure = '_'.join(sorted({info.exposure_id for info in images}))
    output_root = args.output or os.path.join(args.folder, 'xalps_report')
    output_folder = os.path.join(output_root, f'{exposure}_{_dt.datetime.now():%Y%m%d-%H%M%S}')

    result = run_analysis(window, plan, parameters_by_pitch, os.path.join(output_folder, 'snapshots'),
                          progress=lambda done, text: print(f'[{done}/{len(images)}] {text}'))
    save_parameter_preset(os.path.join(output_folder, 'smile_parameters.json'), fallback, per_pitch)
    info = ReportInfo(title=f'X-ALPS exposure {exposure.replace("_", ", ")}', operator=args.operator,
                      source_folder=os.path.abspath(args.folder), dose_table=dose_table)
    paths = write_report(result, info, output_folder, f'{exposure}_report', write_pdf=not args.no_pdf)

    for image in (image for pitch in result.pitches for image in pitch.images if not image.processed):
        print(f'NOT PROCESSED {image.info.file_name}: {"; ".join(image.errors)}')
    for kind, path in paths.items():
        print(f'{kind}: {path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
