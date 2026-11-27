"""
Writes the X-ALPS analysis report from the results collected by smile_bridge.run_analysis:

    <name>.html   self-contained report (images embedded), for viewing and sharing
    <name>.pdf    the same content laid out for A4, for archiving
    <name>.xlsx   every metric of every image and field, plus the parameters per pitch
    snapshots/    the PNG snapshots shown in the report
"""
from __future__ import annotations

import base64
import datetime as _dt
import html
import os
import re
import subprocess
from dataclasses import dataclass, field

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from xalps_report.dose_table import DoseTable
from xalps_report.naming import FieldGroup
from xalps_report.sem_metadata import summarize_acquisition
from xalps_report.snapshots import LEADING_EDGE_COLOR, TRAILING_EDGE_COLOR
from xalps_report.smile_bridge import METRICS, METRICS_BY_KEY, DEFAULT_REPORT_METRICS, PitchResult, RunResult

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class ReportInfo:
    title: str
    operator: str = ''
    notes: str = ''
    source_folder: str = ''
    metrics: tuple[str, ...] = DEFAULT_REPORT_METRICS
    dose_table: DoseTable | None = None   # dose number -> mJ/cm^2; None: dose numbers only
    generated: _dt.datetime = field(default_factory=lambda: _dt.datetime.now().replace(microsecond=0))


def write_report(result: RunResult, info: ReportInfo, output_folder: str, base_name: str,
                 write_pdf: bool = True) -> dict[str, str]:
    """
    Writes the report files into output_folder (which must already contain the snapshots
    referenced by result, normally in output_folder/snapshots).

    Returns:
        Mapping of 'html', 'xlsx' and (if written) 'pdf' to the file paths.
    """

    os.makedirs(output_folder, exist_ok=True)
    charts = {}
    for pitch_result in result.pitches:
        chart_path = os.path.join(output_folder, 'snapshots', f'dose_curves_p{pitch_result.pitch}.png')
        if _render_dose_chart(pitch_result, chart_path, info.dose_table):
            charts[pitch_result.pitch] = chart_path

    paths = {'html': os.path.join(output_folder, base_name + '.html'),
             'xlsx': os.path.join(output_folder, base_name + '.xlsx')}
    with open(paths['html'], 'w', encoding='utf-8') as f:
        f.write(_build_html(result, info, charts, output_folder, for_pdf=False))
    write_workbook(result, info, paths['xlsx'])
    if write_pdf:
        paths['pdf'] = os.path.join(output_folder, base_name + '.pdf')
        _write_pdf(_build_html(result, info, charts, output_folder, for_pdf=True), output_folder, paths['pdf'])
    return paths


# ---------------------------------------------------------------------------------------
# Dose to size
# ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class DoseToSize:
    """Dose at which the field CD equals half the nominal pitch."""

    value: float
    unit: str               # 'mJ/cm²', or 'd#' (dose number) without a dose table
    target_cd: float        # nm, nominal pitch / 2
    extrapolated: bool      # target CD outside the measured CD range

    @property
    def text(self) -> str:
        value = f'{self.value:.3g} mJ/cm²' if self.unit == 'mJ/cm²' else f'd{self.value:.2f}'
        return value + (' (extrapolated)' if self.extrapolated else '')


def dose_to_size(pitch_result: PitchResult, dose_table: DoseTable | None = None) -> DoseToSize | None:
    """
    Dose to size of one pitch: the dose where the field CD equals half the nominal pitch,
    by linear interpolation of the field CDs between the two neighbouring doses that
    bracket it (the first crossing in dose order). If no pair brackets it, the line
    through the two measured doses closest in CD is extrapolated, and flagged.

    Doses are in mJ/cm² when the dose table covers every field used, else dose numbers.
    Fields measured at the same dose are averaged. Returns None with fewer than two
    distinct doses with a CD.
    """

    fields = [f for f in pitch_result.fields if f.average.get('critical_dimension_estimate') is not None]
    doses = [_dose_value(dose_table, f.group.dose) for f in fields]
    unit = 'mJ/cm²'
    if None in doses:
        doses, unit = [float(f.group.dose) for f in fields], 'd#'
    by_dose: dict[float, list[float]] = {}
    for f, dose in zip(fields, doses):
        by_dose.setdefault(dose, []).append(f.average['critical_dimension_estimate'])
    points = sorted((dose, sum(cds) / len(cds)) for dose, cds in by_dose.items())
    if len(points) < 2:
        return None

    target = pitch_result.pitch / 2
    for (d0, cd0), (d1, cd1) in zip(points, points[1:]):
        if min(cd0, cd1) <= target <= max(cd0, cd1) and cd0 != cd1:
            return DoseToSize(d0 + (target - cd0) * (d1 - d0) / (cd1 - cd0), unit, target, False)
        if cd0 == cd1 == target:
            return DoseToSize(d0, unit, target, False)

    (d0, cd0), (d1, cd1) = sorted(sorted(points, key=lambda p: abs(p[1] - target))[:2])
    if cd0 == cd1:
        return None
    return DoseToSize(d0 + (target - cd0) * (d1 - d0) / (cd1 - cd0), unit, target, True)


# ---------------------------------------------------------------------------------------
# Excel
# ---------------------------------------------------------------------------------------

def write_workbook(result: RunResult, info: ReportInfo, path: str) -> None:
    image_rows, field_rows = [], []
    for pitch_result in result.pitches:
        for field_result in pitch_result.fields:
            group = field_result.group
            field_rows.append({
                'Pitch (nominal, nm)': pitch_result.pitch, 'Dose #': group.dose,
                'Dose (mJ/cm²)': _dose_value(info.dose_table, group.dose), 'Field': group.label,
                'Exposure': group.first.exposure_id, 'Images': len(group.images),
                'Processed images': len(field_result.processed_images),
                **_metric_columns(field_result.average), 'Note': field_result.note,
            })
            for image in field_result.images:
                image_rows.append({
                    'Pitch (nominal, nm)': pitch_result.pitch, 'Dose #': image.info.dose,
                    'Dose (mJ/cm²)': _dose_value(info.dose_table, image.info.dose), 'Field': group.label,
                    'Image #': image.info.index, 'File': image.info.file_name,
                    'Exposure': image.info.exposure_id, 'Processed': image.processed,
                    'Pixel size (nm)': image.pixel_size, **_metric_columns(image.metrics),
                    'Errors': '; '.join(image.errors),
                })

    dose_to_size_rows = []
    for pitch_result in result.pitches:
        estimate = dose_to_size(pitch_result, info.dose_table)
        if estimate:
            dose_to_size_rows.append({
                'Pitch (nominal, nm)': pitch_result.pitch, 'Target CD (nm)': estimate.target_cd,
                'Dose to size': estimate.value, 'Unit': estimate.unit, 'Extrapolated': estimate.extrapolated,
            })

    parameters = pd.DataFrame({f'Pitch {p.pitch} nm': pd.Series(p.parameters, dtype=object)
                               for p in result.pitches})
    about = pd.DataFrame({'Value': {
        'Title': info.title, 'Operator': info.operator, 'Notes': info.notes,
        'Source folder': info.source_folder, 'Generated': info.generated.isoformat(sep=' '),
        'SMILE version': _smile_version(), 'Incomplete run': result.cancelled,
        'Roughness values': '3 sigma, nm',
        **_dose_table_meta(info.dose_table),
    }})

    with pd.ExcelWriter(path, engine='xlsxwriter') as writer:
        pd.DataFrame(field_rows).to_excel(writer, sheet_name='Fields', index=False)
        pd.DataFrame(image_rows).to_excel(writer, sheet_name='Images', index=False)
        if dose_to_size_rows:
            pd.DataFrame(dose_to_size_rows).to_excel(writer, sheet_name='Dose to size', index=False)
        parameters.to_excel(writer, sheet_name='Parameters')
        about.to_excel(writer, sheet_name='Report')
        for sheet in writer.sheets.values():
            sheet.autofit()
            sheet.freeze_panes(1, 0)


def _dose_value(dose_table: DoseTable | None, number: int) -> float | None:
    return dose_table.dose(number) if dose_table else None


def _dose_table_meta(dose_table: DoseTable | None) -> dict[str, object]:
    if dose_table is None:
        return {'Dose table': 'none (dose numbers only)'}
    return {'Dose table': dose_table.path, 'Dose tool factor': dose_table.tool_factor}


def _field_dose_text(dose_table: DoseTable | None, group: FieldGroup) -> str:
    value = _dose_value(dose_table, group.dose)
    return '–' if value is None else f'{value:.3g}'


def _metric_columns(values: dict[str, float | None]) -> dict[str, float | None]:
    return {_column_title(metric.key): values.get(metric.key) for metric in METRICS}


def _column_title(key: str) -> str:
    metric = METRICS_BY_KEY[key]
    return f'{metric.label} ({metric.unit})' if metric.unit else metric.label


# ---------------------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------------------

def _render_dose_chart(pitch_result: PitchResult, path: str, dose_table: DoseTable | None = None) -> bool:
    """CD and roughness vs dose for one pitch. Returns False if there is nothing to plot."""

    fields = [f for f in pitch_result.fields if f.average]
    if len(fields) < 2:
        return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Plot against mJ/cm^2 when the dose table covers every field, else against dose numbers
    doses = [_dose_value(dose_table, f.group.dose) for f in fields]
    in_mj = None not in doses
    if not in_mj:
        doses = [f.group.dose for f in fields]

    figure = Figure(figsize=(8, 2.8), dpi=150, layout='constrained')
    FigureCanvasAgg(figure)
    cd_axes, roughness_axes = figure.subplots(1, 2)

    _plot_series(cd_axes, fields, doses, 'critical_dimension_estimate', 'CD', '#2a6fdb')
    estimate = dose_to_size(pitch_result, dose_table)
    if estimate and (estimate.unit == 'mJ/cm²') == in_mj:
        cd_axes.axhline(estimate.target_cd, color='#888888', linewidth=0.8, linestyle='--')
        cd_axes.plot([estimate.value], [estimate.target_cd], marker='D', markersize=6,
                     markerfacecolor='white', color='#1d1d1f', linestyle='none',
                     label=f'Dose to size {estimate.text}')
        cd_axes.legend(fontsize=8, frameon=False)
    cd_axes.set_ylabel('CD (nm)')
    cd_axes.set_title('CD vs dose', fontsize=10, loc='left')

    for key, label, color in (('unbiased_LWR_fit', 'LWR unbiased fit', '#2a6fdb'),
                              ('unbiased_LER_fit', 'LER unbiased fit', '#e0662b')):
        _plot_series(roughness_axes, fields, doses, key, label, color)
    roughness_axes.set_ylabel('3σ roughness (nm)')
    roughness_axes.set_title('Roughness vs dose', fontsize=10, loc='left')
    roughness_axes.legend(fontsize=8, frameon=False)

    for axes in (cd_axes, roughness_axes):
        axes.set_xlabel('Dose (mJ/cm²)' if in_mj else 'Dose (d#)')
        if not in_mj:
            axes.set_xticks(sorted(set(doses)))
        axes.tick_params(labelsize=8)
        axes.grid(True, color='#e6e6e6', linewidth=0.6)
        axes.set_axisbelow(True)
        for side in ('top', 'right'):
            axes.spines[side].set_visible(False)
    figure.savefig(path)
    return True


def _plot_series(axes, fields, doses, key, label, color) -> None:
    """Field values as a line, individual images as small dots behind it."""

    for f, dose in zip(fields, doses):
        values = [image.metrics.get(key) for image in f.processed_images]
        values = [v for v in values if v is not None]
        if len(values) > 1:
            axes.scatter([dose] * len(values), values, s=8, color=color, alpha=0.35, linewidths=0)
    field_values = [f.average.get(key) for f in fields]
    points = [(d, v) for d, v in zip(doses, field_values) if v is not None]
    if points:
        axes.plot(*zip(*points), marker='o', markersize=4, linewidth=1.5, color=color, label=label)


# ---------------------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------------------

_CSS = """
body { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; color: #1d1d1f;
       max-width: 1200px; margin: 24px auto; padding: 0 24px; font-size: 14px; line-height: 1.4; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 20px; margin: 36px 0 8px; padding-top: 12px; border-top: 2px solid #1d1d1f; }
h3 { font-size: 15px; margin: 20px 0 8px; }
.subtitle { color: #555; margin-bottom: 16px; }
.warning { background: #fff4e5; border-left: 4px solid #e0662b; padding: 8px 12px; margin: 12px 0; }
table { border-collapse: collapse; margin: 6px 0 12px; font-variant-numeric: tabular-nums; }
th, td { padding: 4px 10px; border-bottom: 1px solid #e3e3e3; text-align: right; white-space: nowrap; }
th { background: #f5f5f7; font-weight: 600; border-bottom: 1px solid #c8c8c8; }
td.text, th.text { text-align: left; }
td.error { color: #b3261e; text-align: left; white-space: normal; }
table.meta td, table.meta th { text-align: left; border: none; padding: 2px 16px 2px 0; background: none; }
table.meta th { color: #555; font-weight: 500; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 14px; }
figure { margin: 0; }
figure img { width: 100%; display: block; border-radius: 3px; background: #000; }
figcaption { font-size: 12px; color: #333; margin-top: 4px; }
figcaption .name { font-weight: 600; }
.chart { max-width: 820px; width: 100%; }
.legend { font-size: 12px; color: #555; }
details summary { cursor: pointer; font-weight: 600; margin: 16px 0 6px; }
@media print { h2 { break-before: page; } figure { break-inside: avoid; } body { margin: 0; } }
"""


def _build_html(result: RunResult, info: ReportInfo, charts: dict[int, str], output_folder: str,
                for_pdf: bool) -> str:
    """
    Builds the report HTML. With for_pdf the markup stays within what QTextDocument
    renders (tables instead of CSS grid, explicit image widths, relative image paths).
    """

    def image_src(path: str) -> str:
        if for_pdf:
            return html.escape(os.path.relpath(path, output_folder))
        with open(path, 'rb') as f:
            return 'data:image/png;base64,' + base64.b64encode(f.read()).decode('ascii')

    all_images = [image for pitch in result.pitches for image in pitch.images]
    exposures = sorted({image.info.exposure_id for image in all_images})
    dates = sorted({image.info.date for image in all_images if image.info.date})
    runs = sorted({image.info.run for image in all_images})
    acquisition = summarize_acquisition([image.info.path for image in all_images])
    metrics = [METRICS_BY_KEY[key] for key in info.metrics if key in METRICS_BY_KEY]

    parts = ['<!DOCTYPE html><html><head><meta charset="utf-8">',
             f'<title>{_e(info.title)}</title>']
    parts.append(f'<style>{_PDF_CSS if for_pdf else _CSS}</style></head><body>')
    parts.append(f'<h1>{_e(info.title)}</h1>')
    parts.append(f'<div class="subtitle">X-ALPS SEM analysis with SMILE · generated {info.generated:%Y-%m-%d %H:%M}</div>')
    if result.cancelled:
        parts.append('<p class="warning"><b>Incomplete:</b> the analysis was stopped before all selected '
                     'images were processed.</p>')

    meta = {
        'Exposure': ', '.join(exposures),
        'Exposure date': ', '.join(f'{d:%Y-%m-%d}' for d in dates),
        'Run': ', '.join(runs),
        'Pitches (nominal)': ', '.join(f'{p.pitch} nm' for p in result.pitches),
        'Images analysed': f'{sum(i.processed for i in all_images)} of {len(all_images)} selected',
        'Operator': info.operator,
        'Source folder': info.source_folder,
        'SMILE version': _smile_version(),
        **_dose_table_meta(info.dose_table),
        **acquisition,
    }
    parts.append(_meta_table(meta))
    if info.notes:
        parts.append(f'<h3>Notes</h3><p>{_e(info.notes).replace(chr(10), "<br>")}</p>')

    # Overview across pitches: one row per field
    parts.append('<h3>Summary — field values</h3>')
    parts.append('<p class="legend">One row per exposed field (pitch + dose). SMILE combines the edges of all '
                 'images of a field into one measurement. Roughness values are 3σ, in nm.</p>')
    parts.append(_field_table(result.pitches, metrics, with_pitch=True, dose_table=info.dose_table))

    estimates = {p.pitch: dose_to_size(p, info.dose_table) for p in result.pitches}
    if any(estimates.values()):
        parts.append('<h3>Dose to size</h3>')
        parts.append('<p class="legend">Dose at which the field CD equals half the nominal pitch, by linear '
                     'interpolation between the two neighbouring doses whose CDs bracket it; '
                     '<i>extrapolated</i> when the target CD lies outside the measured CD range.</p>')
        rows = [f'<tr><td align="right">{pitch}</td><td align="right">{pitch / 2:g}</td>'
                f'<td class="text">{_e(estimate.text) if estimate else "–"}</td></tr>'
                for pitch, estimate in estimates.items()]
        parts.append(_table('<th>Nominal<br>pitch</th><th>Target CD<br>(nm)</th><th class="text">Dose to size</th>',
                            rows))

    for pitch_result in result.pitches:
        parts.append(f'<h2>Pitch {pitch_result.pitch} nm</h2>')
        n_images = len(pitch_result.images)
        n_processed = sum(i.processed for i in pitch_result.images)
        parts.append(f'<div class="subtitle">{len(pitch_result.fields)} field(s), '
                     f'{n_processed} of {n_images} image(s) processed</div>')

        parts.append('<h3>Field values</h3>')
        parts.append(_field_table([pitch_result], metrics, with_pitch=False, dose_table=info.dose_table))
        if estimates.get(pitch_result.pitch):
            parts.append(f'<p><b>Dose to size</b> (CD = {pitch_result.pitch / 2:g} nm): '
                         f'{_e(estimates[pitch_result.pitch].text)}</p>')
        notes = [f'<b>{_e(f.group.label)}:</b> {_e(f.note)}' for f in pitch_result.fields if f.note]
        if notes:
            parts.append('<p class="legend">' + '<br>'.join(notes) + '</p>')

        if pitch_result.pitch in charts:
            width = ' width="620"' if for_pdf else ''
            parts.append(f'<p><img class="chart" src="{image_src(charts[pitch_result.pitch])}"{width}></p>')

        parts.append('<h3>Snapshots</h3>')
        parts.append('<p class="legend">Analysed region of interest, with the detected '
                     f'<b style="color:{LEADING_EDGE_COLOR}">━ leading</b> and '
                     f'<b style="color:{TRAILING_EDGE_COLOR}">━ trailing</b> edges.</p>')
        parts.append(_snapshot_grid(pitch_result, image_src, for_pdf))

        parts.append('<h3>Image values</h3>')
        parts.append(_image_table(pitch_result, metrics, short_names=for_pdf))

        if pitch_result.parameters:
            if for_pdf:
                parts.append('<h3>SMILE parameters</h3>' + _meta_table(pitch_result.parameters))
            else:
                parts.append('<details><summary>SMILE parameters</summary>'
                             + _meta_table(pitch_result.parameters) + '</details>')

    parts.append('<h3>Metric definitions</h3><p class="legend">'
                 'Pitch and CD: averages over the lines of the analysed region; CD std: line-to-line standard '
                 'deviation of the CD. LWR/LER: 3σ line-width / line-edge roughness from the PSD of the edge '
                 'profiles. <i>Standard</i>: from the profile variance; <i>biased</i>: from the integrated PSD; '
                 '<i>unbiased</i>: after subtracting the SEM noise floor from the PSD; <i>unbiased fit</i>: '
                 'from the fitted PSD model with the noise removed.</p>')
    parts.append('</body></html>')
    return '\n'.join(parts)


_PDF_CSS = """
body { font-family: Helvetica, Arial, sans-serif; font-size: 8pt; color: #1d1d1f; }
h1 { font-size: 18pt; } h2 { font-size: 14pt; page-break-before: always; } h3 { font-size: 10pt; }
.subtitle, .legend { color: #555555; }
.warning { color: #b3261e; }
th { background-color: #eeeeee; }
td.error { color: #b3261e; }
td.nowrap { white-space: nowrap; }
"""


def _meta_table(values: dict) -> str:
    rows = ''.join(f'<tr><th class="text" align="left">{_e(key)}</th><td class="text">{_e(_format_value(value))}</td></tr>'
                   for key, value in values.items() if value not in ('', None))
    return f'<table class="meta" cellpadding="2">{rows}</table>'


def _header_cells(metrics) -> str:
    return ''.join(f'<th>{_e(m.label)}{"<br>(" + m.unit + ")" if m.unit else ""}</th>' for m in metrics)


def _metric_cells(values: dict, metrics) -> str:
    return ''.join(f'<td align="right">{_format_metric(values.get(m.key), m.decimals)}</td>' for m in metrics)


def _table(header: str, rows: list[str]) -> str:
    return (f'<table border="0" cellspacing="0" cellpadding="3"><thead><tr>{header}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


def _field_table(pitches: list[PitchResult], metrics, with_pitch: bool,
                 dose_table: DoseTable | None = None) -> str:
    header = ('<th>Nominal<br>pitch</th>' if with_pitch else '') + '<th class="text">Field</th>' + \
        ('<th>Dose<br>(mJ/cm²)</th>' if dose_table else '') + '<th>Images</th>' + _header_cells(metrics)
    rows = []
    for pitch_result in pitches:
        for f in pitch_result.fields:
            images = f'{len(f.processed_images)}/{len(f.group.images)}'
            cells = _metric_cells(f.average, metrics) if f.average else \
                f'<td class="error" colspan="{len(metrics)}">not processed</td>'
            pitch_cell = f'<td align="right">{pitch_result.pitch}</td>' if with_pitch else ''
            dose_cell = f'<td align="right">{_field_dose_text(dose_table, f.group)}</td>' if dose_table else ''
            rows.append(f'<tr>{pitch_cell}<td class="text">{_e(f.group.label)}</td>{dose_cell}'
                        f'<td align="right">{images}</td>{cells}</tr>')
    return _table(header, rows)


def _image_table(pitch_result: PitchResult, metrics, short_names: bool = False) -> str:
    header = '<th class="text">Image</th><th class="text">Field</th><th>#</th>' + _header_cells(metrics)
    rows = []
    for f in pitch_result.fields:
        for image in f.images:
            cells = _metric_cells(image.metrics, metrics) if image.processed else \
                f'<td class="error" colspan="{len(metrics)}">{_e("; ".join(image.errors) or "not processed")}</td>'
            name = os.path.splitext(image.info.file_name)[0] if short_names else image.info.file_name
            rows.append(f'<tr><td class="text nowrap">{_e(name)}</td><td class="text">{_e(f.group.label)}'
                        f'</td><td align="right">{image.info.index}</td>{cells}</tr>')
    return _table(header, rows)


def _snapshot_grid(pitch_result: PitchResult, image_src, for_pdf: bool, columns: int = 4) -> str:
    figures = []
    for f in pitch_result.fields:
        for image in f.images:
            caption = f'<span class="name">{_e(f.group.label)} · #{image.info.index}</span>'
            if image.processed:
                cd = _format_metric(image.metrics.get('critical_dimension_estimate'), 1)
                lwr = _format_metric(image.metrics.get('unbiased_LWR_fit'), 2)
                caption += f'<br>CD {cd} nm · LWR {lwr} nm'
            else:
                caption += '<br><span style="color:#b3261e">not processed</span>'
            if image.snapshot_path and os.path.isfile(image.snapshot_path):
                width = ' width="138"' if for_pdf else ''
                img = f'<img src="{image_src(image.snapshot_path)}"{width} alt="{_e(image.info.file_name)}">'
            else:
                img = '<div>(no image)</div>'
            figures.append((img, caption, image.info.file_name))

    if not for_pdf:
        return '<div class="grid">' + ''.join(
            f'<figure title="{_e(name)}">{img}<figcaption>{caption}</figcaption></figure>'
            for img, caption, name in figures) + '</div>'

    rows = []
    for start in range(0, len(figures), columns):
        cells = ''.join(f'<td class="text" valign="top" width="25%">{img}<br>{caption}</td>'
                        for img, caption, _ in figures[start:start + columns])
        rows.append(f'<tr>{cells}</tr>')
    return f'<table cellspacing="4" cellpadding="2" width="100%">{"".join(rows)}</table>'


def _format_metric(value, decimals: int) -> str:
    return '–' if value is None else f'{value:.{decimals}f}'


def _format_value(value) -> str:
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, float):
        return f'{value:g}'
    return str(value)


def _e(value) -> str:
    return html.escape(str(value))


# ---------------------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------------------

def _write_pdf(document_html: str, base_folder: str, path: str) -> None:
    """Lays out the PDF flavour of the report on A4 pages with Qt's rich-text engine."""

    from PyQt6.QtCore import QMarginsF, QUrl
    from PyQt6.QtGui import QImage, QPageLayout, QPageSize, QPdfWriter, QTextDocument

    writer = QPdfWriter(path)
    writer.setPageLayout(QPageLayout(QPageSize(QPageSize.PageSizeId.A4), QPageLayout.Orientation.Portrait,
                                     QMarginsF(12, 12, 12, 12), QPageLayout.Unit.Millimeter))
    writer.setResolution(150)
    writer.setTitle(os.path.splitext(os.path.basename(path))[0])
    writer.setCreator('SMILE X-ALPS report')

    document = QTextDocument()
    # QTextDocument does not load files by itself: register every referenced image
    for src in set(re.findall(r'<img[^>]* src="([^"]+)"', document_html)):
        image = QImage(os.path.join(base_folder, html.unescape(src)))
        if not image.isNull():
            document.addResource(QTextDocument.ResourceType.ImageResource.value, QUrl(src), image)
    document.setHtml(document_html)
    document.print(writer)


def _smile_version() -> str:
    try:
        commit = subprocess.run(['git', '-C', _REPO_ROOT, 'describe', '--always', '--dirty'],
                                capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = ''
    return f'git {commit}' if commit else 'unknown'
