# X-ALPS SEM report companion for SMILE

Creates an analysis report for a folder of X-ALPS SEM images named

    xil<yymmdd><run>-d<dose>-p<pitch>-<n>.tif      e.g. xil220901g-d12-p32-2.tif

(date, exposure-run letter, dose number, nominal pitch in nm, image number; images with
the same dose and pitch are different images of the same field). Files that do not follow
the convention are listed and ignored.

## Run

From the SMILE repository root, with SMILE's virtual environment:

    python -m xalps_report [IMAGE_FOLDER]

1. **Choose the folder.** The images appear grouped as *Pitch → Field (dose) → image*.
   Tick the ones to analyse. Clicking an image shows a preview and the SEM conditions.
   If the folder one level up (or the image folder itself) contains the exposure's dose
   table `xil<yymmdd><run>_run_<######>_<######>.dat`, it is loaded automatically: the
   field's dose in mJ/cm² (column *D* of the table for the dose number in column *F*,
   multiplied by the **tool factor**, default 0.3) is shown in the tree, the field
   tables and the workbook, and the dose curves are plotted against it. Another file can
   be chosen under *Report → Dose table*. Without a dose table the report shows dose
   numbers (d#) only.
2. **Set the parameters.** Highlight a pitch and click *Set parameters in SMILE…*. The
   normal SMILE window opens with that pitch's selected images loaded. Set the ROI (keep
   the SEM databar out), threshold, edge fit, PSD model etc., test-process if you like, then
   click **Use for pitch N nm** or **Use for all pitches** in the X-ALPS toolbar at the
   top. The *Parameters* column of the tree shows what each pitch will use. Parameters can
   be saved and loaded as presets (JSON).
3. **Analyse and create report.** Each field is processed by SMILE as its own image set,
   so the field values combine the edges of all images of that field.

## Output

In `<output folder>/<exposure>_<timestamp>/` (default output folder: `<image folder>/xalps_report`):

| File | Content |
|---|---|
| `<exposure>_report.html` | Self-contained report: SEM conditions, summary table, and per pitch the field table, CD/roughness-vs-dose charts, snapshots with detected edges, the per-image table and the SMILE parameters |
| `<exposure>_report.pdf` | The same report laid out for A4 |
| `<exposure>_report.xlsx` | All metrics of every field and image, parameters per pitch |
| `smile_parameters.json` | The parameters used, reusable as a preset |
| `snapshots/` | PNG snapshots and charts |

Roughness values (LWR/LER) are 3σ in nm, as computed by SMILE.

**Dose to size.** For every pitch with field CDs at two or more different doses, the report
gives the dose at which the CD equals half the nominal pitch, by linear interpolation
between the two neighbouring doses whose CDs bracket it (if none do, the line through the
two doses closest in CD is extrapolated and the value is marked *extrapolated*). It is in
mJ/cm² when the dose table covers those fields, otherwise in dose-number units. It appears
in the summary, in each pitch section, as a marker on the CD-vs-dose chart, and in the
*Dose to size* sheet of the workbook.

## Unattended re-run

    python -m xalps_report IMAGE_FOLDER --batch --preset smile_parameters.json [--output DIR] [--operator NAME] [--no-pdf]
        [--dose-table FILE.dat] [--tool-factor 0.3]

analyses every X-ALPS image in the folder with the preset's parameters.
