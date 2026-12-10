"""The QC report: one table across sessions, next to the plots of the selected
session.

Each section saves its numbers in a ``summary.json`` and its plots as WebP
files under the QC directory (``qc_dir/<section>/<id>/``, see
:func:`osl_ephys.preproc.qc.save_qc_plots` and
:func:`osl_ephys.parcellation.plotting.save_qc_plots`), and the report is
built from whatever has been saved so far. Sort the table by a metric to see the worst
sessions first. Only the plots of the selected session are loaded, so the
report works for datasets with tens of thousands of sessions. The report and
its plots are all in the QC directory, which can be moved or served on its
own.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

# The plots of each tab, relative to the QC directory, which has a directory
# for each step holding a directory for each session, subject or head model.
# Plots that have not been saved are not shown.
TABS = {
    "Preprocessing": [
        "preproc/{id}/flowchart.webp",
        "preproc/{id}/sum_square.webp",
        "preproc/{id}/sum_square_exclude_bads.webp",
        "preproc/{id}/channel_stds.webp",
        "preproc/{id}/sensors.webp",
    ],
    "Spectra": [
        "preproc/{id}/psd.webp",
        "preproc/{id}/psd_full.webp",
        "preproc/{id}/frequency_bands.webp",
    ],
    "Artefacts": [
        "preproc/{id}/ica.webp",
        "preproc/{id}/eog.webp",
        "preproc/{id}/ecg.webp",
        "preproc/{id}/head_movement.webp",
    ],
    "Acquisition": [
        "preproc/{id}/raw_data.webp",
        "preproc/{id}/digitisation.webp",
        "preproc/{id}/events.webp",
        "preproc/{id}/evoked.webp",
    ],
    "Surfaces": [
        "surfaces/{subject}/surfaces.webp",
    ],
    "MNI Registration": [
        "surfaces/{subject}/mni_registration.webp",
    ],
    "Coregistration": [
        "coreg/{head_model}/coreg.webp",
    ],
    "Parcellation": [
        "parc/{id}/psd_topo.webp",
        "parc/{id}/power_maps.webp",
    ],
}

# A group stage shows its QC plots in a tab per kind of analysis. Its plots
# are in qc/<stage>/<step> (qc/<stage>/<unit>/<step> for a stage with by);
# a step's tab is named here (the GLM steps share one), any other step's tab
# after the step
GROUP_TABS = {"sign_flip": "Sign flipping", "glm_": "Statistics"}

# Notes shown under the group plots, by the end of their path
GROUP_CAPTIONS = {
    "sign_flip/sign_flip.webp": (
        "Sign flipping: correlation of each session's embedded covariance with "
        "the template session's, before and after flipping."
    ),
}

# Notes shown under the plots of a tab
CAPTIONS = {
    "Preprocessing": (
        "Bad segments are shaded red on the sum-square time series; the "
        "dashed lines on the channel distributions are the bad channels."
    ),
    "Surfaces": (
        "Yellow: brain surface, cyan: inner skull, magenta: scalp. Each should "
        "follow its boundary and lie inside the next."
    ),
    "MNI Registration": (
        "Red: edges of the MNI152 template. They should follow the anatomy."
    ),
}

# The columns of the table, read from each step's summary.json
METRICS = [
    "Bad segments (%)",
    "Bad mag (%)",
    "Bad grad (%)",
    "Bad EEG (%)",
    "Bad channels",
    "ICA excluded",
    "EOG events",
    "ECG events",
    "Head movement (mm)",
    "Epochs",
    "Epochs dropped",
    "MNI registration",
    "MNI overlap",
    "MNI MI",
    "Coreg rms (mm)",
    "Min dipoles per parcel",
    "Sign flip corr",
]

# The manifest columns the pipeline reads; any other column of a session is
# shown in the table as it is (e.g. notes taken at the scanner)
MANIFEST_COLUMNS = {
    "id",
    "subject",
    "head_model_id",
    "raw_file",
    "smri_file",
    "preproc_file",
    "epoch_file",
    "pos_file",
    "elc_file",
    "localizer_file",
}

CSS = """
body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    margin: 0;
    height: 100vh;
    display: flex;
    flex-direction: column;
    background: #f5f5f5;
    color: #333;
    font-size: 13px;
}
header {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 10px 16px;
    background: #fff;
    border-bottom: 1px solid #ddd;
}
header h1 {
    font-size: 18px;
    margin: 0;
}
header input[type=text] {
    padding: 5px 8px;
    border: 1px solid #ccc;
    border-radius: 4px;
    font-family: monospace;
    width: 220px;
}
header .info {
    color: #888;
    margin-left: auto;
}
main {
    flex: 1;
    display: flex;
    min-height: 0;
}
#table-pane {
    flex: 0 0 auto;
    width: 45%;
    min-width: 120px;
    /* A width remembered from a wider window must not push the table's
       right edge out of sight */
    max-width: calc(100% - 206px);
    display: flex;
    flex-direction: column;
    background: #fff;
}
/* Dragged to share the width between the table and the plots */
#divider {
    flex: 0 0 6px;
    cursor: col-resize;
    background: #ddd;
}
#divider:hover, body.dragging #divider {
    background: #9bb8e0;
}
body.dragging {
    user-select: none;
    cursor: col-resize;
}
#session-controls {
    display: flex;
    align-items: center;
    gap: 14px;
}
/* A group stage shows its plots only, without the sessions table */
body.group-mode #table-pane, body.group-mode #divider, body.group-mode #session-controls {
    display: none;
}
/* The pipeline: a box per stage, coloured by level, in the order they run */
#pipeline {
    display: flex;
    align-items: center;
    gap: 16px;
    padding: 8px 16px;
    background: #fff;
    border-bottom: 1px solid #ddd;
}
#stages {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 4px;
}
#stages .stage {
    border: 2px solid var(--colour);
    background: var(--light);
    border-radius: 6px;
    padding: 2px 10px;
    font-weight: 600;
    line-height: 1.2;
}
#stages .stage small {
    display: block;
    font-weight: normal;
    font-size: 10px;
    color: #555;
}
#stages .stage.active {
    background: var(--colour);
    color: #fff;
}
#stages .stage.active small {
    color: #eee;
}
#stages .arrow {
    color: #999;
}
#legend {
    margin-left: auto;
    display: flex;
    gap: 12px;
    color: #555;
    white-space: nowrap;
}
#legend .chip {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 2px;
    margin-right: 4px;
    vertical-align: middle;
    background: var(--colour);
}
#stage-head {
    padding: 8px 12px 0 12px;
    border-left: 6px solid var(--colour);
    background: #fff;
}
#stage-head h2 {
    font-size: 14px;
    margin: 0;
}
#stage-head .steps {
    color: #666;
    font-family: monospace;
    font-size: 11px;
    margin: 2px 0 4px 0;
}
#stage-head summary {
    cursor: pointer;
}
#stage-head pre {
    margin: 4px 0;
    padding: 6px 8px;
    background: #f7f7f7;
    border-radius: 4px;
    white-space: pre-wrap;
    max-height: 30vh;
    overflow: auto;
}
#plots h2 small {
    font-family: sans-serif;
    font-weight: normal;
    color: #666;
}
#stage-head small {
    font-weight: normal;
    color: #666;
    margin-right: 12px;
}
#stage-head label {
    font-weight: normal;
}
#table-scroll {
    flex: 1;
    overflow: auto;
}
table {
    border-collapse: collapse;
    width: 100%;
}
th, td {
    padding: 3px 7px;
    text-align: right;
    white-space: nowrap;
}
th:first-child, td:first-child {
    text-align: left;
    font-family: monospace;
}
/* Room for a scroll bar drawn over the last column */
th:last-child, td:last-child {
    padding-right: 18px;
}
th {
    position: sticky;
    top: 0;
    background: #eee;
    cursor: pointer;
    user-select: none;
}
th .count {
    display: block;
    color: #999;
    font-weight: normal;
    font-size: 11px;
}
tbody tr {
    cursor: pointer;
    border-bottom: 1px solid #f0f0f0;
}
tbody tr:hover {
    background: #f5f9ff;
}
tbody tr.selected {
    background: #dbe9ff;
}
td.flag {
    color: #c62828;
    font-weight: bold;
}
td.missing {
    color: #ccc;
}
#pager {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    padding: 6px;
    border-top: 1px solid #ddd;
    color: #888;
}
button {
    padding: 4px 12px;
    border: 1px solid #ccc;
    background: #fff;
    border-radius: 4px;
    cursor: pointer;
}
button:hover {
    background: #e8e8e8;
}
#plot-pane {
    flex: 1;
    display: flex;
    flex-direction: column;
    min-width: 0;
}
#tabs {
    display: flex;
    gap: 4px;
    padding: 8px 12px 0 12px;
    border-bottom: 1px solid #ddd;
}
#tabs button {
    border-radius: 6px 6px 0 0;
    border-bottom: none;
    background: #e0e0e0;
}
#tabs button.active {
    background: #fff;
    font-weight: bold;
    border-top: 3px solid var(--colour);
}
#plots {
    flex: 1;
    overflow: auto;
    padding: 12px;
    background: #fff;
}
#plots h2 {
    font-size: 14px;
    font-family: monospace;
    margin: 0 0 10px 0;
}
#plots img {
    max-width: 100%;
    display: block;
    margin: 0 auto 10px auto;
}
.caption {
    color: #666;
    text-align: center;
    margin: 0;
}
.placeholder {
    background: #eee;
    color: #999;
    padding: 40px;
    text-align: center;
    border-radius: 4px;
    font-style: italic;
}
"""

JS = """
const columns = DATA.columns, rows = DATA.rows, stages = DATA.stages;
const nInfo = 3;  // id, subject and head model come before the metrics
const pageSize = 200;
let order = [], selected = 0, sortColumn = null, ascending = true;
// The stage shown (clicked in the pipeline), its open tab and, for a group
// stage with units, the unit shown. A session stage shows the sessions table
// and the selected session's plots; a group stage its own plots only
let stage = Math.max(0, stages.findIndex(s => !s.group && Object.keys(s.tabs).length));
let tab = 0, unit = 0;

// Values far from the rest of a column are highlighted: more than 5 scaled
// median absolute deviations from the median (and anything that is true)
const medians = {}, mads = {};
for (let c = nInfo; c < columns.length; c++) {
    const x = rows.map(r => r[c]).filter(v => typeof v === 'number');
    if (x.length === 0) continue;
    medians[c] = median(x);
    mads[c] = 1.4826 * median(x.map(v => Math.abs(v - medians[c])));
}

function median(x) {
    const s = [...x].sort((a, b) => a - b), m = Math.floor(s.length / 2);
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function flagged(row, c) {
    const v = row[c];
    if (v === true) return true;
    if (typeof v !== 'number' || !mads[c]) return false;
    return Math.abs(v - medians[c]) / mads[c] > 5;
}

function format(v) {
    if (v === null) return '-';
    if (typeof v === 'number') return String(parseFloat(v.toPrecision(3)));
    return String(v);
}

function update() {
    const text = document.getElementById('filter').value.toLowerCase();
    const onlyFlagged = document.getElementById('only-flagged').checked;
    order = [];
    rows.forEach((row, i) => {
        if (text && !row[0].toLowerCase().includes(text)) return;
        if (onlyFlagged && !columns.some((_, c) => c >= nInfo && flagged(row, c))) return;
        order.push(i);
    });
    if (sortColumn !== null) {
        order.sort((a, b) => {
            const x = rows[a][sortColumn], y = rows[b][sortColumn];
            if (x === y) return a - b;
            if (x === null) return 1;
            if (y === null) return -1;
            return (x < y ? -1 : 1) * (ascending ? 1 : -1);
        });
    }
    selected = 0;
    render();
}

function sortBy(c) {
    ascending = sortColumn === c ? !ascending : true;
    sortColumn = c;
    update();
}

function render() {
    // Table, one page at a time
    const page = Math.floor(selected / pageSize);
    const nPages = Math.max(1, Math.ceil(order.length / pageSize));
    let html = '<thead><tr>';
    columns.forEach((name, c) => {
        if (c > 0 && c < nInfo) return;
        const n = rows.filter(r => r[c] !== null).length;
        const arrow = sortColumn === c ? (ascending ? ' &#9650;' : ' &#9660;') : '';
        html += `<th onclick="sortBy(${c})">${name}${arrow}<span class="count">${n}</span></th>`;
    });
    html += '</tr></thead><tbody>';
    for (let i = page * pageSize; i < Math.min(order.length, (page + 1) * pageSize); i++) {
        const row = rows[order[i]];
        html += `<tr id="row-${i}" class="${i === selected ? 'selected' : ''}" onclick="select(${i})">`;
        row.forEach((v, c) => {
            if (c > 0 && c < nInfo) return;
            const cls = v === null ? 'missing' : (c >= nInfo && flagged(row, c) ? 'flag' : '');
            html += `<td class="${cls}">${format(v)}</td>`;
        });
        html += '</tr>';
    }
    document.getElementById('table').innerHTML = html + '</tbody>';
    document.getElementById('page').textContent = `Page ${page + 1} / ${nPages}`;
    document.getElementById('count').textContent = `${order.length} / ${rows.length} sessions`;
    const tr = document.getElementById(`row-${selected}`);
    if (tr) tr.scrollIntoView({block: 'nearest'});

    renderStage();
}

function renderPipeline() {
    document.getElementById('stages').innerHTML = stages.map((s, i) =>
        (i ? '<span class="arrow">&#8594;</span>' : '')
        + `<button class="stage ${i === stage ? 'active' : ''}" `
        + `style="--colour: ${s.colour}; --light: ${s.light}" `
        + `title="${s.level}&#10;${s.steps.join('&#10;').replace(/"/g, '&quot;')}" `
        + `onclick="showStage(${i})">${s.name}`
        // The section, when the name does not say it
        + `<small>${s.name === s.section ? '&nbsp;' : s.section}</small></button>`
    ).join('');
    document.getElementById('legend').innerHTML = DATA.legend.map(l =>
        `<span><span class="chip" style="--colour: ${l.colour}"></span>${l.level}</span>`
    ).join('');
}

function renderStage() {
    const plots = document.getElementById('plots');
    const head = document.getElementById('stage-head');
    if (stages.length === 0) {
        head.innerHTML = '';
        document.getElementById('tabs').innerHTML = '';
        plots.innerHTML = '<div class="placeholder">No QC saved yet</div>';
        return;
    }
    const s = stages[stage], tabs = Object.keys(s.tabs);
    document.getElementById('plot-pane').style.setProperty('--colour', s.colour);
    // The stage: its name, level and steps (and the unit of a stage with units)
    const unitChoice = s.units.length
        ? `<label>${s.level.replace('group: by ', '')} `
            + '<select onchange="showUnit(this.selectedIndex)">'
            + s.units.map((u, i) => `<option ${i === unit ? 'selected' : ''}>${u}</option>`).join('')
            + '</select></label>'
        : '';
    // Its steps, and on a click the settings they ran with
    const names = s.steps.map(x => x.split(':')[0]).join(' &#8594; ');
    const settings = s.steps.length
        ? `<details class="steps"><summary>${names}</summary><pre>${escapeHtml(s.steps.join('\\n'))}</pre></details>`
        : '<div class="steps">&nbsp;</div>';
    head.innerHTML = `<h2>${s.name} <small>${s.level}, ${s.section} section</small> ${unitChoice}</h2>` + settings;
    document.getElementById('tabs').innerHTML = tabs.map((name, t) =>
        `<button class="${t === tab ? 'active' : ''}" onclick="showTab(${t})">${name}</button>`
    ).join('');
    if (tabs.length === 0) {
        plots.innerHTML = '<div class="placeholder">This stage saves no QC plots</div>';
        return;
    }
    const files = s.tabs[tabs[tab]];
    if (s.group) {
        const u = s.units[unit] || '';
        plots.innerHTML = files.map(file => {
            const path = file.replace('{unit}', u);
            return `<img src="${path}" onerror="missing(this)">`
                + `<p class="caption">${DATA.group_captions[file]
                    || file.split('/').pop().replace('.webp', '')}</p>`;
        }).join('') + '<div class="placeholder" id="placeholder" hidden>Not available</div>';
        return;
    }
    // The plots of the selected session
    if (order.length === 0) {
        plots.innerHTML = '<div class="placeholder">No sessions</div>';
        return;
    }
    const [id, subject, headModel] = rows[order[selected]];
    const path = file => file.replace('{id}', id).replace('{subject}', subject)
        .replace('{head_model}', headModel);
    // Some plots belong to the subject (the surfaces of its MRI) or to a head
    // model shared by several sessions, not to the selected session alone
    let title = id;
    if (s.subject_tabs.includes(tabs[tab])) {
        title = `Subject ${subject} <small>(shared by all its sessions; selected: ${id})</small>`;
    } else if (s.head_model_tabs.includes(tabs[tab]) && headModel !== id) {
        title = `Head model ${headModel} <small>(shared by its sessions; selected: ${id})</small>`;
    }
    plots.innerHTML = `<h2>${title}</h2>` + files.map(file =>
        `<img src="${path(file)}" onerror="missing(this)">`
    ).join('') + `<p class="caption">${DATA.captions[tabs[tab]] || ''}</p>`
        + '<div class="placeholder" id="placeholder" hidden>Not available</div>';
}

function escapeHtml(text) {
    return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function missing(img) {
    img.remove();
    if (!document.querySelector('#plots img')) {
        document.getElementById('placeholder').hidden = false;
    }
}

function select(i) {
    if (i < 0 || i >= order.length) return;
    selected = i;
    render();
}

function showTab(t) {
    const n = stages.length ? Object.keys(stages[stage].tabs).length : 0;
    if (n === 0) return;
    tab = (t + n) % n;
    renderStage();
}

function showUnit(u) {
    unit = u;
    renderStage();
}

// A stage clicked in the pipeline: a session stage shows the sessions table
// with its plots, a group stage its own plots
function showStage(i) {
    if (stages.length === 0) return;
    stage = (i + stages.length) % stages.length;
    tab = 0;
    unit = 0;
    document.body.classList.toggle('group-mode', stages[stage].group);
    // The address names the stage, so that a stage can be linked to
    history.replaceState(null, '', '#' + stages[stage].name);
    renderPipeline();
    render();
}

document.addEventListener('keydown', e => {
    if (e.target.tagName === 'INPUT' && e.target.type === 'text') return;
    if (e.target.tagName === 'SELECT') return;
    if (e.shiftKey && e.key === 'ArrowRight') showStage(stage + 1);
    else if (e.shiftKey && e.key === 'ArrowLeft') showStage(stage - 1);
    else if (e.key === 'ArrowRight') showTab(tab + 1);
    else if (e.key === 'ArrowLeft') showTab(tab - 1);
    else if (stages.length && stages[stage].group) return;
    else if (e.key === 'ArrowDown') select(selected + 1);
    else if (e.key === 'ArrowUp') select(selected - 1);
    else return;
    e.preventDefault();
});

// The divider between the table and the plots: dragged to resize the table,
// and the width is remembered by the browser
const tablePane = document.getElementById('table-pane');
const divider = document.getElementById('divider');
const WIDTH_KEY = 'osl-qc-report-table-width';
try {
    const width = localStorage.getItem(WIDTH_KEY);
    if (width) tablePane.style.width = width;
} catch (e) {}
divider.addEventListener('pointerdown', e => {
    divider.setPointerCapture(e.pointerId);
    document.body.classList.add('dragging');
    const bounds = document.querySelector('main').getBoundingClientRect();
    const move = ev => {
        const width = Math.min(Math.max(ev.clientX - bounds.left, 120), bounds.width - 200);
        tablePane.style.width = width + 'px';
    };
    const up = () => {
        divider.removeEventListener('pointermove', move);
        divider.removeEventListener('pointerup', up);
        document.body.classList.remove('dragging');
        try { localStorage.setItem(WIDTH_KEY, tablePane.style.width); } catch (e) {}
    };
    divider.addEventListener('pointermove', move);
    divider.addEventListener('pointerup', up);
});

// The stage named in the address (report.html#stats), else the first with
// session plots
const linked = stages.findIndex(s => '#' + s.name === location.hash);
if (linked >= 0) stage = linked;
renderPipeline();
document.body.classList.toggle('group-mode', stages.length > 0 && stages[stage].group);
update();
"""


@contextmanager
def headless():
    """Draw with the Agg backend, so saving QC plots never opens a window."""
    backend = plt.get_backend()
    plt.switch_backend("Agg")
    try:
        yield
    finally:
        plt.close("all")
        plt.switch_backend(backend)


def save_figure(fig, filename: str | Path, close: bool = True) -> None:
    """Save a QC plot the way the report expects it.

    WebP files are several times smaller than PNG and look the same. The plots
    are about 1000 pixels wide, the width the report shows them at. Any other
    extension is saved with the same settings minus the WebP quality.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure.
    filename : str or Path
        Where to save it; the extension picks the format.
    close : bool, optional
        Close the figure after saving.
    """
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"dpi": 100, "bbox_inches": "tight"}
    if filename.suffix.lower() in (".webp", ".jpg", ".jpeg"):
        kwargs["pil_kwargs"] = {"quality": 80}
    fig.savefig(filename, **kwargs)
    if close:
        plt.close(fig)


def save_summary(directory: str | Path, summary: dict) -> None:
    """Write a step's numbers to ``directory/summary.json`` for the report."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / "summary.json", "w") as file:
        json.dump(summary, file, indent=2)


def _read_json(path: Path) -> dict | None:
    """Read a JSON file, or return None if it has not been saved."""
    try:
        with open(path) as file:
            return json.load(file)
    except (OSError, ValueError):
        return None


def _coreg_dir(outdir: Path, head_model: str) -> Path | None:
    """The directory holding a head model's coregistration, on either route."""
    for name in ("coreg", "freesurfer"):
        if (outdir / head_model / name / "coreg.json").exists():
            return outdir / head_model / name
    return None


def _session_row(
    session: dict,
    qc_dir: Path,
    outdir: Path | None,
    registrations: dict,
    sign_flip: dict | None,
) -> dict:
    """The report's row for a session: the numbers its steps saved.

    Parameters
    ----------
    session : dict
        The session's manifest row: ``id``, and ``subject`` and
        ``head_model_id`` if it has them.
    qc_dir : Path
        The QC directory.
    outdir : Path, optional
        The output directory, where the surfaces and coregistration keep their
        numbers and plots.
    registrations : dict
        MNI registration quality of the subjects read so far, shared by the
        sessions of a subject.
    sign_flip : dict, optional
        The sign flipping summary, by session id.

    Returns
    -------
    row : dict
        Session id, subject, the id owning the coregistration and the metrics
        that have been saved.
    """
    id_ = session["id"]
    if outdir is not None and not {"subject", "head_model_id"} <= set(session):
        # The subject and head model recorded when the session was
        # coregistered, for a run that was given only the session ids
        from osl_ephys.pipeline import provenance

        recorded = provenance.read_records(Path(outdir) / id_)
        recorded = next((e for e in recorded if e["section"] == "session"), {})
        known = {k: recorded[k] for k in ("subject", "head_model_id") if k in recorded}
        session = {**known, **session}
    subject = session.get("subject", id_)
    head_model = session.get("head_model_id", id_)
    row = {"Session": id_, "subject": subject, "head_model": head_model}

    for key, value in session.items():
        if key not in MANIFEST_COLUMNS and isinstance(value, (str, int, float, bool)):
            row[key] = value

    summary = _read_json(qc_dir / "preproc" / id_ / "summary.json")
    if summary is not None:
        for key, column in [
            ("bad_percent", "Bad segments (%)"),
            ("bad_percent_mag", "Bad mag (%)"),
            ("bad_percent_grad", "Bad grad (%)"),
            ("bad_percent_eeg", "Bad EEG (%)"),
            ("n_bad_channels", "Bad channels"),
            ("ica_n_excluded", "ICA excluded"),
            ("n_eog_events", "EOG events"),
            ("n_ecg_events", "ECG events"),
            ("head_movement_mm", "Head movement (mm)"),
            ("n_epochs", "Epochs"),
            ("n_epochs_dropped", "Epochs dropped"),
        ]:
            if key in summary:
                row[column] = summary[key]

    summary = _read_json(qc_dir / "parc" / id_ / "summary.json")
    if summary is not None and "min_dipoles_per_parcel" in summary:
        row["Min dipoles per parcel"] = summary["min_dipoles_per_parcel"]

    if sign_flip is not None and id_ in sign_flip:
        row["Sign flip corr"] = sign_flip[id_]["after"]

    if outdir is None:
        return row

    if subject not in registrations:
        registrations[subject] = _read_json(
            outdir / "surfaces" / subject / "mni_registration.json"
        )
    registration = registrations[subject]
    if registration is not None:
        used = registration["used"]
        row["MNI registration"] = used
        row["MNI overlap"] = registration[used]["dice"]
        row["MNI MI"] = registration[used]["mutual_information"]

    coreg_dir = _coreg_dir(outdir, head_model)
    if coreg_dir is not None:
        row["Coreg rms (mm)"] = _read_json(coreg_dir / "coreg.json").get("rms")
    return row


def _copy_plots(table: pd.DataFrame, qc_dir: Path, outdir: Path) -> None:
    """Copy the surface and coregistration plots into the QC directory.

    Surface extraction and coregistration save their plots with their output
    (the preprocessing and parcellation plots are saved in the QC directory).
    The surfaces are copied once per subject and the coregistration once per
    head model, to the paths in TABS, as WebP files. Plots that have not
    changed since they were last copied are skipped.
    """
    copies = []
    for subject in table["subject"].dropna().unique():
        for name in ["surfaces", "mni_registration"]:
            source = outdir / "surfaces" / subject / f"{name}.png"
            copies.append((source, qc_dir / "surfaces" / subject / f"{name}.webp"))
    for head_model in table["head_model"].unique():
        coreg_dir = _coreg_dir(outdir, head_model)
        if coreg_dir is not None:
            source = coreg_dir / "coreg.png"
            copies.append((source, qc_dir / "coreg" / head_model / "coreg.webp"))

    def copy(files):
        source, destination = files
        if not source.exists():
            return
        if (
            destination.exists()
            and destination.stat().st_mtime >= source.stat().st_mtime
        ):
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Moved into place when complete, so an interrupted copy is redone
        temporary = destination.with_suffix(".tmp")
        Image.open(source).save(temporary, "WEBP", quality=80)
        temporary.replace(destination)

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(copy, copies))


def _discovered_plots(qc_dir: Path, pattern: str, folder: str = "preproc") -> list[str]:
    """The plots of a preproc stage (in ``qc_dir/<folder>``) matching a
    pattern, that any session saved.

    For the plots whose names are not fixed: the custom figures and the
    further ICA plots of a session with several ICA runs.
    """
    preproc = qc_dir / folder
    names = (
        sorted({p.name for p in preproc.glob(f"*/{pattern}")})
        if preproc.is_dir()
        else []
    )
    return [f"{folder}/{{id}}/{name}" for name in names]


def _group_tab(step: str) -> str:
    """The tab of a group stage that the figures of a step go in."""
    for prefix, tab in GROUP_TABS.items():
        if step.startswith(prefix):
            return tab
    return step


# The colour of the stages that run on single sessions, and the colours of
# the levels of group stages (all sessions, by subject, ...), in the order
# the levels first appear in the pipeline
SESSION_COLOUR = "#4e79a7"
GROUP_COLOURS = ["#f28e2b", "#59a14f", "#b07aa1", "#e15759", "#76b7b2", "#9c755f", "#edc948"]

# The tabs (of TABS) of the stages of each section
SECTION_TABS = {
    "preproc": ["Preprocessing", "Spectra", "Artefacts", "Acquisition"],
    "coreg": ["Coregistration", "Surfaces", "MNI Registration"],
    "parcellation": ["Parcellation"],
}


# Tabs whose plots belong to the subject, shared by all its sessions, and to
# the head model, which several sessions can share
SUBJECT_TABS = {"Surfaces", "MNI Registration"}
HEAD_MODEL_TABS = {"Coregistration"}


def _light(colour: str, amount: float = 0.82) -> str:
    """A colour mixed with white, for backgrounds."""
    rgb = [int(colour[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(c + (255 - c) * amount):02x}" for c in rgb)


def _recorded_stages(qc_dir: Path) -> list[dict]:
    """The stages whose QC is in the QC directory, in the order they run.

    Runs record their stages in ``qc_dir/pipeline.json`` (see
    :mod:`osl_ephys.pipeline.record`). For a QC directory without that file
    (from an earlier version, or QC saved outside ``run_batch``), the
    sections whose QC is there, one stage each.
    """
    from osl_ephys.pipeline import record

    recorded = record.load(qc_dir / "pipeline.json")
    if recorded:
        return recorded
    found = []
    for section, folders in [
        ("preproc", ["preproc"]),
        ("coreg", ["surfaces", "coreg"]),
        ("parcellation", ["parc"]),
        ("group", ["group", "sign_flip"]),
    ]:
        if any((qc_dir / f).is_dir() for f in folders):
            level = "group" if section == "group" else "session"
            found.append({"name": section, "section": section, "level": level, "by": None, "steps": []})
    return found


def _step_lines(stage: dict) -> list[str]:
    """The steps of a stage with their options, one line each, for the
    pipeline's tooltips."""
    from osl_ephys.pipeline import config as cfg

    if not stage.get("config"):
        return list(stage.get("steps", []))
    ((section, value),) = stage["config"].items()
    steps = value.get("steps") or [] if isinstance(value, dict) else value or []
    lines = []
    for step in steps:
        name, options = cfg._normalise_step(section, step)
        lines.append(f"{name}: {options}" if options else name)
    return lines


def _session_stage_tabs(qc_dir: Path, stage: dict) -> dict:
    """The QC plots of a session stage, by tab, as paths relative to the QC
    directory with ``{id}``, ``{subject}`` and ``{head_model}`` for the
    session's."""
    from osl_ephys.pipeline.layout import qc_folder

    class _Stage:  # what qc_folder needs of a stage
        name, section = stage["name"], stage["section"]

    preproc, parc = qc_folder(_Stage, "preproc"), qc_folder(_Stage, "parc")
    tabs = {}
    for tab in SECTION_TABS.get(stage["section"], []):
        plots = [
            p.replace("preproc/", f"{preproc}/", 1).replace("parc/", f"{parc}/", 1)
            for p in TABS[tab]
        ]
        if tab == "Artefacts":
            plots += _discovered_plots(qc_dir, "ica_*.webp", preproc)
        tabs[tab] = plots
    custom = []
    if stage["section"] == "preproc":
        custom += _discovered_plots(qc_dir, "custom_*.webp", preproc)
    # The figures of the steps of a coreg, source_recon or parcellation stage
    if (qc_dir / "custom").is_dir():
        names = sorted({p.name for p in (qc_dir / "custom").glob(f"*/{stage['name']}_*.webp")})
        custom += [f"custom/{{id}}/{name}" for name in names]
    if custom:
        tabs["Custom"] = custom
    # Only the plots that at least one session saved, and the tabs with any
    tabs = {tab: [p for p in plots if _any_saved(qc_dir, p)] for tab, plots in tabs.items()}
    return {tab: plots for tab, plots in tabs.items() if plots}


def _any_saved(qc_dir: Path, pattern: str) -> bool:
    """Whether any session (subject, head model) saved a plot."""
    wildcard = re.sub(r"\{(id|subject|head_model)\}", "*", pattern)
    return next(qc_dir.glob(wildcard), None) is not None


def _group_stage_tabs(qc_dir: Path, stage: dict) -> tuple[dict, list]:
    """The QC plots of a group stage, by tab (a tab per kind of analysis),
    as paths relative to the QC directory, with ``{unit}`` for the unit of a
    stage with ``by``; and the units."""
    stage_dir = qc_dir / stage["name"]
    units = []
    if stage.get("by") and stage_dir.is_dir():
        units = sorted(d.name for d in stage_dir.iterdir() if d.is_dir())
    tabs = {}

    def add(step, path):
        tabs.setdefault(_group_tab(step), [])
        if path not in tabs[_group_tab(step)]:
            tabs[_group_tab(step)].append(path)

    for unit_dir in [stage_dir / u for u in units] if units else [stage_dir]:
        if not unit_dir.is_dir():
            continue
        for path in sorted(unit_dir.rglob("*.webp")):
            relative = path.relative_to(unit_dir).as_posix()
            prefix = f"{stage['name']}/{{unit}}" if units else stage["name"]
            add(path.parent.name, f"{prefix}/{relative}")
    # The sign flipping of a QC directory from an earlier version
    legacy = qc_dir / "sign_flip" / "sign_flip.webp"
    if stage["name"] == "group" and legacy.exists():
        tabs.setdefault("Sign flipping", []).insert(0, "sign_flip/sign_flip.webp")
    if "Sign flipping" in tabs:
        tabs = {"Sign flipping": tabs.pop("Sign flipping"), **tabs}
    return tabs, units


def _level(stage: dict) -> str:
    """A stage's level, as the pipeline's legend says it."""
    if stage["level"] == "session":
        return "per session"
    by = stage.get("by")
    return f"group: by {', '.join(by)}" if by else "group: all sessions"


def _pipeline_view(qc_dir: Path) -> tuple[list[dict], list[dict]]:
    """The stages as the report shows them, and the legend of their colours.

    Every stage of the pipeline is in the list, also those that saved no QC
    plots, so that the report always shows the whole pipeline. Each has its
    name, section, level (``per session``, ``group: all sessions``,
    ``group: by subject``, ...), colour, steps, QC tabs, and for a group
    stage with ``by`` its units.
    """
    colours = {"per session": SESSION_COLOUR}
    views = []
    for stage in _recorded_stages(qc_dir):
        level = _level(stage)
        if level not in colours:
            colours[level] = GROUP_COLOURS[(len(colours) - 1) % len(GROUP_COLOURS)]
        view = {
            "name": stage["name"],
            "section": stage["section"],
            "group": stage["level"] == "group",
            "level": level,
            "colour": colours[level],
            "light": _light(colours[level]),
            "steps": _step_lines(stage),
            "units": [],
        }
        if view["group"]:
            view["tabs"], view["units"] = _group_stage_tabs(qc_dir, stage)
        else:
            view["tabs"] = _session_stage_tabs(qc_dir, stage)
        view["subject_tabs"] = [t for t in view["tabs"] if t in SUBJECT_TABS]
        view["head_model_tabs"] = [t for t in view["tabs"] if t in HEAD_MODEL_TABS]
        views.append(view)
    legend = [{"level": level, "colour": colour} for level, colour in colours.items()]
    return views, legend


def _group_captions(views: list[dict]) -> dict:
    """The captions of the group plots shown, by their paths."""
    return {
        path: caption
        for view in views
        if view["group"]
        for plots in view["tabs"].values()
        for path in plots
        for end, caption in GROUP_CAPTIONS.items()
        if path.endswith(end)
    }


def _sign_flip_summary(qc_dir: Path) -> dict | None:
    """The sign flipping summary of the last group stage that flipped all
    sessions together (a stage with ``by`` has one per unit, so its
    sessions are found in each unit's)."""
    found = None
    for stage in _recorded_stages(qc_dir):
        if stage["level"] != "group":
            continue
        stage_dir = qc_dir / stage["name"]
        summaries = [_read_json(stage_dir / "sign_flip" / "summary.json")]
        if stage.get("by") and stage_dir.is_dir():
            summaries = [_read_json(d / "sign_flip" / "summary.json") for d in sorted(stage_dir.iterdir()) if d.is_dir()]
        merged = {}
        for summary in filter(None, summaries):
            merged.update({k: v for k, v in summary.items() if isinstance(v, dict)})
        found = merged or found
    return found or _read_json(qc_dir / "sign_flip" / "summary.json")


def generate_report(
    qc_dir: str | Path,
    sessions: list[dict],
    outdir: str | Path | None = None,
    metrics: pd.DataFrame | None = None,
    output_file: str = "report.html",
) -> Path:
    """Generate the QC report.

    The report shows the pipeline at the top: a box per stage, in the
    order the stages run, coloured by level (the stages on single sessions
    in one colour, each level of group stages in its own: all sessions, by
    subject, ...). Hovering over a stage lists its steps; clicking it opens
    its QC:

    - a session stage shows a table with one row per session, with the
      numbers the stages saved, next to the selected session's plots of
      that stage. The table can be sorted by each metric and filtered, and
      values far from the rest of their column are highlighted;
    - a group stage shows its own plots, in a tab per kind of analysis, and
      for a stage with ``by`` a choice of unit (e.g. subject).

    The up/down arrows move between sessions, left/right between tabs, and
    shift+left/right between stages. The stages are read from
    ``qc_dir/pipeline.json``, which :func:`~osl_ephys.pipeline.run_batch`
    writes; without it, the report shows the sections whose QC it finds.

    Parameters
    ----------
    qc_dir : str or Path
        The QC directory. The preprocessing, parcellation and sign flipping
        QC is read from here and the report is written here.
    sessions : list of dict
        The sessions (the manifest): each has an ``id``, and a ``subject``
        and ``head_model_id`` when they differ from it.
    outdir : str or Path, optional
        The output directory. If given, the surface extraction and
        coregistration QC is read from here and their plots are copied to the
        QC directory.
    metrics : pd.DataFrame, optional
        More columns for the table (e.g. statistics of the parcellated data),
        indexed by session id. Numbers and booleans are highlighted like the
        other metrics.
    output_file : str, optional
        Filename for the report, written in ``qc_dir``.

    Returns
    -------
    path : Path
        The report.
    """
    qc_dir = Path(qc_dir)
    if outdir is not None:
        outdir = Path(outdir)
    sign_flip = _sign_flip_summary(qc_dir)

    # One row per session, keeping the metrics that at least one session has.
    # The QC files are read in threads, a large dataset has tens of thousands
    registrations = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(
            pool.map(
                lambda s: _session_row(s, qc_dir, outdir, registrations, sign_flip),
                sessions,
            )
        )
    info = ["Session", "subject", "head_model"]
    table = pd.DataFrame(rows)
    table = table.drop(columns=[c for c in table.columns if table[c].isna().all()])
    # The metrics in a fixed order, then the manifest's own columns
    columns = [c for c in METRICS if c in table.columns]
    columns += [c for c in table.columns if c not in info and c not in METRICS]
    table = table[info + columns]
    if outdir is not None:
        _copy_plots(table, qc_dir, outdir)
    if metrics is not None:
        table = table.join(metrics, on="Session")

    stages, legend = _pipeline_view(qc_dir)
    data = json.loads(table.to_json(orient="split", double_precision=6))
    data = {
        "columns": data["columns"],
        "rows": data["data"],
        "stages": stages,
        "legend": legend,
        "captions": CAPTIONS,
        "group_captions": _group_captions(stages),
    }
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    data_json = json.dumps(data).replace("</", "<\\/")
    report = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>QC Report</title>
<style>{CSS}</style>
</head>
<body>
<header>
<h1>QC Report</h1>
<span id="session-controls">
<input type="text" id="filter" placeholder="Filter sessions..." oninput="update()">
<label><input type="checkbox" id="only-flagged" onchange="update()"> highlighted only</label>
<span id="count"></span>
</span>
<span class="info">&#8593;&#8595; sessions &nbsp; &#8592;&#8594; plots &nbsp; shift+&#8592;&#8594; stages &nbsp; | &nbsp; Generated: {timestamp}</span>
</header>
<nav id="pipeline"><div id="stages"></div><div id="legend"></div></nav>
<main>
<div id="table-pane">
<div id="table-scroll"><table id="table"></table></div>
<div id="pager">
<button onclick="select((Math.floor(selected / pageSize) - 1) * pageSize)">&#9664;</button>
<span id="page"></span>
<button onclick="select((Math.floor(selected / pageSize) + 1) * pageSize)">&#9654;</button>
</div>
</div>
<div id="divider" title="Drag to resize"></div>
<div id="plot-pane">
<div id="stage-head"></div>
<div id="tabs"></div>
<div id="plots"></div>
</div>
</main>
<script>const DATA = {data_json};{JS}</script>
</body>
</html>"""

    output_path = qc_dir / output_file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report)
    print(f"Report saved: {output_path}")
    return output_path
