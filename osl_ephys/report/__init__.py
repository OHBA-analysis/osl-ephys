"""The QC report.

The report starts with the pipeline: a box per stage, in the order the
stages ran, in a lane per grouping (each recording, each subject, all
sessions, ...) with a colour per lane. Clicking a stage opens its QC: a
table of its sessions (or subjects, or units) with the numbers the stage
saved, next to the plots of the selected one, organised in tabs, each plot
with what it shows and what to look for. A number that points to a problem
is flagged, with the reason, and leads to the tab with the evidence.

Each stage saves its numbers (``summary.json``) and plots (WebP) in the QC
directory as it runs; the report is built from whatever has been saved so
far, and only the plots of the selected session are loaded, so it works for
datasets with tens of thousands of sessions. The report and its plots are
all in the QC directory, which can be moved or served on its own.

What the report shows for each kind of stage is set in
:mod:`osl_ephys.report.content`.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from osl_ephys.report import build, content, page
from osl_ephys.report.figures import headless, read_json, save_figure, save_summary

__all__ = ["generate_report", "headless", "save_figure", "save_summary"]


def generate_report(
    qc_dir, sessions, outdir=None, metrics=None, output_file="report.html"
) -> Path:
    """Generate the QC report.

    Parameters
    ----------
    qc_dir : str or Path
        The QC directory. The stages' QC is read from here and the report is
        written here.
    sessions : list of dict
        The sessions: each has an ``id``, and a ``subject`` and
        ``head_model_id`` when they differ from it.
    outdir : str or Path, optional
        The output directory. If given, the surface extraction,
        coregistration and logs are read from here, and the surface and
        coregistration plots are copied into the QC directory.
    metrics : pandas.DataFrame, optional
        More columns for the table of the first preproc stage, indexed by
        session id.
    output_file : str, optional
        Filename of the report, in ``qc_dir``.

    Returns
    -------
    path : Path
        The report.
    """
    qc_dir = Path(qc_dir)
    outdir = Path(outdir) if outdir is not None else None
    sessions = build.complete_sessions(list(sessions), outdir)
    if outdir is not None:
        build.copy_plots(sessions, qc_dir, outdir)
    stages, lanes, flow = build.views(qc_dir, sessions, outdir, metrics)
    if outdir is not None:
        _add_statuses(stages, outdir)
    subjects = {s["subject"] for s in sessions}
    data = {
        "stages": stages,
        "lanes": lanes,
        "flow": flow,
        "threshold": content.RELATIVE_THRESHOLD,
        "key": [
            [key, label, content.LANE_COLOURS[key]]
            for key, label in [
                ("session", "session"),
                ("subject", "subject"),
                ("visit", "visit"),
                ("task", "task / condition"),
                ("group", "group column (e.g. patients, controls)"),
                ("all", "all sessions"),
            ]
        ],
        "meta": f"{len(sessions)} sessions of {len(subjects)} subjects",
    }
    report = page.render(data, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    output_path = qc_dir / output_file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report)
    print(f"Report saved: {output_path}")
    return output_path


def _add_statuses(stages, outdir):
    """Each session's status in the run of its stage (ok, finished with
    warnings, failed), from the run's ``summary.csv``."""
    from osl_ephys.pipeline import record

    logs = {r["name"]: r.get("logs") for r in record.load(outdir / "pipeline.json")}
    for view in stages:
        if view.get("table") != "sessions" or not logs.get(view["id"]):
            continue
        summary = outdir / logs[view["id"]] / "summary.csv"
        if not summary.exists():
            continue
        with open(summary) as f:
            statuses = {r["id"]: r for r in csv.DictReader(f)}
        for row in view["rows"]:
            found = statuses.get(row["id"])
            if found:
                row["status"], row["message"] = found["status"], found["message"]
