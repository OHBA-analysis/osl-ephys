"""Where a run keeps a session's data, ICA and review files: those of the
stage named preproc, in the output directory's layout (see
:mod:`osl_ephys.pipeline.layout`)."""

from __future__ import annotations

import json
from pathlib import Path

from osl_ephys.pipeline import provenance
from osl_ephys.pipeline.layout import make_layout


def _session(layout, id):
    """A session as its record knows it: its id, with its subject and the
    other columns the run recorded (which the BIDS layout names files by)."""
    from osl_ephys.pipeline.chain import recorded_session

    return recorded_session(layout, id) | {"id": id}


def _in_outdir(path, outdir):
    """A recorded output path, found under the output directory.

    The record keeps paths as the run gave them (e.g. relative to where it
    ran), so for a run reviewed from another directory, or copied, the
    recorded path would miss the file or point at another run's. The file
    is looked for under ``outdir`` by the end of its path, longest first;
    the recorded path is the fallback.
    """
    path = Path(path)
    parts = path.parts
    for k in range(1 if path.is_absolute() else 0, len(parts)):
        candidate = Path(outdir) / Path(*parts[k:])
        if candidate.exists():
            return candidate
    return path


def session_files(outdir, id):
    """The preprocessed file of a session and its QC directory."""
    layout = make_layout(outdir)
    session = _session(layout, id)
    recorded = {
        provenance.stage_of(e): e.get("outputs") or {}
        for e in provenance.read_records(layout.record_file(session))
    }
    raw = recorded.get("preproc", {}).get("raw")
    preproc_file = (
        _in_outdir(raw, outdir)
        if raw
        else Path(layout.preproc_file(session, "preproc"))
    )
    if not preproc_file.exists():
        raise FileNotFoundError(f"No preprocessed data for '{id}': {preproc_file}")
    return preproc_file, Path(outdir) / "qc"


def ica_files(outdir, id):
    """The session's ICA files, in the order they were fitted."""
    layout = make_layout(outdir)
    session = _session(layout, id)
    outbase = layout.outbase(session, "preproc")
    files = [Path(outbase.format(run_id=id, ftype="ica", fext="fif"))]
    n = 2
    while (
        path := Path(outbase.format(run_id=id, ftype=f"ica-{n}", fext="fif"))
    ).exists():
        files.append(path)
        n += 1
    if not files[0].exists():
        raise FileNotFoundError(f"No ICA for '{id}': {files[0]}")
    return files


def label_files(outdir, id):
    """Where the browser review keeps a session's decisions: the labels of
    the components and the bad segments, next to its ICA."""
    layout = make_layout(outdir)
    return layout.ica_label_files(_session(layout, id))


def review_files(outdir, id):
    """The browser review's label and bad segment files, if that route was used."""
    labels, bads = label_files(outdir, id)
    return (labels, bads) if labels.exists() else None


def sessions_with_ica(outdir):
    """The ids of the sessions of a run that have an ICA: those whose
    preprocessing recorded one, and (for a run without records) those with
    an ICA where the preproc stage writes it."""
    outdir = Path(outdir)
    ids = set()
    for record_file in (outdir / "provenance").glob("*.json"):
        for entry in json.loads(record_file.read_text()):
            if provenance.stage_of(entry) == "preproc" and "ica" in (
                entry.get("outputs") or {}
            ):
                ids.add(record_file.stem)
    layout = make_layout(outdir)
    if layout.kind == "stages":
        for path in layout.stage_dir("preproc").glob("*/*_ica.fif"):
            if path.name == f"{path.parent.name}_ica.fif":
                ids.add(path.parent.name)
    return sorted(ids)
