"""Where a run keeps a session's data, ICA and review files: those of the
stage named preproc (see :mod:`osl_ephys.pipeline.layout`)."""

from __future__ import annotations

from pathlib import Path

from osl_ephys.pipeline.layout import Layout


def session_files(outdir, id):
    """The preprocessed file of a session and its QC directory."""
    preproc_file = Layout(outdir).preproc_file({"id": id}, "preproc")
    if not preproc_file.exists():
        raise FileNotFoundError(f"No preprocessed data for '{id}': {preproc_file}")
    return preproc_file, Path(outdir) / "qc"


def ica_files(outdir, id):
    """The session's ICA files, in the order they were fitted."""
    session_dir = Layout(outdir).session_dir({"id": id}, "preproc")
    files = [session_dir / f"{id}_ica.fif"]
    n = 2
    while (session_dir / f"{id}_ica-{n}.fif").exists():
        files.append(session_dir / f"{id}_ica-{n}.fif")
        n += 1
    if not files[0].exists():
        raise FileNotFoundError(f"No ICA for '{id}': {files[0]}")
    return files


def review_files(outdir, id):
    """The browser review's label and bad segment files, if that route was used."""
    root = Layout(outdir).review_dir() / id
    return (
        (root / "label.txt", root / "bads.txt")
        if (root / "label.txt").exists()
        else None
    )


def sessions_with_ica(outdir):
    """The ids of the sessions of a run that have an ICA."""
    stage_dir = Layout(outdir).stage_dir("preproc")
    return sorted(p.parent.name for p in stage_dir.glob("*/*_ica.fif") if p.name == f"{p.parent.name}_ica.fif")
