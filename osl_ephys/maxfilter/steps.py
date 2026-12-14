"""The ``maxfilter`` section of a config: signal space separation (SSS) of
the session's recording, before preprocessing, with either program:

- ``maxfilter``: MEGIN's MaxFilter (licensed), on the computer that has the
  license;
- ``maxwell_filter``: MNE-Python's Maxwell filter (no license needed), with
  the same options.

Either writes the maxfiltered file to ``outdir/maxfilter/<id>/`` (named with
BIDS's ``proc`` entity, e.g. ``..._proc-tsss_meg.fif``), and the ``preproc``
section reads it in place of the raw file. With ``save_with_raw: true`` the
file goes next to the raw recording instead (in a BIDS dataset, with its
sidecar files), e.g. to share it with the raw data.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from osl_ephys.pipeline.registry import step

logger = logging.getLogger("osl_ephys")

# MNE's names for the options of maxwell_filter that have MaxFilter's names
_MNE_NAMES = {
    "calibration": "cal",
    "cross_talk": "ctc",
    "st_correlation": "corr",
    "destination": "trans",
}


def _raw_file(dataset) -> str:
    session = dataset["session"]
    if "raw_file" not in session:
        raise ValueError(f"Session '{session['id']}' has no raw_file to maxfilter.")
    return str(session["raw_file"])


def _with_raw(path, session) -> str:
    """Move a maxfiltered file next to the session's raw recording; in a BIDS
    dataset, with the sidecar files of a recording (``_meg.json``, copied
    from the raw recording's and updated, and ``_channels.tsv``)."""
    import mne

    path = Path(path)
    target = Path(session["raw_file"]).parent / path.name
    shutil.move(str(path), target)
    if session.get("bids_root"):
        from osl_ephys.pipeline.bids import write_data_sidecars

        raw = mne.io.read_raw_fif(target, verbose=False)
        source = Path(str(session["raw_file"]).rsplit(".", 1)[0] + ".json")
        write_data_sidecars(
            target,
            raw,
            source_json=source,
            description="The recording after signal space separation (osl-ephys "
            "maxfilter section)",
            sources=[
                f"bids::{Path(session['raw_file']).relative_to(session['bids_root'])}"
            ],
        )
    logger.info(f"Saved next to the raw recording: {target}")
    return str(target)


def _done(dataset, out, save_with_raw) -> dict:
    """Record the maxfiltered file as the session's data for the sections
    that follow."""
    if save_with_raw:
        out = _with_raw(out, dataset["session"])
    dataset["maxfilter_file"] = str(out)
    logger.info(f"Maxfiltered file: {out}")
    dataset.setdefault("outputs", {})["raw"] = str(out)
    return dataset


@step("maxfilter")
def maxfilter(dataset, userargs):
    """Run MEGIN's MaxFilter on the session's ``raw_file``
    (:func:`~osl_ephys.maxfilter.run_maxfilter`; needs the license): the
    options are its keyword arguments (``mode``, ``scanner``, ``tsss``,
    ``headpos``, ``movecomp``, ``trans``, ...), and ``save_with_raw`` (put
    the result next to the raw recording). The output goes to the session's
    folder in the stage (``outdir/maxfilter/<id>``) and becomes the
    session's data for the sections that follow.
    """
    from osl_ephys.maxfilter.maxfilter import output_file, run_maxfilter

    raw_file = _raw_file(dataset)
    outdir = Path(dataset["paths"]["session_dir"])
    outdir.mkdir(parents=True, exist_ok=True)
    userargs.pop("target", None)
    save_with_raw = userargs.pop("save_with_raw", False)
    run_maxfilter([raw_file], str(outdir), **userargs)
    out = output_file(
        raw_file,
        str(outdir),
        mode=userargs.get("mode", "standard"),
        tsss=userargs.get("tsss", False),
        trans=userargs.get("trans"),
    )
    if userargs.get("dryrun"):
        save_with_raw = False
    return _done(dataset, out, save_with_raw)


@step("maxfilter")
def maxwell_filter(dataset, userargs):
    """SSS or tSSS with MNE-Python instead of MEGIN's MaxFilter (no license
    needed; :func:`~osl_ephys.maxfilter.mne_maxwell.maxwell_filter`).

    The options are those of the ``maxfilter`` step where MNE has them:
    ``scanner`` (the OHBA fine-calibration and cross-talk files, as the
    ``maxfilter`` step uses) or ``cal`` and ``ctc``; ``autobad`` (default
    true, as ``mode: multistage``); ``tsss`` with ``st`` (default 10 s) and
    ``corr`` (default 0.98); ``movecomp``; ``trans``; ``origin``;
    ``save_with_raw``; and MNE's other options, e.g. ``int_order``. MNE's
    own names (``calibration``, ``cross_talk``, ``st_duration``, ...) work
    too. The file is named and placed as the ``maxfilter`` step's.
    """
    import mne

    from osl_ephys.maxfilter.maxfilter import output_file
    from osl_ephys.maxfilter.mne_maxwell import maxwell_filter as run

    session = dataset["session"]
    raw_file = _raw_file(dataset)
    userargs.pop("target", None)
    save_with_raw = userargs.pop("save_with_raw", False)
    for mne_name, name in _MNE_NAMES.items():
        if mne_name in userargs:
            userargs[name] = userargs.pop(mne_name)
    if userargs.get("st_duration") is not None:
        userargs["tsss"] = True
        userargs["st"] = userargs.pop("st_duration")
    userargs.pop("st_duration", None)
    if session.get("bids_root"):
        from osl_ephys.pipeline import bids

        raw = bids.read_raw(session)
    else:
        raw = mne.io.read_raw_fif(raw_file, preload=True, verbose=False)
    raw = run(raw, **userargs)
    outdir = Path(dataset["paths"]["session_dir"])
    outdir.mkdir(parents=True, exist_ok=True)
    out = output_file(
        raw_file,
        str(outdir),
        tsss=userargs.get("tsss", False),
        trans=userargs.get("trans"),
    )
    raw.save(out, overwrite=True, verbose=False)
    return _done(dataset, out, save_with_raw)
