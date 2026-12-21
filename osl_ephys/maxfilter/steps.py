"""The ``maxfilter`` section of a config: signal space separation (SSS) of
the session's recording, before preprocessing.

Its one step, ``maxfilter``, runs MEGIN's MaxFilter (``program: maxfilter``,
the default; it needs the license, so this section then runs on the
computer that has it) or MNE-Python's Maxwell filter (``program: mne``; no
license needed), with the same options.

Either writes the maxfiltered recording to ``outdir/maxfilter/<id>/``
(named with BIDS's ``proc`` entity, e.g. ``..._proc-tsss_meg.fif``), and
the ``preproc`` section reads it in place of the raw recording. With
``save_with_raw: true`` the file goes next to the raw recording instead (in
a BIDS dataset, with its sidecar files), e.g. to share it with the raw data.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from osl_ephys.pipeline.registry import step

logger = logging.getLogger("osl_ephys")

PROGRAMS = ("maxfilter", "mne")

# MaxFilter's options that MNE's Maxwell filter has under another name
_TO_MNE = {"inorder": "int_order", "outorder": "ext_order", "frame": "coord_frame"}

# MaxFilter's options that MNE's Maxwell filter has no equivalent of
_MAXFILTER_ONLY = (
    "maxpath",
    "movecompinter",
    "nomovecompinter",
    "autobad_dur",
    "badlimit",
    "linefreq",
    "hpisubt",
    "force",
    "skip",
    "hpie",
    "hpig",
    "size_limit_gb",
    "autobad_scan_dur",
    "overwrite",
    "dryrun",
)

# MNE's names for the options that are MaxFilter's here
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


@step("maxfilter")
def maxfilter(dataset, userargs):
    """Signal space separation (SSS or tSSS) of the session's ``raw_file``.

    ``program`` chooses the program: ``maxfilter`` (the default) runs
    MEGIN's MaxFilter (:func:`~osl_ephys.maxfilter.run_maxfilter`; it needs
    the license), ``mne`` runs MNE-Python's Maxwell filter
    (:func:`~osl_ephys.maxfilter.mne_maxwell.maxwell_filter`; no license
    needed). The options are MaxFilter's (``mode``, ``scanner``, ``tsss``,
    ``st``, ``corr``, ``movecomp``, ``headpos``, ``trans``, ``origin``,
    ``bads``, ``autobad``, ...); with ``program: mne`` those MNE-Python has work
    the same, the others are ignored with a warning, and MNE-Python's own options
    can be added (e.g. ``int_order``).

    At OHBA, a study recorded on several scanners can give each session its
    scanner in a ``scanner`` column of the sessions (``VectorView``,
    ``VectorView2`` or ``Neo``): it is used when the config has none of
    ``scanner``, ``cal`` and ``ctc``.

    The result goes to the session's folder of the stage
    (``outdir/maxfilter/<id>``), or with ``save_with_raw: true`` next to the
    raw recording, and becomes the session's data for the sections that
    follow.
    """
    program = str(userargs.pop("program", "maxfilter")).lower()
    if program not in PROGRAMS:
        raise ValueError(
            f"program must be one of {', '.join(PROGRAMS)}, got {program!r}."
        )
    userargs.pop("target", None)
    # An OHBA session's own scanner, when the config gives no calibration files
    scanner = dataset["session"].get("scanner")
    if scanner and not any(k in userargs for k in ("scanner", "cal", "ctc")):
        userargs["scanner"] = scanner
    save_with_raw = userargs.pop("save_with_raw", False)
    dryrun = bool(userargs.get("dryrun"))
    run = _run_mne if program == "mne" else _run_maxfilter
    out = run(dataset, userargs)
    if save_with_raw and not dryrun:
        out = _with_raw(out, dataset["session"])
    dataset["maxfilter_file"] = str(out)
    logger.info(f"Maxfiltered file: {out}")
    # The data of the stages that follow
    dataset.setdefault("outputs", {})["raw"] = str(out)
    return dataset


def _outdir(dataset) -> Path:
    outdir = Path(dataset["paths"]["session_dir"])
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir


def _run_maxfilter(dataset, userargs):
    """MEGIN's MaxFilter; the file it writes."""
    from osl_ephys.maxfilter.maxfilter import output_file, run_maxfilter

    raw_file = _raw_file(dataset)
    outdir = _outdir(dataset)
    run_maxfilter([raw_file], str(outdir), **userargs)
    out = output_file(
        raw_file,
        str(outdir),
        mode=userargs.get("mode", "standard"),
        tsss=userargs.get("tsss", False),
        trans=userargs.get("trans"),
    )
    return out


def _mne_options(options):
    """MaxFilter's options as those of the MNE-Python Maxwell filter."""
    options = dict(options)
    for mne_name, name in _MNE_NAMES.items():
        if mne_name in options:
            options[name] = options.pop(mne_name)
    if options.get("st_duration") is not None:
        options["tsss"] = True
        options["st"] = options.pop("st_duration")
    options.pop("st_duration", None)
    # (Those switched off, e.g. by the command line's defaults, go silently)
    ignored = [k for k in _MAXFILTER_ONLY if options.pop(k, None) not in (None, False)]
    if ignored:
        logger.warning(
            f"Not used with program: mne (MaxFilter options): {', '.join(ignored)}"
        )
    for name, mne_name in _TO_MNE.items():
        if name in options:
            options[mne_name] = options.pop(name)
    # MaxFilter's mode: multistage (and cbu) first find the bad channels
    mode = options.pop("mode", "standard")
    options.setdefault("autobad", mode in ("multistage", "cbu"))
    if mode == "cbu":
        # tSSS with movement compensation, then to the default head position
        options.setdefault("tsss", True)
        options.setdefault("movecomp", True)
        options.setdefault("trans", "default")
    # MaxFilter's origin is in mm, MNE's in meters
    if options.get("origin") is not None and not isinstance(options["origin"], str):
        options["origin"] = [float(x) / 1000 for x in options["origin"]]
    # MaxFilter's bad channels are numbers ("2233 2312")
    if isinstance(options.get("bads"), str):
        options["bads"] = [
            b if b.startswith("MEG") else f"MEG{b}" for b in options["bads"].split()
        ]
    return options


def _run_mne(dataset, userargs):
    """MNE-Python's Maxwell filter; the file it wrote, named as MaxFilter's."""
    import mne

    from osl_ephys.maxfilter.maxfilter import output_file
    from osl_ephys.maxfilter.mne_maxwell import maxwell_filter

    session = dataset["session"]
    raw_file = _raw_file(dataset)
    options = _mne_options(userargs)
    if session.get("bids_root"):
        from osl_ephys.pipeline import bids

        raw = bids.read_raw(session)
    else:
        raw = mne.io.read_raw_fif(raw_file, preload=True, verbose=False)
    outdir = _outdir(dataset)
    out = output_file(
        raw_file,
        str(outdir),
        tsss=options.get("tsss", False),
        trans=options.get("trans"),
    )
    if options.pop("headpos", False):
        options["head_pos_file"] = out.replace(".fif", "_headpos.pos")
    raw = maxwell_filter(raw, **options)
    raw.save(out, overwrite=True, verbose=False)
    return out
