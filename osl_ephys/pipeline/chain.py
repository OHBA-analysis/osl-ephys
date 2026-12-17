"""Running the stages of a config on one session.

:func:`run_chain` runs a config's per-session stages (everything but group
stages) on one session, one stage after the other. Each stage reads the
latest data that the stages before it wrote for the session (see
:func:`session_inputs`), and records which files it wrote in the session's
record file (``provenance/<id>.json``), so that the stages after it, and later runs, can find
them.
"""

from __future__ import annotations

import hashlib
import logging
import time
from copy import deepcopy
from pathlib import Path

import mne
import numpy as np

from osl_ephys.pipeline import config as cfg
from osl_ephys.pipeline import manifest, provenance, record, registry
from osl_ephys.pipeline.layout import make_layout, qc_folder
from osl_ephys.utils import logger as osl_logger
from osl_ephys.io.file_handling import find_run_id
from osl_ephys.utils.misc import set_random_seed

logger = logging.getLogger("osl_ephys")

# The runner's own entries of a session's dataset: what it was given and where
# things go. They are not results, so they are not written with the outputs
RUNNER_KEYS = (
    "session",
    "paths",
    "covs",
    "qc_dir",
    "log_dir",
    "surface_extraction_method",
    "maxfilter_file",
    "outnames",
    "provenance",
    "stage",
    "outputs",
    "session_files",
    "inputs",
)


def run_chain(
    config,
    session,
    outdir=None,
    qc_dir=None,
    log_dir=None,
    extra_funcs=None,
    covs=None,
    overwrite=False,
    random_seed="auto",
    verbose="INFO",
    mneverbose="WARNING",
    surface_extraction_method="fsl",
    pipeline=None,
):
    """Run the session stages of a config on one session, in order.

    Parameters
    ----------
    config : str, list or dict
        The config (see :mod:`osl_ephys.pipeline.config`). Its group stages
        are left out: they run in :func:`~osl_ephys.pipeline.run_batch`.
    session : dict, str or mne.io.Raw
        A session from the manifest, the path of a raw file, or a Raw
        object already in memory.
    outdir : str, optional
        Output directory. Without it nothing is written: preproc stages run
        in memory, one after the other, and the other stages cannot run.
    qc_dir : str, optional
        Directory for the QC report; no report is made without it.
    log_dir : str, optional
        Directory for the log files of the source-reconstruction steps.
    extra_funcs : list of callable, optional
        Custom steps.
    covs : dict, optional
        Covariates for the GLM steps; the session's own columns (see
        :mod:`osl_ephys.pipeline.manifest`) by default.
    overwrite : bool, optional
        Rerun a preproc stage whose outputs exist.
    random_seed : 'auto', int or None, optional
        Seed for Python and NumPy; 'auto' draws one.
    verbose, mneverbose : str, optional
        Logging levels of osl-ephys and MNE-Python.
    surface_extraction_method : {'fsl', 'freesurfer'}, optional
        Passed to the source-reconstruction steps.
    pipeline : list of dict, optional
        All the stages of the output directory, in order (see
        :mod:`osl_ephys.pipeline.record`); by default the config's. Each
        stage reads the latest data that the stages before it in this list
        wrote for the session.

    Returns
    -------
    dataset : dict
        What the last stage produced (``raw``, ``events``, ``epochs``,
        ``event_id``, ``ica``, ``fig``) plus ``session``, ``paths`` and the
        ``outputs`` of the last stage.
    """
    config = cfg.load_config(config)
    cfg.validate(config, extra_funcs)
    session = _as_session(session)
    stages = [s for s in config["stages"] if s.level == "session"]
    if outdir is None:
        writing = [s.name for s in stages if s.section != "preproc"]
        if writing:
            raise ValueError(
                f"Stages {writing} write their output to outdir, which was not given."
            )
    layout = make_layout(outdir) if outdir is not None else None
    if pipeline is None:
        cfg.check_inputs(config["stages"])
        pipeline = [record.entry(s) for s in config["stages"]]

    # Inside a worker the session logger already captures the package logger;
    # setting it up again would point its handlers at the previous session
    if getattr(osl_logger.osl_logger, "already_setup", False):
        osl_logger.set_level(verbose)
    else:
        osl_logger.set_up(prefix=session["id"], level=verbose, startup=False)
    mne.set_log_level(mneverbose)
    if random_seed == "auto":
        set_random_seed()
    elif random_seed is not None:
        set_random_seed(random_seed)

    dataset = {
        "raw": session.pop("raw", None),
        "events": None,
        "epochs": None,
        "event_id": config["meta"]["event_codes"],
        "ica": None,
        "fig": {},
        "covs": (
            dict(covs)
            if covs is not None
            else {
                k: manifest._as_number(v)
                for k, v in session.items()
                if k not in manifest.FILE_COLUMNS
            }
        ),
        "session": session,
        "paths": {},
        "outputs": {},
        "qc_dir": qc_dir,
        "log_dir": log_dir,
        "surface_extraction_method": surface_extraction_method,
    }
    common = dict(
        layout=layout,
        pipeline=pipeline,
        meta=config["meta"],
        qc_dir=qc_dir,
        extra_funcs=extra_funcs,
        overwrite=overwrite,
    )
    if layout is not None:
        _record_session(layout, session)
    for stage in stages:
        dataset = _run_stage(stage, dataset, **common)
    return dataset


def _as_session(session) -> dict:
    """The session as a dict, whether it was given as a dict, a file name
    or a Raw object."""
    if isinstance(session, (str, Path)):
        return {"id": find_run_id(str(session)), "raw_file": str(session)}
    if isinstance(session, mne.io.BaseRaw):
        name = (
            session.filenames[0]
            if session.filenames and session.filenames[0]
            else "raw"
        )
        return {"id": find_run_id(str(name)), "raw": session}
    if "id" not in session:
        raise ValueError(f"The session has no 'id': {session}")
    return dict(session)


# The session columns its record keeps, so that a later run (or the ICA
# review, or the report) given only its id still knows its subject, head model
# and, for the BIDS layout, the parts of its BIDS name
RECORDED_COLUMNS = (
    "subject",
    "mri_id",
    "head_model_id",
    "visit",
    "task",
    "acquisition",
    "run",
)


def recorded_session(layout, id) -> dict:
    """What the session's record knows of it: the columns of
    ``RECORDED_COLUMNS`` and its BIDS ``datatype`` (the latest of each)."""
    known = {}
    for entry in provenance.read_records(layout.record_file({"id": id})):
        if entry["section"] == "session":
            known.update(
                {
                    k: v
                    for k, v in entry.items()
                    if k in RECORDED_COLUMNS or k == "datatype"
                }
            )
    return known


def _record_session(layout, session):
    """Note the session's subject and head model in its record file.
    A later run that is given only the session ids (e.g. for a group stage)
    can then still find the subject's surfaces and the coregistration."""
    known = {k: session[k] for k in RECORDED_COLUMNS if k in session}
    if known:
        provenance.write_record(
            layout.record_file(session), provenance.record("session", **known)
        )


# Sections whose stages work on sensor data
SENSOR_SECTIONS = ("coreg", "source_recon", "parcellation")


def source_space_stages(pipeline) -> set:
    """Names of the stages whose data is in source space.

    A parcellation stage writes parcel time courses; a stage that reads
    them (its ``input``, or else the stage before it) keeps them in source
    space, e.g. the sign flip, or a preproc stage that epochs them. A
    maxfilter stage is always in sensor space.

    Parameters
    ----------
    pipeline : list of dict
        The stages of the output directory, in order.

    Returns
    -------
    names : set of str
    """
    names, previous = set(), None
    for entry in pipeline:
        options = (entry.get("config") or {}).get(entry["section"])
        reads = options.get("input") if isinstance(options, dict) else None
        if entry["section"] == "parcellation" or (
            entry["section"] != "maxfilter" and (reads or previous) in names
        ):
            names.add(entry["name"])
        previous = entry["name"]
    return names


def session_inputs(layout, session, pipeline, stage) -> dict:
    """The files a stage reads for a session.

    Each stage writes files of some kinds: ``raw`` (a data file), ``glm``,
    ``epochs``, ... A stage reads, of each kind, the file that the stages
    before it (in the order of ``pipeline``) wrote last for the session. A
    stage with ``input`` reads the files of that stage instead.

    A coreg, source_recon or parcellation stage needs sensor data, so it
    reads the latest data in sensor space: it skips the data of parcellation
    stages and of the stages that read theirs, such as the sign flip.

    When the stages before it wrote no data file, a coreg, source_recon,
    parcellation or group stage reads, in this order: the session's
    ``preproc_file``, the data of a preproc stage named preproc
    (``preproc/<id>/<id>_preproc-raw.fif``, which is also where osl-ephys
    v2 put it when its output directory was ``preproc``), or the session's
    ``raw_file``. A group stage also reads that stage's GLM, if there is
    one.

    Parameters
    ----------
    layout : Layout
        The output directory.
    session : dict
        The session.
    pipeline : list of dict
        The stages of the output directory, in order.
    stage : Stage
        The stage.

    Returns
    -------
    inputs : dict
        ``{kind: Path}`` of the files that exist.
    """
    names = [r["name"] for r in pipeline]
    before = names[: names.index(stage.name)] if stage.name in names else names
    if stage.input is not None:
        before = [stage.input]
    outputs = {
        provenance.stage_of(e): e.get("outputs") or {}
        for e in provenance.read_records(layout.record_file(session))
    }
    in_source_space = set()
    if stage.input is None and stage.section in SENSOR_SECTIONS:
        in_source_space = source_space_stages(pipeline)
    inputs = {}
    for name in before:
        for kind, path in outputs.get(name, {}).items():
            if kind == "raw" and name in in_source_space:
                continue
            if isinstance(path, str) and Path(path).exists():
                inputs[kind] = Path(path)
    if stage.section in ("maxfilter", "preproc") or "raw" in inputs:
        return inputs
    # The sensor data given in the manifest, left by a run that did not
    # record it, or the recording itself when the stages before wrote no data
    preproc_dir = layout.session_dir(session, "preproc")
    unrecorded = [
        session.get("preproc_file"),
        preproc_dir / f"{session['id']}_preproc-raw.fif",
        # A folder of preprocessed files without a folder per session (a
        # preproc_dir of an earlier version)
        layout.stage_dir("preproc") / f"{session['id']}_preproc-raw.fif",
        session.get("raw_file"),
    ]
    glm_file = preproc_dir / f"{session['id']}_glm.pkl"
    if stage.level == "group" and glm_file.exists():
        inputs.setdefault("glm", glm_file)
    for path in unrecorded:
        if path and Path(path).exists():
            inputs["raw"] = Path(path)
            break
    return inputs


def _run_stage(stage, dataset, layout, pipeline, meta, qc_dir, extra_funcs, overwrite):
    """Run one stage on the session: find what it reads, set its paths, run
    its steps, and record what it wrote."""
    session = dataset["session"]
    inputs = session_inputs(layout, session, pipeline, stage) if layout else {}
    context = record.contexts(pipeline).get(stage.name, {})
    dataset["stage"] = stage
    # The files the stage reads, by kind (raw, ica, glm, ...)
    dataset["inputs"] = {k: str(v) for k, v in inputs.items()}
    dataset["outputs"] = {}
    dataset["paths"] = (
        layout.stage_paths(session, stage, context, inputs.get("raw")) if layout else {}
    )
    logger.info(f"Stage '{stage.name}' ({stage.section})")
    if stage.section == "maxfilter":
        for name, userargs in stage.steps:
            step = registry.find_function(name, "maxfilter", extra_funcs)
            logger.info(f"Running {name}")
            dataset = step.func(dataset, deepcopy(userargs))
        _write_stage_record(layout, session, stage, dataset)
    elif stage.section == "preproc":
        dataset = _run_preproc(
            stage, meta, dataset, inputs, layout, qc_dir, extra_funcs, overwrite
        )
    else:
        _run_source_stage(stage, dataset, layout, context, qc_dir, extra_funcs)
    return dataset


def _write_stage_record(layout, session, stage, dataset, steps=None, meta=None):
    """Note in the session's record file that the stage ran, with its steps
    and the files it wrote (``dataset["outputs"]``)."""
    if layout is None:
        return
    paths = dataset.get("paths") or {}
    sources = [
        str(p) for p in (paths.get("input_file") or session.get("raw_file"),) if p
    ]
    layout.describe(session, stage, dataset["outputs"], sources)
    provenance.write_record(
        layout.record_file(session),
        provenance.record(
            stage.section,
            steps=steps,
            meta=meta,
            stage=stage.name,
            outputs={k: str(v) for k, v in dataset["outputs"].items()},
        ),
    )


def _done(layout, session, stage) -> dict | None:
    """The files a preproc stage wrote for the session in an earlier run,
    if it ran and they all still exist; None otherwise. For an output
    directory of an earlier version of osl-ephys: its data file, if it
    exists."""
    for entry in provenance.read_records(layout.record_file(session)):
        if provenance.stage_of(entry) == stage.name and entry.get("outputs"):
            outputs = entry["outputs"]
            if all(Path(p).exists() for p in outputs.values()):
                return outputs
            return None
    out_file = layout.preproc_file(session, stage)
    if out_file.exists():
        return {"raw": str(out_file)}
    return None


def _run_preproc(stage, meta, dataset, inputs, layout, qc_dir, extra_funcs, overwrite):
    """Run a preproc stage on the session.

    It is skipped if it already wrote its files in an earlier run (unless
    ``overwrite``). Otherwise it reads its input, runs its steps, writes
    what they made or changed (see :func:`_not_saved`), records that, and
    saves its QC.
    """
    from osl_ephys.preproc.dataset import (
        append_preproc_info,
        import_data,
        write_dataset,
    )

    session = dataset["session"]
    if layout is not None and not overwrite:
        done = _done(layout, session, stage)
        if done is not None:
            logger.info(
                f"Skipping preprocessing stage '{stage.name}': its outputs exist "
                "(pass overwrite=True to rerun)."
            )
            dataset["outputs"] = done
            dataset["raw"] = None
            _write_stage_record(layout, session, stage, dataset)
            return dataset

    # Without an output directory the stages pass the data on in memory;
    # with one each reads what the stages before it wrote
    if layout is not None or dataset["raw"] is None:
        input_file = inputs.get("raw") or session.get("raw_file")
        if dataset["raw"] is not None and not inputs.get("raw"):
            pass  # the Raw object the session was given
        elif input_file is None:
            raise ValueError(
                f"Session '{session['id']}' has no raw_file and no raw object."
            )
        elif session.get("bids_root") and not inputs.get("raw"):
            # A recording of a BIDS dataset, with its sidecar files
            from osl_ephys.pipeline import bids

            dataset["raw"] = bids.read_raw(session)
        else:
            dataset["raw"] = import_data(str(input_file))
        for key in ("events", "epochs", "ica"):
            dataset[key] = None
        dataset["fig"] = {}

    before = (
        _fingerprint(dataset["raw"])
        if layout is not None and stage.save is None
        else None
    )
    fitted = False
    for name, userargs in stage.steps:
        userargs = deepcopy(userargs)
        step = registry.find_function(
            name, "preproc", extra_funcs, target=userargs.get("target", "raw")
        )
        logger.info(f"Running {name}")
        dataset = step.func(dataset, userargs)
        fitted = fitted or name == "glm_fit"

    dataset = append_preproc_info(
        dataset, {"meta": meta, "stages": [stage]}, extra_funcs
    )

    if layout is not None:
        unsaved = _not_saved(stage, dataset, before, fitted)
        if unsaved:
            logger.info(
                f"Not saved by stage '{stage.name}': {', '.join(sorted(unsaved))}"
            )
        # The data decides its BIDS data type (EEG picked from MEG+EEG is
        # eeg), which the session's record keeps for later runs, the ICA
        # review and the report
        datatype = session.get("datatype")
        layout.adopt_datatype(
            session,
            dataset["raw"] if dataset["raw"] is not None else dataset["epochs"],
        )
        if session.get("datatype") != datatype:
            provenance.write_record(
                layout.record_file(session),
                provenance.record("session", datatype=session["datatype"]),
            )
        layout.session_dir(session, stage).mkdir(parents=True, exist_ok=True)
        outnames = write_dataset(
            dataset,
            layout.outbase(session, stage),
            session["id"],
            ftype=layout.raw_ftype(stage, session),
            overwrite=overwrite,
            skip=list(RUNNER_KEYS) + sorted(unsaved),
        )
        dataset["outnames"] = outnames
        dataset["outputs"] = {k: v for k, v in outnames.items() if isinstance(v, str)}
        _write_stage_record(
            layout,
            session,
            stage,
            dataset,
            steps=[{n: kw} for n, kw in stage.steps],
            meta=meta,
        )
        if qc_dir is not None:
            _preproc_report(dataset, qc_dir, qc_folder(stage, "preproc"))
    return dataset


def _fingerprint(raw):
    """A short code that changes whenever the data changes: computed from
    the samples, the channel names, the bad channels, the sampling rate and
    the annotations. (Not from the description, which every stage adds its
    record to.) Comparing it before and after a stage tells whether the
    stage changed the data. It takes about a second per GB."""
    if raw is None:
        return None
    data = raw._data if getattr(raw, "preload", False) else raw.get_data()
    digest = hashlib.blake2b(digest_size=16)
    digest.update(np.ascontiguousarray(data).tobytes())
    digest.update(
        repr(
            (
                raw.ch_names,
                raw.info["bads"],
                raw.info["sfreq"],
                raw.first_samp,
                raw.annotations.onset.tolist(),
                raw.annotations.duration.tolist(),
                list(raw.annotations.description),
            )
        ).encode()
    )
    return digest.hexdigest()


def _not_saved(stage, dataset, before, fitted) -> set:
    """Which results a preproc stage does not write.

    With the stage option ``save``: everything that is not in its list
    (figures are always written).

    Without it, the stage writes what it made or changed, and not what it
    only read:

    - the data is not written when no step changed it (``before`` is its
      fingerprint when the stage started);
    - the epochs (or time-frequency data) are not written when a GLM was
      fitted on them in the stage (``fitted``): the GLM is the result.
    """
    results = {k for k, v in dataset.items() if k not in RUNNER_KEYS and v is not None}
    if stage.save is not None:
        return results - set(stage.save) - {"fig"}
    unsaved = set()
    if "raw" in results and _fingerprint(dataset["raw"]) == before:
        unsaved.add("raw")
    if fitted:
        unsaved |= {"epochs", "tfr"} & results
    return unsaved


def _preproc_report(dataset, qc_dir, folder):
    """Save the session's preprocessing QC (numbers and plots) for the
    report, in ``qc_dir/<folder>/<id>``."""
    from osl_ephys.preproc.qc import save_qc_plots

    save_qc_plots(
        qc_dir,
        dataset["session"]["id"],
        dataset["raw"],
        ica=dataset["ica"],
        events=dataset["events"],
        event_id=dataset["event_id"],
        epochs=dataset["epochs"],
        custom_figures=dataset["fig"] or None,
        folder=folder,
    )


def _written_files(dataset, started) -> dict:
    """The coregistration and source reconstruction files a coreg,
    source_recon or parcellation stage wrote for the session: those of the
    coregistration transform, forward model, source grid, BEM solution,
    beamformer filters and minimum-norm inverse operator that were written
    after the stage started.

    The steps after the stage still find these files by their usual names in
    the stage's folders; the record says which files each stage made.
    """
    from osl_ephys.session import Session
    from osl_ephys.source_recon.freesurfer import FreeSurferFilenames

    session = Session.from_dataset(dataset)
    freesurfer = FreeSurferFilenames(session)
    candidates = {
        "transform": [session.coreg.head_scaledmri_t_file, freesurfer.trans_file],
        "forward_model": [session.fwd_model_file, freesurfer.fwd_model_file],
        "source_grid": [session.mni_grid_file],
        "bem_solution": [session.bem_solution_file],
        "filters": [session.filters_file],
        "inverse_operator": [freesurfer.inverse_operator_file],
    }
    written = {}
    for kind, paths in candidates.items():
        for path in map(Path, paths):
            # A second's slack for file systems that store whole seconds
            if path.exists() and path.stat().st_mtime >= started - 1:
                written[kind] = str(path)
                break
    return written


def _save_stage_figures(figures, stage, session, layout, qc_dir):
    """Save the figures the steps of a coreg, source_recon or parcellation
    stage put in ``dataset["fig"]``: as PNG in the session's folder (named by
    the layout), and in ``qc_dir/custom/<id>`` for the report's Custom tab.
    The file names start with the stage's name."""
    import matplotlib.pyplot as plt

    from osl_ephys.report import save_figure

    id_ = session["id"]
    for name, fig in figures.items():
        filename = f"{stage.name}_{name}"
        path = layout.figure_file(session, stage, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        if qc_dir is not None:
            save_figure(
                fig, Path(qc_dir) / "custom" / id_ / f"{filename}.webp", close=False
            )
        plt.close(fig)


def _run_source_stage(stage, dataset, layout, context, qc_dir, extra_funcs):
    """Run a coreg, source_recon or parcellation stage on the session.

    The stage is recorded (see :mod:`osl_ephys.pipeline.provenance`): steps
    that run once per subject (e.g. surface extraction) in the subject's
    surfaces folder, the other steps in the session's record file. A parcellation
    stage also copies the records of the coregistration and source
    reconstruction it used into the parcel file, so that the file says how
    it was made.
    """
    session = dataset["session"]
    paths = dataset["paths"]
    if stage.section == "parcellation":
        used = {
            context.get("coreg", "coreg"),
            context.get("source_recon", "source_recon"),
        }
        earlier = [
            e
            for e in provenance.read_records(
                paths["surfaces_dir"] / provenance.RECORD_FILE
            )
            + provenance.read_records(paths["record_file"])
            if e["section"] in ("coreg", "source_recon")
            and provenance.stage_of(e) in used
        ]
        earlier.sort(key=lambda e: provenance.SECTIONS.index(e["section"]))
        dataset["provenance"] = earlier + [
            provenance.record(
                stage.section,
                steps=[{n: kw} for n, kw in stage.steps],
                stage=stage.name,
            )
        ]
    # A stage's steps work out their session files afresh
    dataset.pop("session_files", None)
    started = time.time()
    recorded = {"subject": [], "session": []}
    made_before = set(dataset["fig"])
    for name, userargs in stage.steps:
        step = registry.find_function(name, stage.section, extra_funcs)
        logger.info(f"Running {name}")
        dataset = step.func(dataset, deepcopy(userargs))
        recorded[step.per].append({name: userargs})
    if recorded["subject"]:
        provenance.write_record(
            paths["surfaces_dir"] / provenance.RECORD_FILE,
            provenance.record(
                stage.section, steps=recorded["subject"], stage=stage.name
            ),
        )
    # (A parcellation stage can beamform too: beamform_and_parcellate)
    if paths:
        dataset["outputs"].update(_written_files(dataset, started))
    _write_stage_record(
        layout, session, stage, dataset, steps=recorded["session"] or None
    )
    made = {k: dataset["fig"][k] for k in set(dataset["fig"]) - made_before}
    if layout is not None:
        _save_stage_figures(made, stage, session, layout, qc_dir)
