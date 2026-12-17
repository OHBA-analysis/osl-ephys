"""Running a config on a set of sessions.

:func:`run_batch` runs the stages of a config in order. Session stages
(maxfilter, preproc, coreg, source_recon, parcellation) run on each session
separately, several sessions at a time. A group stage waits until the
stages before it have finished for every session, and then runs on the
sessions together. See the documentation page "How the pipeline works".
"""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path

from osl_ephys.pipeline import chain
from osl_ephys.pipeline import config as cfg
from osl_ephys.pipeline import manifest, provenance, record, registry, runner
from osl_ephys.pipeline.layout import make_layout, recorded_layout
from osl_ephys.utils import logger as osl_logger
from osl_ephys.utils.misc import set_random_seed

logger = logging.getLogger("osl_ephys")


def run_batch(
    config,
    sessions,
    outdir,
    n_workers=1,
    log_dir=None,
    qc_dir=None,
    preproc_dir=None,
    surfaces_dir=None,
    extra_funcs=None,
    covs=None,
    overwrite=False,
    random_seed="auto",
    verbose="INFO",
    mneverbose="WARNING",
    surface_extraction_method="fsl",
    layout=None,
):
    """Run a config's stages on a set of sessions, then make the QC report.

    The stages run in the order of the config. Stages that follow each
    other on single sessions run together, one session per worker. A group
    stage runs once the stages before it have finished for every session.
    A session that fails is left out of the stages after it.

    The output directory keeps a list of the stages that ran in it
    (``pipeline.json``), so that running a pipeline as several configs one
    after the other gives the same as running it as one (see
    :mod:`osl_ephys.pipeline.record`).

    Parameters
    ----------
    config : str, list or dict
        The config (see :func:`osl_ephys.pipeline.config.load_config`).
    sessions : list of dict, str or list of str
        The sessions (see :mod:`osl_ephys.pipeline.manifest`).
    outdir : str
        Output directory (see :mod:`osl_ephys.pipeline.layout`).
    n_workers : int, optional
        Sessions processed at the same time.
    log_dir : str, optional
        Directory for the per-session log files and ``summary.csv``;
        ``outdir/logs`` by default.
    qc_dir : str, optional
        Directory for the QC report; ``outdir/qc`` by default. Pass
        ``False`` for no report.
    preproc_dir : str, optional
        Another folder for the stage named preproc than ``outdir/preproc``,
        e.g. for preprocessed data kept elsewhere. Recorded in
        ``pipeline.json``, so that later runs, the QC report and the ICA
        review tools find it.
    surfaces_dir : str, optional
        Another folder for the surfaces of the subjects' MRIs (a folder per
        subject) than ``outdir/coreg/surfaces``; recorded in the same way.
    extra_funcs : list of callable, optional
        Custom steps.
    covs : None
        No longer used: covariates are columns of the sessions (see
        :func:`~osl_ephys.pipeline.manifest.add_covariates`), so that they
        stay with their session when another session fails.
    overwrite : bool, optional
        Rerun preproc stages that already wrote their output for a session,
        and replace a stage of an earlier run that this config changed (see
        :mod:`osl_ephys.pipeline.record`).
    random_seed : 'auto', int or None, optional
        Seed for Python and NumPy in every worker and group stage; 'auto'
        draws one. glmtools reseeds NumPy from the operating system for each
        permutation, so the permutations of a group GLM differ between runs.
    verbose, mneverbose : str, optional
        Logging levels of osl-ephys and MNE-Python.
    surface_extraction_method : {'fsl', 'freesurfer'}, optional
        Passed to the source-reconstruction steps.
    layout : {'stages', 'bids'}, optional
        How the output directory is organized: a folder per stage
        (``stages``, the default; see :mod:`osl_ephys.pipeline.layout`), or
        a BIDS derivatives dataset (``bids``; see
        :class:`osl_ephys.pipeline.bids.BIDSLayout`). An output directory
        keeps the layout it was first written with.

    Returns
    -------
    results : list of tuple
        For each session: its id, status ("ok", "partial" or "failed"),
        time taken in seconds, and the warnings or error message, over all
        its session stages (the worst status, the total time). Empty when
        the config has only group stages.
    """
    if covs is not None:
        raise TypeError(
            "run_batch no longer takes covs: give each session its covariates as "
            "columns, e.g. with osl_ephys.pipeline.add_covariates(sessions, table, "
            "on='subject'), or as columns of the sessions CSV."
        )
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(log_dir) if log_dir is not None else outdir / "logs"
    qc_dir = (
        None
        if qc_dir is False
        else Path(qc_dir) if qc_dir is not None else outdir / "qc"
    )

    config = cfg.load_config(config, require_event_codes=False)
    sessions = manifest.load_manifest(sessions)
    _bids_event_codes(config, sessions)
    cfg.check_event_codes(config)
    cfg.validate(config, extra_funcs, manifest.columns(sessions))
    record.keep_source(extra_funcs)
    cfg.check_versions(config)
    for stage in cfg.stages(config):
        if stage.by:
            manifest.group_by(sessions, stage.by)  # every session has a unit

    # The stages named as the output directory has them, and added to its record
    recorded = recorded_layout(outdir)
    if (
        layout is not None
        and recorded is not None
        and layout != recorded
        and record.load(outdir / "pipeline.json")
    ):
        raise ValueError(
            f"{outdir} has the '{recorded}' layout; it cannot be written with the "
            f"'{layout}' layout. Use another output directory."
        )
    layout = make_layout(
        outdir, layout, preproc_dir=preproc_dir, surfaces_dir=surfaces_dir
    )
    stages, pipeline = record.resolve(
        cfg.stages(config), record.load(layout.pipeline_file), overwrite, extra_funcs
    )
    # Which MRI each session uses (the surfaces are made once per MRI), as
    # earlier runs recorded it where this run cannot tell
    from osl_ephys.pipeline.chain import recorded_session

    manifest.assign_mri_ids(
        sessions,
        {
            s["id"]: recorded_session(layout, s["id"]).get("mri_id")
            for s in sessions
            if layout.record_file(s).exists()
        },
    )
    # The files that describe the output directory (a BIDS dataset's)
    layout.prepare(sessions)
    record.save(layout.pipeline_file, pipeline, layout.settings())

    osl_logger.set_up(level=verbose, startup=False)
    logger.info(
        f"Running {len(sessions)} sessions with {n_workers} workers; logs in {log_dir}"
    )
    _fetch_data(config, sessions)

    if random_seed == "auto":
        random_seed = set_random_seed()

    common = dict(
        outdir=outdir,
        qc_dir=qc_dir,
        log_dir=log_dir,
        extra_funcs=extra_funcs,
        overwrite=overwrite,
        random_seed=random_seed,
        verbose=verbose,
        mneverbose=mneverbose,
        surface_extraction_method=surface_extraction_method,
        pipeline=pipeline,
    )
    meta = config["meta"]

    # The stages in blocks: consecutive session stages run one after the other
    # in one worker per session, and each group stage once those before it
    # have finished for every session
    failed, rows = set(), {}
    for block in _blocks(stages):
        todo = [s for s in sessions if s["id"] not in failed]
        if block[0].level == "group":
            failed |= _run_group(
                block[0],
                sessions,
                failed,
                layout,
                pipeline,
                extra_funcs,
                overwrite,
                qc_dir,
                random_seed,
            )
            continue
        # Steps that run once per subject go first, on the first session of
        # each subject; the sessions then share their output
        subject_stages, session_stages = _split_by_scope(block, extra_funcs)
        block_logs = _block_log_dir(log_dir, block)
        _note_logs(pipeline, block, block_logs, outdir)
        if subject_stages:
            firsts = [group[0] for group in manifest.by_mri(todo).values()]
            runner.run(
                partial(
                    _process, config={"meta": meta, "stages": subject_stages}, **common
                ),
                firsts,
                n_workers,
                block_logs / "subjects",
            )
        if session_stages:
            results = runner.run(
                partial(
                    _process, config={"meta": meta, "stages": session_stages}, **common
                ),
                todo,
                n_workers,
                block_logs,
            )
            _merge_results(rows, results)
            failed |= {id_ for id_, status, _, _ in results if status == "failed"}
    if not rows:
        logger.info(f"No per-session steps: no logs written in {log_dir}")
    # The record now says where each stage's logs are
    record.save(layout.pipeline_file, pipeline)

    if qc_dir is not None:
        _record_qc(qc_dir, pipeline)
        _report(qc_dir, sessions, outdir)
    return [rows[s["id"]] for s in sessions if s["id"] in rows]


def _blocks(stages):
    """Split the stages into blocks that run one after the other: stages
    that follow each other on single sessions form one block (a worker runs
    them all for a session), and each group stage is a block of its own."""
    blocks = []
    for stage in stages:
        if stage.level == "session" and blocks and blocks[-1][-1].level == "session":
            blocks[-1].append(stage)
        else:
            blocks.append([stage])
    return blocks


def _bids_event_codes(config, sessions):
    """Without ``event_codes`` in the config's ``meta``, those of the BIDS
    sessions' ``events.tsv`` files (``trial_type``: ``value``)."""
    if config["meta"].get("event_codes") is not None:
        return
    if not any(s.get("bids_root") for s in sessions):
        return
    from osl_ephys.pipeline import bids

    codes = bids.event_codes(sessions)
    if codes:
        config["meta"]["event_codes"] = codes
        logger.info(f"The event codes of the BIDS events.tsv files: {codes}")


def _block_log_dir(log_dir, block):
    """The folder for the logs of a block of session stages, named after
    its first stage (e.g. ``logs/preproc``, ``logs/stats``): each run of a
    pipeline keeps its own logs, and the report shows them with the
    stages."""
    return log_dir / block[0].name


def _note_logs(pipeline, block, block_logs, outdir):
    """Note in the stages' records where their logs are, relative to the
    output directory when they are in it."""
    try:
        where = str(Path(block_logs).relative_to(outdir))
    except ValueError:
        where = str(block_logs)
    names = {stage.name for stage in block}
    for entry in pipeline:
        if entry["name"] in names:
            entry["logs"] = where


def _merge_results(rows, results):
    """Combine a session's results over the blocks of session stages: the
    worst status, the total time, and all the messages."""
    order = {"ok": 0, "partial": 1, "failed": 2}
    for id_, status, seconds, message in results:
        if id_ not in rows:
            rows[id_] = (id_, status, seconds, message)
            continue
        _, old_status, old_seconds, old_message = rows[id_]
        rows[id_] = (
            id_,
            max(old_status, status, key=order.get),
            old_seconds + seconds,
            "; ".join(m for m in (old_message, message) if m),
        )


def _record_qc(qc_dir, pipeline):
    """Add the stages to the QC directory's own ``pipeline.json``, which
    the report reads. Runs into different output directories can share a
    QC directory, so this list keeps the stages of all of them."""
    path = Path(qc_dir) / "pipeline.json"
    recorded = record.load(path)
    names = [r["name"] for r in recorded]
    for entry in pipeline:
        if entry["name"] in names:
            recorded[names.index(entry["name"])] = entry
        else:
            recorded.append(entry)
            names.append(entry["name"])
    record.save(path, recorded)


def _process(session, config, **kwargs):
    """Run the stages of a block on one session, in a worker. Everything it
    prints goes to the session's log file."""
    chain.run_chain(config, session, **kwargs)


def _split_by_scope(stages, extra_funcs):
    """Split session stages into their steps that run once per subject
    (e.g. surface extraction) and their steps that run on every session.

    The per-subject steps run first, on one session of each subject; every
    stage then runs on every session (with no steps, it is only recorded).
    """
    split = {"subject": [], "session": []}
    for stage in stages:
        steps = {"subject": [], "session": []}
        for name, kwargs in stage.steps:
            step = registry.find_function(
                name, stage.section, extra_funcs, target=kwargs.get("target", "raw")
            )
            steps[step.per].append((name, kwargs))
        if steps["subject"]:
            split["subject"].append(replace(stage, steps=steps["subject"]))
        # Every stage runs for every session, if only to record it
        split["session"].append(replace(stage, steps=steps["session"]))
    return split["subject"], split["session"]


# The osl-files data each section reads: the masks of the source grid, and the
# atlases and masks of the parcellation and of the GLM adjacency and plots
_SECTION_DATA = {
    "source_recon": ("mask",),
    "parcellation": ("mask", "parcellation"),
    "group": ("mask", "parcellation"),
}


def _fetch_data(config, sessions):
    """Download the osl-files data the config needs, before any session runs.

    The files are otherwise downloaded on first use inside the workers: each
    worker fetches the same files, and without a network connection every
    session fails after the steps before the download have run. Fetching here
    stops the run straight away with the download error instead. With the
    files cached this only checks them.
    """
    from osl_ephys.files import _fetch

    subdirectories = {
        subdirectory
        for section, needed in _SECTION_DATA.items()
        if cfg.stages(config, section)
        for subdirectory in needed
    }
    # Sessions without a structural MRI use the MNI152 surfaces
    if any(
        cfg.stages(config, section)
        for section in ("coreg", "source_recon", "parcellation")
    ) and any(not session.get("smri_file") for session in sessions):
        subdirectories.add("surface/mni152")
    for subdirectory in sorted(subdirectories):
        logger.info(f"Checking the osl-files data in '{subdirectory}'")
        _fetch.fetch_directory(subdirectory)


class MissingInputs(ValueError):
    """A group stage cannot run because sessions are missing: they failed
    in an earlier stage, or lack the files the stage reads. Raised for a
    group stage without ``by`` and with ``missing: error`` (the default)."""


def _run_group(
    stage,
    sessions,
    failed,
    layout,
    pipeline,
    extra_funcs,
    overwrite,
    qc_dir,
    random_seed=None,
):
    """Run a group stage: once on all sessions, or with ``by`` once per unit
    (e.g. per subject).

    Each unit gets the files of its sessions (the latest each session's
    stages wrote). A session is missing when it failed in an earlier stage,
    or lacks a file the stage's steps read (e.g. a first-level GLM). Then:

    - with ``missing: error`` (the default) the unit does not run. Without
      ``by`` that stops the whole run (:class:`MissingInputs`); with ``by``
      the other units still run.
    - with ``missing: skip`` the unit runs on the sessions it has, and the
      log names the ones left out.

    The stage's results go to its folder (``<stage>/`` or
    ``<stage>/<unit>/``). Files it writes for single sessions (e.g. the
    sign-flipped data) are noted in each session's record file, so
    that the stages after it read them.

    Returns
    -------
    failed : set
        The sessions of the units that did not run or failed.
    """
    from osl_ephys.preproc.dataset import write_dataset

    reads = set()
    for name, kwargs in stage.steps:
        reads |= set(registry.find_function(name, "group", extra_funcs).reads)
    units = manifest.group_by(sessions, stage.by)
    unit_failed = set()
    for unit, members in units.items():
        label = f"'{stage.name}'" + (f" ({unit})" if unit else "")
        inputs = {
            s["id"]: chain.session_inputs(layout, s, pipeline, stage) for s in members
        }
        missing = [
            s["id"]
            for s in members
            if s["id"] in failed or not reads <= set(inputs[s["id"]])
        ]
        if missing and stage.missing == "error":
            message = (
                f"Group stage {label} does not run: {len(missing)} of its "
                f"{len(members)} sessions failed before or lack its inputs "
                f"({', '.join(missing)}). Set 'missing: skip' to run it without them."
            )
            # The stage on all sessions stops the run; one unit of several
            # does not stop the others
            if unit is None:
                raise MissingInputs(message)
            logger.error(message)
            unit_failed |= {s["id"] for s in members}
            continue
        if missing:
            logger.warning(
                f"Group stage {label} leaves out {len(missing)} of its {len(members)} "
                f"sessions, which failed before or lack its inputs: {', '.join(missing)}"
            )
        ok = [s for s in members if s["id"] not in missing]
        logger.info(f"Running group stage {label} on {len(ok)} sessions")
        values = [members[0].get(c) for c in stage.by] if stage.by else None
        outbase = layout.group_outbase(stage, unit, stage.by, values)
        group_dir = Path(outbase).parent
        unit_qc = None
        if qc_dir is not None:
            unit_qc = (
                Path(qc_dir) / stage.name / unit if unit else Path(qc_dir) / stage.name
            )
        dataset = {
            "raw": [
                str(inputs[s["id"]]["raw"]) for s in ok if "raw" in inputs[s["id"]]
            ],
            "glm": [str(inputs[s["id"]]["glm"]) for s in ok if "glm" in inputs[s["id"]]]
            or None,
            "inputs": {
                s["id"]: {k: str(v) for k, v in inputs[s["id"]].items()} for s in ok
            },
            "outputs": {},
            "left_out": missing,
            "covs": manifest.covariates(ok),
            "fig": {},
            "sessions": ok,
            "unit": unit,
            "stage": stage,
            "outdir": layout.outdir,
            "group_dir": group_dir,
            "qc_dir": unit_qc,
        }
        given = set(dataset)
        made_by = {}
        # Each unit starts from the seed, as each session does in its worker
        if random_seed is not None:
            set_random_seed(random_seed)
        try:
            for name, userargs in stage.steps:
                userargs = {**deepcopy(userargs), "run_on_group": True}
                step = registry.find_function(
                    name, "group", extra_funcs, target=userargs.get("target", "raw")
                )
                made_before = set(dataset["fig"])
                dataset = step.func(dataset, userargs)
                # Which step made each figure: the report shows them by step
                for fig_name in set(dataset["fig"]) - made_before:
                    made_by[fig_name] = name
        except Exception:
            # One unit of several failing does not stop the others
            if unit is None:
                raise
            logger.exception(f"Group stage {label} failed")
            unit_failed |= {s["id"] for s in members}
            continue
        _save_group_figures(dataset["fig"], made_by, outbase, unit_qc)
        # Only what the steps produced is written
        produced = [
            k for k in dataset if k not in given and k not in ("fig", "template")
        ]
        sources = [
            str(inputs[s["id"]][k])
            for s in ok
            for k in ("raw", "glm")
            if k in inputs[s["id"]]
        ]
        if produced:
            group_dir.mkdir(parents=True, exist_ok=True)
            written = write_dataset(
                dataset,
                outbase,
                "",
                ftype="",
                overwrite=overwrite,
                skip=[k for k in dataset if k not in produced],
            )
            layout.describe_group(
                stage, [v for v in written.values() if isinstance(v, str)], sources
            )
        for session in ok:
            outputs = dataset["outputs"].get(session["id"], {})
            provenance.write_record(
                layout.record_file(session),
                provenance.record("group", stage=stage.name, outputs=outputs),
            )
            if outputs:
                own = [str(v) for k, v in inputs[session["id"]].items() if k == "raw"]
                layout.describe(session, stage, outputs, own)
    return unit_failed


def _save_group_figures(figures, made_by, outbase, qc_dir):
    """Save the figures the group steps put in ``dataset["fig"]``: as PNG
    with the stage's results (named by ``outbase``, the layout's pattern),
    and in ``qc_dir/<step>`` for the report."""
    import matplotlib.pyplot as plt

    from osl_ephys.report import save_figure

    for name, fig in figures.items():
        path = Path(outbase.format(ftype=name, fext="png"))
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        if qc_dir is not None:
            step = made_by.get(name, "other")
            save_figure(fig, Path(qc_dir) / step / f"{name}.webp", close=False)
        plt.close(fig)
        logger.info(f"Saved the group figure '{name}'")


def _report(qc_dir, sessions, outdir):
    """Make the QC report from what the stages saved."""
    from osl_ephys.report import generate_report

    generate_report(qc_dir, sessions, outdir)
