"""Run a config on every session of a manifest, in parallel."""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path

from osl_ephys.pipeline import chain
from osl_ephys.pipeline import config as cfg
from osl_ephys.pipeline import manifest, provenance, record, registry, runner
from osl_ephys.pipeline.layout import Layout
from osl_ephys.utils import logger as osl_logger

logger = logging.getLogger("osl_ephys")


def run_batch(
    config,
    sessions,
    outdir,
    n_workers=1,
    log_dir=None,
    qc_dir=None,
    extra_funcs=None,
    covs=None,
    overwrite=False,
    random_seed="auto",
    verbose="INFO",
    mneverbose="WARNING",
    surface_extraction_method="fsl",
):
    """Run a config on every session, then the group steps, then the report.

    Parameters
    ----------
    config : str or dict
        The config (see :mod:`osl_ephys.pipeline.config`).
    sessions : list of dict, str or list of str
        The manifest (see :mod:`osl_ephys.pipeline.manifest`).
    outdir : str
        Output directory.
    n_workers : int, optional
        Sessions processed at the same time.
    log_dir : str, optional
        Directory for the per-session log files and ``summary.csv``;
        ``outdir/logs`` by default.
    qc_dir : str, optional
        Directory for the QC report; ``outdir/qc`` by default. Pass
        ``False`` for no report.
    extra_funcs : list of callable, optional
        Custom steps.
    covs : None
        No longer used: covariates are columns of the sessions (see
        :func:`~osl_ephys.pipeline.manifest.add_covariates`), so that they
        stay with their session when another session fails.
    overwrite : bool, optional
        Rerun sessions whose preprocessing output exists.
    random_seed : 'auto', int or None, optional
        Seed for Python and NumPy in every worker; 'auto' draws one.
    verbose, mneverbose : str, optional
        Logging levels of osl-ephys and MNE.
    surface_extraction_method : {'fsl', 'freesurfer'}, optional
        Passed to the source-reconstruction steps.

    Returns
    -------
    results : list of tuple
        For each session: its id, status ("ok", "partial" or "failed"),
        time taken in seconds, and the warnings or error message. Empty
        when the config has no per-session steps (only group or per-subject
        steps).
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

    config = cfg.load_config(config)
    sessions = manifest.load_manifest(sessions)
    cfg.validate(config, extra_funcs, manifest.columns(sessions))
    cfg.check_versions(config)
    for stage in cfg.stages(config):
        if stage.by:
            manifest.group_by(sessions, stage.by)  # every session has a unit

    # The stages named as the output directory has them, and added to its record
    layout = Layout(outdir)
    stages, pipeline = record.resolve(
        cfg.stages(config), record.load(layout.pipeline_file), overwrite
    )
    record.save(layout.pipeline_file, pipeline)

    osl_logger.set_up(level=verbose, startup=False)
    logger.info(
        f"Running {len(sessions)} sessions with {n_workers} workers; logs in {log_dir}"
    )
    _fetch_data(config, sessions)

    if random_seed == "auto":
        from osl_ephys.utils.misc import set_random_seed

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
                block[0], sessions, failed, layout, pipeline, extra_funcs, overwrite, qc_dir
            )
            continue
        # Steps that run once per subject go first, on the first session of
        # each subject; the sessions then share their output
        subject_stages, session_stages = _split_by_scope(block, extra_funcs)
        if subject_stages:
            firsts = [group[0] for group in manifest.by_subject(todo).values()]
            runner.run(
                partial(_process, config={"meta": meta, "stages": subject_stages}, **common),
                firsts,
                n_workers,
                log_dir / "subjects",
            )
        if session_stages:
            results = runner.run(
                partial(_process, config={"meta": meta, "stages": session_stages}, **common),
                todo,
                n_workers,
                _pass_log_dir(log_dir, block),
            )
            _merge_results(rows, results)
            failed |= {id_ for id_, status, _, _ in results if status == "failed"}
    if not rows:
        logger.info(
            f"No per-session steps: summary.csv in {log_dir} is left as it is"
        )

    if qc_dir is not None:
        _record_qc(qc_dir, pipeline)
        _report(qc_dir, sessions, outdir)
    return [rows[s["id"]] for s in sessions if s["id"] in rows]


def _blocks(stages):
    """The stages in runs: consecutive session stages together, each group
    stage on its own."""
    blocks = []
    for stage in stages:
        if stage.level == "session" and blocks and blocks[-1][-1].level == "session":
            blocks[-1].append(stage)
        else:
            blocks.append([stage])
    return blocks


def _pass_log_dir(log_dir, block):
    """The logs of a run of session stages: in ``log_dir`` when its first
    stage is named after its section (as a config without repeats always
    is), else in a folder named after that stage."""
    first = block[0]
    return log_dir if first.name == first.section else log_dir / first.name


def _merge_results(rows, results):
    """Each session's row across the runs of session stages: its worst
    status, the time taken in all, and every message."""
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
    """The stages in the QC directory's own record, for the report. A QC
    directory can be shared by runs into different output directories, so
    its record keeps the stages of all of them."""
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
    """One session in a worker: everything it prints goes to its log file."""
    chain.run_chain(config, session, **kwargs)


def _split_by_scope(stages, extra_funcs):
    """The steps of session stages split into the stages of their
    per-subject steps and those of their per-session steps."""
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
    """A group stage with ``missing: error`` lacks sessions."""


def _run_group(stage, sessions, failed, layout, pipeline, extra_funcs, overwrite, qc_dir):
    """A group stage: its steps once per unit of sessions, or once on all of
    them without ``by``.

    A session is missing from its unit when it failed in an earlier stage or
    lacks a file the steps read (see :class:`~osl_ephys.pipeline.registry.Step`).
    With ``missing: error`` such a unit does not run (and a stage without
    ``by`` stops the run with :class:`MissingInputs`); with ``skip`` it runs
    on the sessions it has. The files the steps write for each session (e.g.
    the sign-flipped data) are recorded with the session, for the stages
    after it.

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
        inputs = {s["id"]: chain.session_inputs(layout, s, pipeline, stage) for s in members}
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
        group_dir = layout.group_dir(stage, unit)
        unit_qc = None
        if qc_dir is not None:
            unit_qc = Path(qc_dir) / stage.name / unit if unit else Path(qc_dir) / stage.name
        dataset = {
            "raw": [str(inputs[s["id"]]["raw"]) for s in ok if "raw" in inputs[s["id"]]],
            "glm": [str(inputs[s["id"]]["glm"]) for s in ok if "glm" in inputs[s["id"]]] or None,
            "inputs": {s["id"]: {k: str(v) for k, v in inputs[s["id"]].items()} for s in ok},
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
        _save_group_figures(dataset["fig"], made_by, group_dir, unit_qc)
        # Only what the steps produced is written
        produced = [k for k in dataset if k not in given and k not in ("fig", "template")]
        if produced:
            group_dir.mkdir(parents=True, exist_ok=True)
            write_dataset(
                dataset,
                str(group_dir / "{ftype}.{fext}"),
                "",
                ftype="",
                overwrite=overwrite,
                skip=[k for k in dataset if k not in produced],
            )
        for session in ok:
            provenance.write_record(
                layout.session_dir(session),
                provenance.record(
                    "group",
                    stage=stage.name,
                    outputs=dataset["outputs"].get(session["id"], {}),
                ),
            )
    return unit_failed


def _save_group_figures(figures, made_by, group_dir, qc_dir):
    """The figures the group steps made (``dataset["fig"]``, by name): as PNG
    with the stage's results, and in ``qc_dir/<step>`` for the report."""
    import matplotlib.pyplot as plt

    from osl_ephys.report import save_figure

    for name, fig in figures.items():
        Path(group_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(group_dir) / f"{name}.png")
        if qc_dir is not None:
            step = made_by.get(name, "other")
            save_figure(fig, Path(qc_dir) / step / f"{name}.webp", close=False)
        plt.close(fig)
        logger.info(f"Saved the group figure '{name}'")


def _report(qc_dir, sessions, outdir):
    """The QC report across sessions, from what the steps saved."""
    from osl_ephys.report import generate_report

    generate_report(qc_dir, sessions, outdir)
