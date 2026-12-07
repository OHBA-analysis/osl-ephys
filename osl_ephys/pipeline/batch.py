"""Run a config on every session of a manifest, in parallel."""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path

from osl_ephys.pipeline import chain
from osl_ephys.pipeline import config as cfg
from osl_ephys.pipeline import manifest, registry, runner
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
    cfg.check_single_visits(config)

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
    )

    # Steps that run once per subject go first, on the first session of each
    # subject; the sessions then share their output
    subject_config, session_config = _split_by_scope(config, extra_funcs)
    if _has_steps(subject_config):
        firsts = [rows[0] for rows in manifest.by_subject(sessions).values()]
        runner.run(
            partial(_process, config=subject_config, **common),
            firsts,
            n_workers,
            log_dir / "subjects",
        )

    # A config with only group (or per-subject) steps has no per-session pass;
    # summary.csv then keeps the statuses of the last run that had one
    if _has_steps(session_config):
        results = runner.run(
            partial(_process, config=session_config, **common),
            sessions,
            n_workers,
            log_dir,
        )
        ok = {id_ for id_, status, _, _ in results if status != "failed"}
    else:
        logger.info(
            f"No per-session steps: the group steps run on all {len(sessions)} "
            f"sessions; summary.csv in {log_dir} is left as it is"
        )
        results = []
        ok = {s["id"] for s in sessions}

    if cfg.steps(config, "group"):
        _run_group(
            config,
            [s for s in sessions if s["id"] in ok],
            outdir,
            extra_funcs,
            overwrite,
            qc_dir,
        )

    if qc_dir is not None:
        _report(qc_dir, sessions, outdir)
    return results


def _process(session, config, **kwargs):
    """One session in a worker: everything it prints goes to its log file."""
    chain.run_chain(config, session, **kwargs)


def _split_by_scope(config, extra_funcs):
    """The session stages of the config split into their per-subject steps
    and their per-session steps, as two configs."""
    stages = {"subject": [], "session": []}
    for stage in cfg.stages(config):
        if stage.level == "group":
            continue
        steps = {"subject": [], "session": []}
        for name, kwargs in stage.steps:
            step = registry.find_function(
                name, stage.section, extra_funcs, target=kwargs.get("target", "raw")
            )
            steps[step.per].append((name, kwargs))
        for scope in stages:
            if steps[scope]:
                stages[scope].append(replace(stage, steps=steps[scope]))
    return (
        {"meta": config["meta"], "stages": stages["subject"]},
        {"meta": config["meta"], "stages": stages["session"]},
    )


def _has_steps(config):
    """Whether a config has any step in any stage."""
    return any(stage.steps for stage in cfg.stages(config))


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


def _run_group(config, sessions, outdir, extra_funcs, overwrite, qc_dir):
    """The group section, on the outputs of the sessions that finished."""
    from osl_ephys.preproc.dataset import write_dataset

    logger.info(f"Running the group steps on {len(sessions)} sessions")
    paths = [manifest.output_paths(s, outdir) for s in sessions]
    # The sessions' fitted GLMs, for the group GLM steps, and the covariates
    # of the same sessions, so the two line up
    glm_sessions = [
        s
        for s, p in zip(sessions, paths)
        if (p["preproc_dir"] / f"{s['id']}_glm.pkl").exists()
    ]
    left_out = [s["id"] for s in sessions if s not in glm_sessions]
    if glm_sessions and left_out:
        logger.warning(
            f"No first-level GLM for {len(left_out)} of {len(sessions)} sessions, "
            f"which are left out of the group GLM: {', '.join(left_out)}"
        )
    dataset = {
        "raw": [str(p["preproc_file"]) for p in paths],
        "glm": [
            str(manifest.output_paths(s, outdir)["preproc_dir"] / f"{s['id']}_glm.pkl")
            for s in glm_sessions
        ]
        or None,
        "covs": manifest.covariates(glm_sessions or sessions),
        "fig": {},
        "sessions": sessions,
        "outdir": outdir,
        "qc_dir": qc_dir,
    }
    inputs = set(dataset)
    made_by = {}
    for name, userargs in cfg.steps(config, "group"):
        userargs = {**deepcopy(userargs), "run_on_group": True}
        step = registry.find_function(
            name, "group", extra_funcs, target=userargs.get("target", "raw")
        )
        made_before = set(dataset["fig"])
        dataset = step.func(dataset, userargs)
        # Which step made each figure: the report shows them in a tab per kind
        # of analysis
        for fig_name in set(dataset["fig"]) - made_before:
            made_by[fig_name] = name
    _save_group_figures(dataset["fig"], made_by, outdir, qc_dir)
    # Only what the group steps produced is written, in <outdir>/group
    produced = [k for k in dataset if k not in inputs and k not in ("fig", "template")]
    if produced:
        (outdir / "group").mkdir(parents=True, exist_ok=True)
        outbase = str(outdir / "group" / "{ftype}.{fext}")
        write_dataset(
            dataset,
            outbase,
            "",
            ftype="",
            overwrite=overwrite,
            skip=[k for k in dataset if k not in produced],
        )


def _save_group_figures(figures, made_by, outdir, qc_dir):
    """The figures the group steps made (``dataset["fig"]``, by name): as PNG
    with the group results in ``<outdir>/group``, and in ``qc_dir/group/<step>``
    for the report's group view, which has a tab per kind of step."""
    import matplotlib.pyplot as plt

    from osl_ephys.report import save_figure

    group_dir = Path(outdir) / "group"
    for name, fig in figures.items():
        group_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(group_dir / f"{name}.png")
        if qc_dir is not None:
            step = made_by.get(name, "other")
            save_figure(fig, Path(qc_dir) / "group" / step / f"{name}.webp", close=False)
        plt.close(fig)
        logger.info(f"Saved the group figure '{name}'")


def _report(qc_dir, sessions, outdir):
    """The QC report across sessions, from what the steps saved."""
    from osl_ephys.report import generate_report

    generate_report(qc_dir, sessions, outdir)
