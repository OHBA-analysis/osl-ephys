"""Run a config on one session."""

from __future__ import annotations

import logging
from copy import deepcopy
from pathlib import Path

import mne

from osl_ephys.pipeline import config as cfg
from osl_ephys.pipeline import manifest, registry
from osl_ephys.utils import logger as osl_logger
from osl_ephys.io.file_handling import find_run_id
from osl_ephys.utils.misc import set_random_seed

logger = logging.getLogger("osl_ephys")

PREPROC_FTYPE = "preproc-raw"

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
):
    """Run the per-session sections of a config on one session.

    Parameters
    ----------
    config : str or dict
        The config (see :mod:`osl_ephys.pipeline.config`).
    session : dict, str or mne.io.Raw
        A session from the manifest, the path of a raw file, or a Raw
        object already in memory.
    outdir : str, optional
        Output directory. Without it nothing is written: the preprocessing
        section runs in memory and the sections after it cannot run.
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
        Rerun the preprocessing when its output exists.
    random_seed : 'auto', int or None, optional
        Seed for Python and NumPy; 'auto' draws one.
    verbose, mneverbose : str, optional
        Logging levels of osl-ephys and MNE.
    surface_extraction_method : {'fsl', 'freesurfer'}, optional
        Passed to the source-reconstruction steps.

    Returns
    -------
    dataset : dict
        What the preprocessing produced (``raw``, ``events``, ``epochs``,
        ``event_id``, ``ica``, ``fig``) plus ``session`` and ``paths``.
    """
    config = cfg.load_config(config)
    cfg.validate(config, extra_funcs)
    cfg.check_single_visits(config)
    session = _as_session(session)
    paths = manifest.output_paths(session, outdir) if outdir is not None else {}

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
        "covs": dict(covs)
        if covs is not None
        else {
            k: manifest._as_number(v)
            for k, v in session.items()
            if k not in manifest.FILE_COLUMNS
        },
        "session": session,
        "paths": paths,
        "qc_dir": qc_dir,
        "log_dir": log_dir,
        "surface_extraction_method": surface_extraction_method,
    }

    if cfg.steps(config, "maxfilter"):
        if outdir is None:
            raise ValueError(
                "The maxfilter section writes to outdir, which was not given."
            )
        for name, userargs in cfg.steps(config, "maxfilter"):
            step = registry.find_function(name, "maxfilter", extra_funcs)
            logger.info(f"Running {name}")
            dataset = step.func(dataset, deepcopy(userargs))

    if cfg.steps(config, "preproc"):
        dataset = _run_preproc(config, dataset, qc_dir, extra_funcs, overwrite)

    later = [
        s for s in ("coreg", "source_recon", "parcellation") if cfg.steps(config, s)
    ]
    if later:
        if outdir is None:
            raise ValueError(
                f"Sections {later} write their output to outdir, which was not given."
            )
        _run_source_recon(
            config,
            later,
            dataset,
            outdir,
            qc_dir,
            log_dir,
            extra_funcs,
            surface_extraction_method,
        )

    return dataset


def _as_session(session) -> dict:
    """A manifest row from whatever the caller passed."""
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


def _run_preproc(config, dataset, qc_dir, extra_funcs, overwrite):
    """The preprocessing section: load, run the steps, write, report."""
    from osl_ephys.preproc.dataset import (
        append_preproc_info,
        import_data,
        write_dataset,
    )

    session, paths = dataset["session"], dataset["paths"]
    out_file = paths.get("preproc_file")
    if out_file is not None and out_file.exists() and not overwrite:
        logger.info(
            f"Skipping preprocessing: {out_file} exists (pass overwrite=True to rerun)."
        )
        return dataset

    if dataset["raw"] is None:
        # The maxfiltered file when the maxfilter section ran, else the raw file
        raw_file = dataset.get("maxfilter_file") or session.get("raw_file")
        if raw_file is None:
            raise ValueError(
                f"Session '{session['id']}' has no raw_file and no raw object."
            )
        dataset["raw"] = import_data(str(raw_file))

    for name, userargs in cfg.steps(config, "preproc"):
        userargs = deepcopy(userargs)
        step = registry.find_function(
            name, "preproc", extra_funcs, target=userargs.get("target", "raw")
        )
        logger.info(f"Running {name}")
        dataset = step.func(dataset, userargs)

    dataset = append_preproc_info(dataset, config, extra_funcs)

    if out_file is not None:
        paths["preproc_dir"].mkdir(parents=True, exist_ok=True)
        outbase = str(paths["preproc_dir"] / "{run_id}_{ftype}.{fext}")
        outnames = write_dataset(
            dataset,
            outbase,
            session["id"],
            ftype=PREPROC_FTYPE,
            overwrite=overwrite,
            skip=RUNNER_KEYS,
        )
        dataset["outnames"] = outnames
        if qc_dir is not None:
            _preproc_report(dataset, qc_dir, outnames)
    return dataset


def _preproc_report(dataset, qc_dir, outnames):
    """The per-session preprocessing QC: the numbers and plots for the report."""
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
    )


def _save_section_figures(figures, section, id_, paths, qc_dir):
    """The figures the steps of a coreg, source_recon or parcellation section
    added to ``dataset["fig"]``: as PNG in the session directory and in
    ``qc_dir/custom/<id>`` for the report's Custom tab."""
    import matplotlib.pyplot as plt

    from osl_ephys.report import save_figure

    for name, fig in figures.items():
        filename = f"{section}_{name}"
        paths["session_dir"].mkdir(parents=True, exist_ok=True)
        fig.savefig(paths["session_dir"] / f"{filename}.png")
        if qc_dir is not None:
            save_figure(fig, Path(qc_dir) / "custom" / id_ / f"{filename}.webp", close=False)
        plt.close(fig)


def _run_source_recon(
    config,
    sections,
    dataset,
    outdir,
    qc_dir,
    log_dir,
    extra_funcs,
    surface_extraction_method,
):
    """The coregistration, source reconstruction and parcellation sections.

    Each section is recorded (see :mod:`osl_ephys.pipeline.provenance`): the
    per-subject steps with the subject's surfaces, the others with the
    session, and the parcellation copies the records into the parcel file.
    """
    from osl_ephys.pipeline import provenance

    paths = dataset["paths"]
    # Which subject and head model the session belongs to, so that a later run
    # given only the session ids (e.g. a group step) still finds them
    session = dataset["session"]
    known = {k: session[k] for k in ("subject", "head_model_id") if k in session}
    if known:
        provenance.write_record(
            paths["session_dir"], provenance.record("session", **known)
        )
    for section in sections:
        steps = cfg.steps(config, section)
        if section == "parcellation":
            # The latest records of the sections before it, in pipeline order
            # (the subject's surfaces first), then this parcellation
            earlier = [
                e
                for e in provenance.read_records(paths["surfaces_dir"])
                + provenance.read_records(paths["session_dir"])
                if e["section"] in ("coreg", "source_recon")
            ]
            earlier.sort(key=lambda e: provenance.SECTIONS.index(e["section"]))
            dataset["provenance"] = earlier + [
                provenance.record(section, steps=[{n: kw} for n, kw in steps])
            ]
        recorded = {"subject": [], "session": []}
        made_before = set(dataset["fig"])
        for name, userargs in steps:
            step = registry.find_function(name, section, extra_funcs)
            logger.info(f"Running {name}")
            dataset = step.func(dataset, deepcopy(userargs))
            recorded[step.per].append({name: userargs})
        for per, directory in (("subject", "surfaces_dir"), ("session", "session_dir")):
            if recorded[per]:
                provenance.write_record(
                    paths[directory], provenance.record(section, steps=recorded[per])
                )
        made = {k: dataset["fig"][k] for k in set(dataset["fig"]) - made_before}
        _save_section_figures(made, section, dataset["session"]["id"], paths, qc_dir)
