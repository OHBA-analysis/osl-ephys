"""Sign flipping as config steps: ``fix_sign_ambiguity`` flips one session to
a template (a parcellation step) and ``sign_flip`` picks the template and
flips every session (the group step)."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import mne
import numpy as np
import matplotlib.pyplot as plt

from osl_ephys.group import sign_flipping
from osl_ephys.pipeline import provenance
from osl_ephys.pipeline.registry import step
from osl_ephys.utils.picks import data_picks

logger = logging.getLogger("osl_ephys")


def _flipped_file(dataset, parc_file, session) -> Path:
    """Where the sign-flipped version of a session's parcel time courses goes."""
    from osl_ephys.pipeline.layout import make_layout

    outdir = dataset.get("outdir") or dataset["paths"]["outdir"]
    return make_layout(outdir).flipped_file(parc_file, dataset.get("stage"), session)


def _with_estimator(parc_file, estimator):
    """The parcel time courses of a session made with ``estimator`` (``lcmv``,
    ``mne``, ``dspm``, ``sloreta`` or ``eloreta``): ``parc_file`` itself if
    its name says so (``desc-<estimator>...``), else the file next to it
    that does, for a session parcellated with several."""
    parc_file = Path(parc_file)
    if estimator is None:
        return parc_file
    estimator = str(estimator).lower()
    pattern = re.compile(rf"_desc-{estimator}(?![a-z])")
    if pattern.search(parc_file.name):
        return parc_file
    found = sorted(
        f
        for f in parc_file.parent.glob("*.fif")
        if pattern.search(f.name)
        and "Sflip" not in f.name
        and f.name.split("_desc-")[0] == parc_file.name.split("_desc-")[0]
    )
    if not found:
        raise ValueError(
            f"No parcel time courses made with '{estimator}' next to {parc_file}."
        )
    return found[0]


def _read_parcels(parc_file):
    """The parcellated raw and the indices of its parcel channels."""
    raw = mne.io.read_raw_fif(str(parc_file), preload=True, verbose=False)
    return raw, mne.pick_channels(raw.ch_names, data_picks(raw.info), ordered=True)


def _parcel_data(raw, picks):
    """The parcel time courses used for the covariance, (n_samples, n_parcels).

    Segments annotated as bad are left out, as osl-signflip does, so they do not
    affect the flips; the flips are then applied to the whole recording.
    """
    return raw.get_data(picks, reject_by_annotation="omit", verbose=False).T


def _cov(parc_file, n_embeddings, standardize):
    """The time-delay embedded covariance of a parcellated file."""
    raw, picks = _read_parcels(parc_file)
    return sign_flipping.compute_covariance(
        _parcel_data(raw, picks), n_embeddings, standardize
    )


def _sign_flip_options(userargs):
    """Split the step options into the common ones and the method's.

    Returns ``(n_embeddings, standardize, method, method_kwargs)``, where
    ``method_kwargs`` are the hyperparameters of ``method``. The method and
    its options are checked here so a typo fails before any file is read.
    """
    n_embeddings = userargs.pop("n_embeddings", 15)
    standardize = userargs.pop("standardize", True)
    method = userargs.pop("method", sign_flipping.DEFAULT_METHOD)
    valid = sign_flipping.get_method_hyperparameters(method)
    unknown = sorted(set(userargs) - set(valid))
    if unknown:
        raise ValueError(
            f"Unknown option(s) {', '.join(map(repr, unknown))} for sign flipping "
            f"method {method!r}. Valid options are: n_embeddings, standardize, "
            f"method, template, estimator, {', '.join(valid)}."
        )
    return n_embeddings, standardize, method, dict(userargs)


def _write(raw, out, entry, before, after):
    """Save flipped (or template) parcel time courses with the step's record
    and the correlations with the template."""
    entry = dict(entry)
    entry["sign_flip"] = {
        **entry.get("sign_flip", {}),
        "correlation_before": float(before),
        "correlation_after": float(after),
    }
    provenance.add_block(raw.info, entry)
    raw.save(str(out), overwrite=True, verbose=False)


def _flip_file(
    parc_file,
    template_cov,
    out,
    n_embeddings,
    standardize,
    method,
    method_kwargs,
    entry,
):
    """Flip the parcel signs of one file to match the template covariance.

    ``entry`` is the record of the step (see
    :mod:`osl_ephys.pipeline.provenance`), written into the flipped file with
    the correlations. Returns the correlation with the template before and
    after flipping.
    """
    raw, picks = _read_parcels(parc_file)
    cov = sign_flipping.compute_covariance(
        _parcel_data(raw, picks), n_embeddings, standardize
    )
    before = sign_flipping.covariance_matrix_correlation(
        cov, template_cov, diag_offset=n_embeddings
    )
    flips, after = sign_flipping.find_flips(
        cov, template_cov, n_embeddings, method, **method_kwargs
    )
    logger.info(f"Template correlation {before:.3f} -> {after:.3f} ({method})")
    raw._data[picks] *= np.asarray(flips)[:, None]
    _write(raw, out, entry, before, after)
    return float(before), float(after)


def _copy_template(parc_file, out, template_cov, n_embeddings, entry):
    """Save the template session unflipped (it is not aligned to itself)."""
    raw, _ = _read_parcels(parc_file)
    corr = sign_flipping.covariance_matrix_correlation(
        template_cov, template_cov, diag_offset=n_embeddings
    )
    _write(raw, out, entry, corr, corr)
    return float(corr), float(corr)


@step("parcellation")
def fix_sign_ambiguity(dataset, userargs):
    """Flip the parcel signs of this session to match a template session.

    Options: ``template`` (the id of the template session), ``n_embeddings``
    (default 15, must be odd), ``standardize`` (default true), ``method`` (one
    of ``sdp`` (default), ``spectral``, ``belief_propagation`` or ``random``;
    the methods come from osl-signflip), ``estimator`` (the source estimator,
    when the session was parcellated with several), and the hyperparameters
    of the method, e.g. ``{method: sdp, sdp_n_restarts: 10}`` or
    ``{method: random, n_restarts: 3, n_iter: 2500, max_flips: 20}`` (see
    :func:`osl_ephys.group.sign_flipping.get_method_hyperparameters`). Flips
    the parcel time courses written before it in the stage, or that the
    stage reads, into the same file name with ``Sflip`` added to its
    ``desc``; the template's are the same file of the template session.
    """
    entry = provenance.record(
        "parcellation",
        steps=[{"fix_sign_ambiguity": dict(userargs)}],
        stage=getattr(dataset.get("stage"), "name", None),
    )
    template = userargs.pop("template")
    estimator = userargs.pop("estimator", None)
    n_embeddings, standardize, method, method_kwargs = _sign_flip_options(userargs)
    id_ = dataset["session"]["id"]
    own = Path(dataset.get("outputs", {}).get("raw") or dataset["paths"]["input_file"])
    own = _with_estimator(own, estimator)
    template_file = (
        own.parent.parent / template / own.name.replace(f"{id_}_", f"{template}_", 1)
    )
    cov = _cov(template_file, n_embeddings, standardize)
    out = _flipped_file(dataset, own, dataset["session"])
    entry["sign_flip"] = {"template": template, "method": method}
    if id_ == template:
        _copy_template(own, out, cov, n_embeddings, entry)
    else:
        _flip_file(
            own, cov, out, n_embeddings, standardize, method, method_kwargs, entry
        )
    dataset.setdefault("outputs", {})["raw"] = str(out)
    return dataset


@step("group", reads=("raw",))
def sign_flip(dataset, userargs):
    """Pick the template session and flip every session's parcel signs to it.

    The template is the median session in terms of the similarity of the
    sign-invariant (absolute-valued) covariances, as chosen by
    ``osl_signflip.find_template`` (or ``template`` if given); it is saved
    unflipped. Options: as for ``fix_sign_ambiguity``, with ``template``
    optional. Each session's parcel time courses (the data its stages wrote
    last, or those made with ``estimator``) are flipped into the same file
    name with ``Sflip`` added to its ``desc``, which the stages after it
    read.
    """
    userargs.pop("run_on_group", None)
    steps = [{"sign_flip": dict(userargs)}]
    template = userargs.pop("template", None)
    estimator = userargs.pop("estimator", None)
    n_embeddings, standardize, method, method_kwargs = _sign_flip_options(userargs)
    parc_files = {
        id_: _with_estimator(files["raw"], estimator)
        for id_, files in dataset["inputs"].items()
        if files.get("raw")
    }
    # The sessions the runner left out (see the stage option missing)
    missing = list(dataset.get("left_out", []))
    if len(parc_files) < 2:
        raise ValueError(
            "Sign flipping needs the parcel time courses of at least two sessions; "
            f"{len(parc_files)} found."
        )
    if template is not None and template not in parc_files:
        raise ValueError(
            f"The template session '{template}' has no parcel time courses."
        )
    covs = {id_: _cov(f, n_embeddings, standardize) for id_, f in parc_files.items()}
    if template is None:
        ids = list(covs)
        index = sign_flipping.find_template(
            np.stack([covs[id_] for id_ in ids]),
            diag_offset=n_embeddings,
            use_tqdm=False,
        )
        template = ids[index]
        logger.info(f"Template session: {template}")
    dataset["template"] = template
    stage = getattr(dataset.get("stage"), "name", None)
    results = {}
    sessions = {s["id"]: s for s in dataset["sessions"]}
    for id_, f in parc_files.items():
        out = _flipped_file(dataset, f, sessions[id_])
        entry = provenance.record(
            "group",
            steps=steps,
            stage=stage,
            sign_flip={"template": template, "method": method},
        )
        if id_ == template:
            before, after = _copy_template(f, out, covs[template], n_embeddings, entry)
        else:
            before, after = _flip_file(
                f,
                covs[template],
                out,
                n_embeddings,
                standardize,
                method,
                method_kwargs,
                entry,
            )
        results[id_] = {"before": before, "after": after}
        dataset.setdefault("outputs", {}).setdefault(id_, {})["raw"] = str(out)
    if dataset.get("qc_dir") is not None:
        _save_qc(dataset["qc_dir"], template, method, method_kwargs, results, missing)
    return dataset


def _save_qc(qc_dir, template, method, method_kwargs, results, missing=()):
    """The template, the method, each session's correlation with the template
    and the sessions left out, and the plot of the correlations."""
    from osl_ephys.report import headless, save_figure, save_summary

    qc_dir = Path(qc_dir) / "sign_flip"
    save_summary(
        qc_dir,
        {
            "template": template,
            "method": method,
            "method_kwargs": method_kwargs,
            "missing": list(missing),
            **results,
        },
    )
    ids = list(results)
    with headless():
        _plot(qc_dir, ids, results, save_figure)


def _plot(qc_dir, ids, results, save_figure):
    fig, ax = plt.subplots(figsize=(max(6, 0.3 * len(ids)), 4))
    x = np.arange(len(ids))
    ax.bar(x - 0.2, [results[i]["before"] for i in ids], 0.4, label="Before flipping")
    ax.bar(x + 0.2, [results[i]["after"] for i in ids], 0.4, label="After flipping")
    ax.set_xticks(x)
    ax.set_xticklabels(ids, rotation=90, fontsize=8)
    ax.set_ylabel("Correlation with the template covariance")
    ax.legend(frameon=False)
    save_figure(fig, qc_dir / "sign_flip.webp")
