"""The source_recon steps of a config: the beamformer and minimum norm, and the
FreeSurfer surface steps (coreg)."""

from __future__ import annotations

import logging
from pathlib import Path

from osl_ephys.source_recon import beamforming, freesurfer
from osl_ephys.pipeline.registry import step
from osl_ephys.session import Session

logger = logging.getLogger("osl_ephys")


@step("coreg", per="subject")
def recon_all(dataset, userargs):
    """FreeSurfer's ``recon-all`` on the subject's structural MRI (needs FreeSurfer).

    A session with no ``smri_file`` gets MNE-Python's fsaverage instead.
    """
    row = dataset["session"]
    if not row.get("smri_file"):
        logger.info(f"{row['id']} has no structural MRI; fsaverage is used.")
        freesurfer.fetch_fsaverage(Session.from_dataset(dataset))
        return dataset
    freesurfer.recon_all(Session.from_dataset(dataset), str(row["smri_file"]))
    return dataset


@step("coreg", per="subject")
def make_watershed_bem(dataset, userargs):
    """FreeSurfer's watershed BEM surfaces for the subject (needs FreeSurfer)."""
    freesurfer.make_watershed_bem(Session.from_dataset(dataset), **userargs)
    return dataset


@step("source_recon")
def minimum_norm(dataset, userargs):
    """Minimum-norm inverse operator from the forward model.

    Options: ``chantypes``, ``rank``, ``depth``, ``loose``,
    ``frequency_range``. The RHINO route uses the
    volumetric forward model, the FreeSurfer route the surface one.
    ``lambda2`` and ``pick_ori`` belong to the parcellation step.
    """
    session = Session.from_dataset(dataset)
    fwd_file = (
        None
        if freesurfer.is_freesurfer_route(dataset, userargs)
        else session.fwd_model_file
    )
    freesurfer.minimum_norm(session, fwd_file=fwd_file, **userargs)
    return dataset


@step("source_recon")
def beamform(dataset, userargs):
    """LCMV beamformer filters, saved with the session.

    Options: ``chantypes``, ``rank``, ``pick_ori``, ``reduce_rank``,
    ``frequency_range``, ``use_bilateral_pairs``,
    ``bilateral_tol``, ``bilateral_tol_midline``, and ``qc`` (save the QC
    plots, on by default: the rank of the data, and the dipole grid and
    beamformed power; see :func:`osl_ephys.source_recon.qc.save_qc`).
    ``reduce_rank`` defaults to True for MEG and False when ``chantypes``
    includes ``eeg``, see :func:`osl_ephys.source_recon.beamforming.lcmv_beamformer`.
    """
    qc = userargs.pop("qc", True)
    session = Session.from_dataset(dataset)
    beamforming.lcmv_beamformer(session, **userargs)
    if qc and dataset.get("qc_dir") is not None and "stage" in dataset:
        from osl_ephys.pipeline.layout import qc_folder
        from osl_ephys.source_recon.qc import save_qc

        try:
            save_qc(
                session,
                dataset["qc_dir"],
                qc_folder(dataset["stage"], "src"),
                userargs.get("chantypes"),
                userargs.get("frequency_range"),
                userargs.get("rank"),
            )
        except Exception as e:
            logger.warning(f"The beamformer QC was not saved: {e}")
    return dataset


@step("source_recon")
def beamform_eyes(dataset, userargs):
    """The horizontal and vertical activity of each eye, reconstructed from
    the MEG with the session's LCMV filters (made by ``beamform``), saved as
    ``eog`` channels in ``<id>_eyes-raw.fif`` (see
    :meth:`osl_ephys.pipeline.layout.Layout.eyes_file`). Bad segments are
    zeros, as in a parcel file.

    Options: those of
    :func:`osl_ephys.source_recon.beamforming.eye_time_courses`
    (``head_model``, ``reg``, ``reject_by_annotation``) and ``extra_chans``
    (``stim`` by default), the channel types copied from the sensor data.
    ``eyes: true`` in ``parcellate`` adds the same channels to the parcel
    file.
    """
    import mne

    from osl_ephys.parcellation.parcellation import convert_to_mne_raw
    from osl_ephys.source_recon.beamforming.eyes import EYE_CHANNELS

    session = Session.from_dataset(dataset)
    if not Path(session.filters_file).exists():
        raise FileNotFoundError(
            "beamform_eyes needs the LCMV filters: run beamform first."
        )
    extra_chans = userargs.pop("extra_chans", "stim")
    data = mne.io.read_raw_fif(session.preproc_file, preload=True, verbose=False)
    eye_raw = convert_to_mne_raw(
        beamforming.eye_time_courses(session, data, **userargs),
        data,
        ch_names=EYE_CHANNELS,
        extra_chans=extra_chans,
    )
    eye_raw.set_channel_types({ch: "eog" for ch in EYE_CHANNELS})
    eyes_file = dataset["paths"]["eyes_file"]
    eyes_file.parent.mkdir(parents=True, exist_ok=True)
    eye_raw.save(str(eyes_file), overwrite=True, verbose=False)
    dataset.setdefault("outputs", {})["eyes"] = str(eyes_file)
    return dataset
