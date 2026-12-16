"""Datasets for the tutorials and examples.

They are downloaded the first time they are used, checked against their
checksums and kept in :py:func:`data_directory` (:code:`~/osl_ephys_data`, or
:code:`OSL_EPHYS_DATA` if it is set), so a second call does not download them
again. :code:`osl-ephys download-data --tutorials` downloads what the
tutorials use in one go, e.g. before a workshop.

- :py:func:`wakeman_henson`: the face recognition MEG dataset of Wakeman &
  Henson (2015), from OpenNeuro.
- :py:func:`osf`: data hosted on the OSL workshop project on OSF.
"""

from __future__ import annotations

from pathlib import Path

import pooch

from osl_ephys.datasets._fetch import data_directory, fetch, names

__all__ = ["data_directory", "osf", "tutorial_data", "wakeman_henson"]

WAKEMAN_HENSON_SUBJECTS = range(1, 17)
WAKEMAN_HENSON_RUNS = range(1, 7)


def _numbers(value, allowed: range, what: str) -> list[int]:
    """A number, numbers or "all", as a list checked against allowed."""
    if isinstance(value, str) and value == "all":
        return list(allowed)
    numbers = [value] if isinstance(value, int) else list(value)
    bad = [n for n in numbers if n not in allowed]
    if bad:
        raise ValueError(
            f"No {what} {bad}: the {what}s are {allowed.start} to {allowed.stop - 1}."
        )
    return numbers


def wakeman_henson(
    subjects=1, runs=1, maxfiltered: bool = True, mri: bool = True
) -> list[dict]:
    """The Wakeman-Henson face recognition MEG dataset.

    16 subjects saw famous, unfamiliar and scrambled faces in 6 runs each,
    recorded with an Elekta Neuromag VectorView (102 magnetometers and 204
    planar gradiometers) at the MRC Cognition and Brain Sciences Unit, with
    EOG and ECG on channels ``EEG061`` to ``EEG063`` (Wakeman & Henson, 2015,
    https://doi.org/10.1038/sdata.2015.1). The recordings are those of
    OpenNeuro ds000117, snapshot 1.1.0 (CC-BY 4.0), the last with the
    authors' MaxFiltered files. A recording is about 900 MB.

    Parameters
    ----------
    subjects : int, list of int or "all", optional
        Subjects, numbered 1 to 16 as on OpenNeuro.
    runs : int, list of int or "all", optional
        Runs of each subject, 1 to 6.
    maxfiltered : bool, optional
        The authors' MaxFiltered recordings (signal space separation with
        head movement compensation), or the raw ones.
    mri : bool, optional
        Download the structural MRIs too. They are defaced, so the
        coregistration should not use the nose.

    Returns
    -------
    sessions : list of dict
        One per recording, for :py:func:`~osl_ephys.pipeline.run_chain` and
        :py:func:`~osl_ephys.pipeline.run_batch`: its ``id``
        (e.g. ``sub-01_run-01``), ``subject``, ``raw_file`` and, with
        ``mri``, ``smri_file``.
    """
    subjects = _numbers(subjects, WAKEMAN_HENSON_SUBJECTS, "subject")
    runs = _numbers(runs, WAKEMAN_HENSON_RUNS, "run")
    sessions = []
    for subject in subjects:
        sub = f"sub-{subject:02d}"
        if mri:
            smri_file = fetch(
                f"ds000117/{sub}/ses-mri/anat/{sub}_ses-mri_acq-mprage_T1w.nii.gz"
            )
        for run in runs:
            recording = f"{sub}_ses-meg_task-facerecognition_run-{run:02d}"
            if maxfiltered:
                name = (
                    f"ds000117/derivatives/meg_derivatives/{sub}/ses-meg/meg/"
                    f"{recording}_proc-sss_meg.fif"
                )
            else:
                name = f"ds000117/{sub}/ses-meg/meg/{recording}_meg.fif"
            session = {
                "id": f"{sub}_run-{run:02d}",
                "subject": sub,
                "raw_file": str(fetch(name)),
            }
            if mri:
                session["smri_file"] = str(smri_file)
            sessions.append(session)
    return sessions


def osf_names() -> list[str]:
    """Names of the datasets :py:func:`osf` can download."""
    return [Path(n).stem for n in names() if n.startswith("osf/")]


def osf(name: str) -> Path:
    """A dataset hosted on the OSL workshop project on OSF (osf.io/zxb6c).

    Parameters
    ----------
    name : str
        One of :py:func:`osf_names`:

        - ``camcan_glm``: two resting-state recordings and first-level
          GLM-Spectra of Cam-CAN participants, for the GLM-Spectrum tutorial.
        - ``notts_ctf``: two resting-state CTF recordings with Polhemus
          headshapes and MRIs, for the coregistration tutorial.
        - ``wakeman_henson_group``: the parcel epochs of all 16 subjects and
          6 runs of Wakeman & Henson (2015), for the group statistics tutorial.

    Returns
    -------
    directory : pathlib.Path
        Where the dataset was unzipped.
    """
    if name not in osf_names():
        raise ValueError(f"No OSF dataset '{name}': the datasets are {osf_names()}.")
    fetch(f"osf/{name}.zip", processor=pooch.Unzip(extract_dir=name))
    return data_directory() / "osf" / name


def tutorial_data() -> Path:
    """Downloads every dataset the tutorials use.

    Returns
    -------
    directory : pathlib.Path
        The data directory.
    """
    wakeman_henson(subjects=[1, 2, 3], runs=1)
    for name in osf_names():
        osf(name)
    return data_directory()
