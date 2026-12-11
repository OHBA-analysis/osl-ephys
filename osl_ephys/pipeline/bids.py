"""Reading a BIDS dataset: its recordings as the sessions of a run.

Needs the optional dependency mne-bids (``pip install "osl-ephys[bids]"``
or ``conda install -c conda-forge mne-bids``).

A BIDS dataset is organised by subject, then (optionally) by session, then
by data type::

    ds000117/
      participants.tsv
      sub-01/
        ses-mri/anat/sub-01_ses-mri_acq-mprage_T1w.nii.gz
        ses-meg/meg/sub-01_ses-meg_task-facerecognition_run-01_meg.fif

:func:`load_bids` makes one session (one row of the manifest) of each
recording. BIDS calls a visit to the lab a *session* (``ses-``); osl-ephys
calls a recording a session, so the BIDS session is the ``visit`` column.
File and folder names keep ``ses-``.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

logger = logging.getLogger("osl_ephys")

# The file extensions of the recordings of each data type
_EXTENSIONS = {
    "meg": [".fif", ".ds", ".sqd", ".con", ".pdf", ".bin"],
    "eeg": [".vhdr", ".edf", ".bdf", ".set", ".fif"],
}


def _mne_bids():
    """mne-bids, or an error that says how to install it."""
    try:
        import mne_bids
    except ImportError as e:
        raise ImportError(
            "Reading or writing BIDS datasets needs mne-bids, an optional "
            "dependency of osl-ephys: pip install 'osl-ephys[bids]' (or "
            "conda install -c conda-forge mne-bids)."
        ) from e
    return mne_bids


def _labels(values, key):
    """BIDS labels without their key: ``sub-01`` and ``01`` both give ``01``."""
    if values is None:
        return None
    values = [values] if isinstance(values, (str, int)) else values
    return [str(v).removeprefix(f"{key}-") for v in values]


def is_bids(path) -> bool:
    """Whether a folder is a BIDS dataset (it has a dataset_description.json)."""
    return Path(path).is_dir() and (Path(path) / "dataset_description.json").exists()


def load_bids(
    root,
    subjects=None,
    visits=None,
    tasks=None,
    runs=None,
    acquisitions=None,
    datatype="meg",
) -> list[dict]:
    """The sessions of a BIDS dataset: one per recording.

    Parameters
    ----------
    root : str or Path
        The BIDS dataset (the folder with ``dataset_description.json``).
    subjects, visits, tasks, runs, acquisitions : str or list, optional
        Only these (all by default). Subjects and visits can be given with or
        without their key (``sub-01`` or ``01``). ``visits`` are BIDS
        sessions (``ses-``).
    datatype : {"meg", "eeg"}, optional
        The recordings to take.

    Returns
    -------
    sessions : list of dict
        For each recording:

        - ``id``: its BIDS name without the suffix, e.g.
          ``sub-01_ses-meg_task-facerecognition_run-01``;
        - ``subject`` (``sub-01``), and the BIDS entities it has: ``visit``
          (``meg``), ``task``, ``acquisition``, ``run``;
        - ``raw_file``: the recording;
        - ``smri_file``: the subject's T1-weighted MRI, if there is one: from
          the same visit if it has one, else from any visit of the subject;
        - ``bids_root``: the dataset, so that the recording is read with its
          sidecar files (bad channels, events, channel types);
        - the subject's columns of ``participants.tsv`` (e.g. ``age``,
          ``sex``), which are covariates for the GLM steps.

    Examples
    --------
    ::

        from osl_ephys.pipeline import load_bids, run_batch

        sessions = load_bids("ds000117", tasks="facerecognition")
        run_batch(config, sessions, "derivatives/osl-ephys")

    ``run_batch`` also takes the dataset's folder directly:
    ``run_batch(config, "ds000117", outdir)`` uses all its recordings.
    """
    mne_bids = _mne_bids()
    root = Path(root)
    if not is_bids(root):
        raise ValueError(f"{root} is not a BIDS dataset: it has no dataset_description.json.")
    paths = mne_bids.find_matching_paths(
        root,
        subjects=_labels(subjects, "sub"),
        sessions=_labels(visits, "ses"),
        tasks=_labels(tasks, "task"),
        runs=_labels(runs, "run"),
        acquisitions=_labels(acquisitions, "acq"),
        datatypes=datatype,
        suffixes=datatype,
        extensions=_EXTENSIONS[datatype],
        ignore_json=True,
    )
    participants = _participants(root)
    sessions = []
    for path in sorted(paths, key=lambda p: str(p.fpath)):
        # The empty-room recordings are not sessions; a recording split over
        # several files is read from its first
        if path.subject == "emptyroom" or path.split not in (None, "01"):
            continue
        path = path.copy().update(split=None)
        session = {
            "id": path.copy().update(suffix=None, extension=None, datatype=None).basename,
            "subject": f"sub-{path.subject}",
            "raw_file": str(_first_split(path)),
            "bids_root": str(root),
        }
        for column, value in (("visit", path.session), ("task", path.task),
                              ("acquisition", path.acquisition), ("run", path.run)):
            if value is not None:
                session[column] = value
        smri = _t1w(mne_bids, root, path.subject, path.session)
        if smri is not None:
            session["smri_file"] = str(smri)
        session.update(participants.get(path.subject, {}))
        sessions.append(session)
    if not sessions:
        raise ValueError(f"No {datatype} recordings in {root} match the selection.")
    logger.info(f"{len(sessions)} recordings from the BIDS dataset {root}")
    return sessions


def _first_split(path):
    """The file of a recording: its first split if it is split."""
    if path.fpath.exists():
        return path.fpath
    return path.copy().update(split="01").fpath


def _t1w(mne_bids, root, subject, visit):
    """The subject's T1-weighted MRI: of the same visit if it has one, else
    of any visit (the first, if there are several)."""
    found = mne_bids.find_matching_paths(
        root, subjects=subject, datatypes="anat", suffixes="T1w",
        extensions=[".nii.gz", ".nii"], ignore_json=True,
    )
    if not found:
        return None
    same = [p for p in found if p.session == visit]
    chosen = sorted(same or found, key=lambda p: str(p.fpath))
    if len(chosen) > 1:
        logger.info(f"sub-{subject} has {len(chosen)} T1w images; using {chosen[0].fpath.name}")
    return chosen[0].fpath


def _participants(root) -> dict:
    """The columns of participants.tsv by subject label (``01``), without
    ``participant_id``; missing values (``n/a``) are left out."""
    path = Path(root) / "participants.tsv"
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return {
        row["participant_id"].removeprefix("sub-"): {
            k: v for k, v in row.items() if k != "participant_id" and v not in ("", "n/a")
        }
        for row in rows
    }


def read_raw(session):
    """A session's recording, read with its BIDS sidecar files: the bad
    channels of ``channels.tsv``, the events of ``events.tsv`` (as
    annotations) and the channel types."""
    mne_bids = _mne_bids()
    logger.info(f"Importing {session['raw_file']} (BIDS)")
    path = mne_bids.get_bids_path_from_fname(session["raw_file"])
    path.update(root=session["bids_root"])
    return mne_bids.read_raw_bids(path, verbose=False).load_data(verbose=False)


def event_codes(sessions) -> dict:
    """The event codes of the sessions' ``events.tsv`` files:
    ``{trial_type: value}``, for ``meta: event_codes`` when the config does
    not give them. Raises an error if a trial type has different values in
    different files."""
    codes = {}
    for session in sessions:
        if not session.get("bids_root"):
            continue
        raw_file = Path(session["raw_file"])
        # sub-01_..._run-01[_split-01]_meg.fif -> sub-01_..._run-01_events.tsv
        stem = raw_file.name.rsplit("_", 1)[0].replace("_split-01", "")
        events = raw_file.with_name(f"{stem}_events.tsv")
        if not events.exists():
            continue
        with open(events, newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                trial_type, value = row.get("trial_type"), row.get("value")
                if trial_type in (None, "n/a") or value in (None, "n/a"):
                    continue
                if codes.setdefault(trial_type, int(float(value))) != int(float(value)):
                    raise ValueError(f"Event '{trial_type}' has different values in the events.tsv files.")
    return codes
