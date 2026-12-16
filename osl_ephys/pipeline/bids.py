"""BIDS: reading a dataset's recordings as the sessions of a run, and
writing the outputs as a BIDS derivatives dataset (:class:`BIDSLayout`).

Reading needs the optional dependency mne-bids (``pip install
"osl-ephys[bids]"`` or ``conda install -c conda-forge mne-bids``); writing
does not.

A BIDS dataset is organized by subject, then (optionally) by session, then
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
import json
import logging
import re
from pathlib import Path

from osl_ephys.pipeline.layout import (
    Layout,
    _camel,
    _name,
    atlas_label,
    mri_id,
    parcellation_options,
)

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
    processing=None,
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
    processing : str, optional
        Take the processed recordings with this ``proc`` label instead of the
        raw ones, e.g. ``"sss"`` for MaxFilter's output saved with the raw
        data (``..._proc-sss_meg.fif``). By default the recordings without
        a ``proc`` label.

    Returns
    -------
    sessions : list of dict
        For each recording:

        - ``id``: its BIDS name without the suffix, e.g.
          ``sub-01_ses-meg_task-facerecognition_run-01``;
        - ``subject`` (``sub-01``), and the BIDS entities it has: ``visit``
          (``meg``), ``task``, ``acquisition``, ``run``;
        - ``raw_file``: the recording, and ``datatype`` (``meg`` or ``eeg``);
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
        raise ValueError(
            f"{root} is not a BIDS dataset: it has no dataset_description.json."
        )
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
        if path.processing != processing:
            continue
        path = path.copy().update(split=None)
        session = {
            "id": path.copy()
            .update(suffix=None, extension=None, datatype=None)
            .basename,
            "subject": f"sub-{path.subject}",
            "raw_file": str(_first_split(path)),
            "bids_root": str(root),
            "datatype": datatype,
        }
        for column, value in (
            ("visit", path.session),
            ("task", path.task),
            ("acquisition", path.acquisition),
            ("run", path.run),
        ):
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
        root,
        subjects=subject,
        datatypes="anat",
        suffixes="T1w",
        extensions=[".nii.gz", ".nii"],
        ignore_json=True,
    )
    if not found:
        return None
    same = [p for p in found if p.session == visit]
    chosen = sorted(same or found, key=lambda p: str(p.fpath))
    if len(chosen) > 1:
        logger.info(
            f"sub-{subject} has {len(chosen)} T1w images; using {chosen[0].fpath.name}"
        )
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
            k: v
            for k, v in row.items()
            if k != "participant_id" and v not in ("", "n/a")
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
                    raise ValueError(
                        f"Event '{trial_type}' has different values in the events.tsv files."
                    )
    return codes


# ---- Writing: the outputs as a BIDS derivatives dataset -------------------------
#
# run_batch(..., layout="bids"). Writing needs no mne-bids: the description
# and sidecar files are plain TSV and JSON.


# The BIDS entities of the session columns, in the order of BIDS names
ENTITIES = (
    ("subject", "sub"),
    ("visit", "ses"),
    ("task", "task"),
    ("acquisition", "acq"),
    ("run", "run"),
)

# What is in the output directory but not part of the BIDS dataset
IGNORED = ("pipeline.json", "logs/", "qc/", "provenance/", "group/")

# What each kind of file a stage writes is, for its sidecar's Description
_DESCRIPTIONS = {
    "raw": "Continuous data",
    "ica": "ICA decomposition (MNE)",
    "epochs": "Epochs (MNE)",
    "glm": "GLM fitted with glmtools",
    "tfr": "Time-frequency representation (MNE)",
    "filters": "LCMV beamformer filters (MNE)",
    "inverse_operator": "Minimum-norm inverse operator (MNE)",
}

# BIDS channel types of MNE's
_CHANNEL_TYPES = {
    "mag": "MEGMAG",
    "grad": "MEGGRADPLANAR",
    "ref_meg": "MEGREFMAG",
    "eeg": "EEG",
    "eog": "EOG",
    "ecg": "ECG",
    "emg": "EMG",
    "stim": "TRIG",
    "misc": "MISC",
    "resp": "RESP",
    "chpi": "HLU",
    "syst": "SYSCLOCK",
    "bio": "MISC",
}
# Units of MNE's FIFF unit codes
_UNITS = {112: "T", 201: "T/m", 107: "V"}


def _subject(session) -> str:
    """A session's subject: its ``subject`` column, or else its id."""
    return session["subject"] if session.get("subject") else session["id"]


def data_datatype(info) -> str | None:
    """The BIDS data type of data: ``meg`` if it has MEG channels, ``eeg``
    if it has EEG and no MEG channels, else None (e.g. parcel time courses,
    which keep the type of the data they came from)."""
    if info is None:
        return None
    import mne

    if len(mne.pick_types(info, meg=True, ref_meg=False, exclude=[])):
        return "meg"
    if len(mne.pick_types(info, eeg=True, exclude=[])):
        return "eeg"
    return None


def file_datatype(path) -> str | None:
    """The BIDS data type in a file's name (``..._eeg.fif`` is ``eeg``)."""
    if path is None:
        return None
    match = re.search(r"_(meg|eeg)\.[^_]+$", Path(path).name)
    return match.group(1) if match else None


def _label(value) -> str:
    """A BIDS label: letters and digits only (``sub-01`` gives ``01``)."""
    value = re.sub(r"^(sub|ses|task|acq|run)-", "", str(value))
    return re.sub(r"[^A-Za-z0-9]", "", value)


class BIDSLayout(Layout):
    """The paths of the pipeline's outputs as a BIDS derivatives dataset.

    Every file a stage writes for a session goes in the session's data
    folder (``sub-01/ses-meg/meg/``, or ``sub-01/meg/`` without visits),
    named after the session's BIDS entities and the stage in ``desc``::

        dataset_description.json   participants.tsv   .bidsignore
        pipeline.json  logs/  qc/  provenance/  group/      (not BIDS: in .bidsignore)
        sourcedata/freesurfer/     FreeSurfer's SUBJECTS_DIR (FreeSurfer route)
        sub-01/
          anat/coreg/              the surfaces of the subject's MRI (RHINO)
          ses-meg/meg/
            <stem>_desc-preproc_meg.fif     with _meg.json, _channels.tsv
                                            (the bad channels), _events.tsv
            <stem>_desc-preproc_ica.fif     with a .json, and the review's
            <stem>_desc-preproc_icalabels.txt, ..._badsegments.txt
            coreg/  source_recon/           the coregistration, forward model
                                            and filters (many files: folders)
            <stem>_atlas-Glasser52_desc-lcmvOrth_meg.fif       parcel time courses
            <stem>_atlas-Glasser52_desc-lcmvOrthSflip_meg.fif  sign-flipped
            <stem>_desc-stats_epo.fif, <stem>_desc-stats_glm.pkl
          meg/                     the subject's, over its visits: a shared head
                                   model, and a group stage with by: subject
        group/<stage>/[<unit>/]    group stages over subjects

    ``<stem>`` is the session's BIDS name, e.g.
    ``sub-01_ses-meg_task-facerecognition_run-01``, made from its columns
    ``subject``, ``visit``, ``task``, ``acquisition`` and ``run`` (the
    sessions of :func:`load_bids` have them).

    Parameters
    ----------
    outdir : str or Path
        The derivatives dataset, e.g. ``ds000117/derivatives/osl-ephys``.
    datatype : {"meg", "eeg"}, optional
        The data type: the folder and suffix of the data files.
    preproc_dir, surfaces_dir : str or Path, optional
        Other folders for the stage named preproc (the same BIDS folders
        under it) and for the surfaces of the stage named coreg (a folder
        per subject, ``sub-01``); see :class:`~osl_ephys.pipeline.layout.Layout`.
    """

    kind = "bids"

    def __init__(self, outdir, datatype="meg", preproc_dir=None, surfaces_dir=None):
        super().__init__(outdir, preproc_dir, surfaces_dir)
        self.datatype = datatype

    def settings(self) -> dict:
        return {**super().settings(), "datatype": self.datatype}

    # The data type

    def datatype_of(self, session) -> str:
        """The data type of a session's derivatives (``meg`` or ``eeg``): the
        folder and suffix of its data files. It is the type of the data the
        stages write (see :meth:`adopt_datatype`), which starts as the
        session's ``datatype`` (that of the recording), else the layout's."""
        return session.get("datatype") or self.datatype

    def adopt_datatype(self, session, data) -> None:
        """Take the data type of the data a stage is about to write: EEG
        selected from a MEG+EEG recording is ``eeg``; data with MEG channels
        stays ``meg`` (with or without EEG, as BIDS has simultaneous
        recordings)."""
        kind = data_datatype(getattr(data, "info", None))
        if kind is not None:
            session["datatype"] = kind

    def stage_paths(self, session, stage, context=None, input_file=None) -> dict:
        """As for :class:`~osl_ephys.pipeline.layout.Layout`; a stage that
        reads a data file of this dataset writes the same data type
        (``..._eeg.fif`` -> ``eeg/``)."""
        kind = file_datatype(input_file)
        if kind is not None and self._inside(input_file):
            session["datatype"] = kind
        return super().stage_paths(session, stage, context, input_file)

    # BIDS names

    def entities(self, session) -> list[tuple[str, str]]:
        """The session's BIDS entities: ``[("sub", "01"), ("ses", "meg"), ...]``."""
        values = (
            {**session, "subject": _subject(session)}
            if "id" in session
            else dict(session)
        )
        return [
            (key, _label(values[column]))
            for column, key in ENTITIES
            if values.get(column) not in (None, "")
        ]

    def stem(self, session) -> str:
        """The start of every file name of a session, e.g.
        ``sub-01_ses-meg_task-facerecognition_run-01``."""
        return "_".join(f"{key}-{label}" for key, label in self.entities(session))

    def subject_dir(self, session, root=None) -> Path:
        return Path(root or self.outdir) / f"sub-{_label(_subject(session))}"

    def data_dir(self, session, root=None) -> Path:
        """``sub-01/ses-meg/meg``, or ``sub-01/meg`` without a visit."""
        folder = self.subject_dir(session, root)
        if session.get("visit"):
            folder = folder / f"ses-{_label(session['visit'])}"
        return folder / self.datatype_of(session)

    def _head_model_dir(self, session) -> Path:
        """The folder of a session's head model: the session's own when it
        has its own, the subject's when its sessions share one."""
        head_model = self.head_model(session)
        if head_model == session["id"]:
            return self.data_dir(session)
        if head_model == session.get("subject"):
            return self.subject_dir(session) / self.datatype_of(session)
        return (
            self.subject_dir(session)
            / self.datatype_of(session)
            / f"headmodel-{_label(head_model)}"
        )

    # The folders

    def session_dir(self, session, stage) -> Path:
        """A session's folder: the same for every stage (``desc`` tells
        them apart), under ``preproc_dir`` for the stage named preproc if
        that is given."""
        if _name(stage) == "preproc" and self.preproc_dir is not None:
            return self.data_dir(session, self.preproc_dir)
        return self.data_dir(session)

    def surfaces_dir(self, session, coreg="coreg") -> Path:
        """The surfaces of the session's MRI (RHINO): ``sub-01/anat/<stage>``
        (``<surfaces_dir>/sub-01`` if that is given). For a subject with an
        MRI per visit, the visit's: ``sub-01/ses-01/anat/<stage>``; with
        several MRIs otherwise, a folder per MRI in it (see
        :func:`~osl_ephys.pipeline.manifest.assign_mri_ids`)."""
        subject = _subject(session)
        mri = mri_id(session)
        if _name(coreg) == "coreg" and self.surfaces_root_dir is not None:
            if mri == subject:
                return self.surfaces_root_dir / f"sub-{_label(subject)}"
            return (
                self.surfaces_root_dir
                / f"sub-{_label(subject)}_{mri[len(subject) + 1:]}"
            )
        if mri == subject:
            return self.subject_dir(session) / "anat" / _name(coreg)
        visit = session.get("visit")
        if visit and mri == f"{subject}_ses-{_label(visit)}":
            return (
                self.subject_dir(session)
                / f"ses-{_label(visit)}"
                / "anat"
                / _name(coreg)
            )
        return (
            self.subject_dir(session) / "anat" / _name(coreg) / mri[len(subject) + 1 :]
        )

    def freesurfer_dir(self, coreg="coreg") -> Path:
        """FreeSurfer's ``SUBJECTS_DIR`` (it holds every subject, so it is
        not in a subject's folder): ``sourcedata/freesurfer``, as fMRIPrep
        has it (or ``surfaces_dir`` if that is given)."""
        name = _name(coreg)
        if name == "coreg" and self.surfaces_root_dir is not None:
            return self.surfaces_root_dir
        return (
            self.outdir
            / "sourcedata"
            / ("freesurfer" if name == "coreg" else f"freesurfer-{name}")
        )

    def coreg_dir(self, session, coreg="coreg") -> Path:
        return self._head_model_dir(session) / _name(coreg)

    def forward_dir(self, session, source_recon="source_recon") -> Path:
        return self._head_model_dir(session) / _name(source_recon)

    def src_dir(self, session, source_recon="source_recon") -> Path:
        return self.data_dir(session) / _name(source_recon)

    def ica_label_files(self, session, stage="preproc") -> tuple[Path, Path]:
        base = f"{self.stem(session)}_desc-{_label(_name(stage))}"
        folder = self.session_dir(session, stage)
        return folder / f"{base}_icalabels.txt", folder / f"{base}_badsegments.txt"

    # The files of a stage

    def raw_ftype(self, stage, session=None) -> str:
        return self.datatype_of(session or {})

    def preproc_file(self, session, stage) -> Path:
        name = _name(stage)
        if name == "preproc" and session.get("preproc_file"):
            return Path(session["preproc_file"])
        return (
            self.session_dir(session, name)
            / f"{self.stem(session)}_desc-{_label(name)}_{self.datatype_of(session)}.fif"
        )

    def outbase(self, session, stage) -> str:
        """``<stem>_desc-<stage>_{ftype}.{fext}``: ``_ica.fif``,
        ``_epo.fif``, ``_glm.pkl``, ``_events.npy``, figures, ..."""
        return str(
            self.session_dir(session, stage)
            / f"{self.stem(session)}_desc-{_label(_name(stage))}_{{ftype}}.{{fext}}"
        )

    def figure_file(self, session, stage, name) -> Path:
        return Path(self.outbase(session, stage).format(ftype=name, fext="png"))

    def parc_file(self, session, stage) -> Path:
        options, method = parcellation_options(stage)
        entities = []
        if options.get("parcellation_file"):
            entities.append(f"atlas-{atlas_label(options['parcellation_file'])}")
        orth = options.get("orthogonalization") not in (None, "none", "None")
        # All stages share the folder: a repeated parcellation stage has its
        # name in desc
        repeated = stage.name if stage.name != "parcellation" else None
        entities.append(f"desc-{_camel(method, 'orth' if orth else None, repeated)}")
        return (
            self.data_dir(session)
            / f"{self.stem(session)}_{'_'.join(entities)}_{self.datatype_of(session)}.fif"
        )

    def eyes_file(self, session, stage) -> Path:
        repeated = stage.name if stage.name != "source_recon" else None
        return (
            self.data_dir(session)
            / f"{self.stem(session)}_desc-{_camel('eyes', repeated)}_{self.datatype_of(session)}.fif"
        )

    # Group stages

    def group_outbase(self, stage, unit=None, by=None, values=None) -> str:
        """A unit of one subject (``by`` has ``subject``) writes to the
        subject's folder (with ``visit``: the visit's), named after its BIDS
        entities: ``sub-01/meg/sub-01_desc-<stage>_glm.pkl``. Every other
        unit, and a stage without ``by``, writes to
        ``group/<stage>/[<unit>/]``, the unit's folder named after its
        values (``task-facerecognition``)."""
        name = _label(_name(stage))
        if by and "subject" in by:
            unit_session = dict(zip(by, values))
            entities = "_".join(
                f"{key}-{label}" for key, label in self.entities(unit_session)
            )
            return str(
                self.data_dir(unit_session)
                / f"{entities}_desc-{name}_{{ftype}}.{{fext}}"
            )
        folder = self.outdir / "group" / _name(stage)
        if unit:
            keys = dict(ENTITIES)
            folder = folder / "_".join(
                f"{keys.get(c, c)}-{_label(v)}" for c, v in zip(by, values)
            )
        return str(folder / "{ftype}.{fext}")

    def group_dir(self, stage, unit=None, by=None, values=None) -> Path:
        return Path(self.group_outbase(stage, unit, by, values)).parent

    # The files that make it a BIDS dataset

    def prepare(self, sessions) -> None:
        """Check that the sessions have unique BIDS names, and write
        ``dataset_description.json``, ``participants.tsv`` and
        ``.bidsignore``. Sessions that are all EEG recordings make ``eeg``
        the data type of the results over sessions (e.g. ``by: subject``)."""
        kinds = {s.get("datatype") for s in sessions}
        if len(kinds) == 1 and None not in kinds:
            self.datatype = kinds.pop()
        stems = {}
        for session in sessions:
            stems.setdefault(self.stem(session), []).append(session["id"])
        clashes = {stem: ids for stem, ids in stems.items() if len(ids) > 1}
        if clashes:
            stem, ids = next(iter(clashes.items()))
            raise ValueError(
                f"Sessions {ids} would have the same BIDS name ({stem}). Give the "
                "sessions the columns that tell them apart: visit, task, acquisition "
                "or run (load_bids gives them)."
            )
        sources = sorted({s["bids_root"] for s in sessions if s.get("bids_root")})
        self._write_description(sources)
        self._write_participants(sessions, sources)
        (self.outdir / ".bidsignore").write_text("\n".join(IGNORED) + "\n")

    def _write_description(self, sources):
        import osl_ephys

        path = self.outdir / "dataset_description.json"
        if path.exists():
            return
        description = {
            "Name": "osl-ephys derivatives",
            "BIDSVersion": "1.10.0",
            "DatasetType": "derivative",
            "GeneratedBy": [
                {
                    "Name": "osl-ephys",
                    "Version": osl_ephys.__version__,
                    "CodeURL": "https://github.com/OHBA-analysis/osl-ephys",
                }
            ],
        }
        if sources:
            uris = [Path(s).resolve().as_uri() for s in sources]
            description["SourceDatasets"] = [{"URL": uri} for uri in uris]
            description["DatasetLinks"] = {"raw": uris[0]}
        self.outdir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(description, indent=2))

    def _write_participants(self, sessions, sources):
        """The source dataset's participants.tsv, or one row per subject."""
        import shutil

        path = self.outdir / "participants.tsv"
        if sources and (Path(sources[0]) / "participants.tsv").exists():
            shutil.copyfile(Path(sources[0]) / "participants.tsv", path)
            return
        subjects = sorted({f"sub-{_label(_subject(s))}" for s in sessions})
        path.write_text("participant_id\n" + "".join(f"{s}\n" for s in subjects))

    def _uri(self, path, session) -> str:
        """A file as a BIDS URI: ``bids::<path>`` in this dataset,
        ``bids:raw:<path>`` in the source dataset, else its path."""
        path = Path(path).resolve()
        for prefix, root in (
            ("bids::", self.outdir),
            ("bids:raw:", session.get("bids_root")),
        ):
            if root is not None and Path(root).resolve() in path.parents:
                return prefix + str(path.relative_to(Path(root).resolve()))
        return str(path)

    def _inside(self, path) -> bool:
        return self.outdir.resolve() in Path(path).resolve().parents

    def describe(self, session, stage, outputs, sources=()) -> None:
        """The sidecar files of what a stage wrote for a session: for data
        (``<name>_meg.fif``) its ``_meg.json``, ``_channels.tsv`` and
        ``_events.tsv``; for any other file in the session's folder (ICA,
        epochs, GLM, ...) a JSON with ``Description`` and ``Sources``.
        Files outside this dataset (e.g. a ``preproc_file`` given in the
        sessions) are left alone."""
        uris = [self._uri(s, session) for s in sources]
        for kind, path in outputs.items():
            path = Path(path)
            if (
                not path.exists()
                or not self._inside(path)
                or path.parent.resolve() != self.data_dir(session).resolve()
            ):
                continue
            if path.suffix in (".png", ".npy", ".yml", ".txt"):
                continue
            if path.name.endswith(f"_{self.datatype_of(session)}.fif"):
                self._data_sidecars(path, session, stage, outputs, uris)
            else:
                description = f"{_DESCRIPTIONS.get(kind, kind)}, from the osl-ephys stage '{_name(stage)}'"
                write_json_sidecar(path, description, uris)

    def _data_sidecars(self, path, session, stage, outputs, sources):
        import mne

        raw = mne.io.read_raw_fif(path, preload=False, verbose=False)
        source_json = None
        if session.get("bids_root") and str(session.get("raw_file", "")).endswith(
            ".fif"
        ):
            source_json = Path(str(session["raw_file"]).removesuffix(".fif") + ".json")
        what = "Parcel time courses" if "atlas-" in path.name else "Continuous data"
        events = event_id = None
        if outputs.get("events") and Path(outputs["events"]).exists():
            import numpy as np
            import yaml

            events = np.load(outputs["events"])
            if outputs.get("event_id") and Path(outputs["event_id"]).exists():
                event_id = yaml.safe_load(Path(outputs["event_id"]).read_text())
        write_data_sidecars(
            path,
            raw,
            events,
            event_id,
            source_json,
            f"{what}, from the osl-ephys stage '{_name(stage)}'",
            sources,
        )

    def describe_group(self, stage, files, sources=()) -> None:
        """A JSON sidecar for each result of a group stage."""
        for path in files:
            path = Path(path)
            if path.suffix in (".png", ".npy", ".yml") or not path.exists():
                continue
            write_json_sidecar(
                path,
                f"Result of the osl-ephys group stage '{_name(stage)}'",
                list(sources),
            )


def write_data_sidecars(
    path, raw, events=None, event_id=None, source_json=None, description="", sources=()
):
    """The sidecar files of a data file ``<name>_<datatype>.fif``:

    - ``<name>_<datatype>.json``: the source recording's sidecar (if any),
      updated with the sampling frequency and filters of the data, and
      ``Description`` and ``Sources``;
    - ``<name>_channels.tsv``: each channel's name, type, units, sampling
      frequency, filters and ``status`` (``bad`` for the bad channels);
    - ``<name>_events.tsv``: the events, with their names (``trial_type``).
    """
    path = Path(path)
    base, suffix = path.name.removesuffix(".fif").rsplit("_", 1)
    info = raw.info
    sidecar = (
        json.loads(Path(source_json).read_text())
        if source_json and Path(source_json).exists()
        else {}
    )
    sidecar.update(
        {
            "SamplingFrequency": info["sfreq"],
            "SoftwareFilters": {
                "Highpass": {"CutoffFrequency": info["highpass"]},
                "Lowpass": {"CutoffFrequency": info["lowpass"]},
            },
            "Description": description,
            "Sources": list(sources),
        }
    )
    (path.parent / f"{base}_{suffix}.json").write_text(json.dumps(sidecar, indent=2))
    with open(path.parent / f"{base}_channels.tsv", "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [
                "name",
                "type",
                "units",
                "sampling_frequency",
                "low_cutoff",
                "high_cutoff",
                "status",
            ]
        )
        for ch, kind in zip(info["chs"], raw.get_channel_types()):
            writer.writerow(
                [
                    ch["ch_name"],
                    _CHANNEL_TYPES.get(kind, "MISC"),
                    _UNITS.get(int(ch["unit"]), "n/a"),
                    info["sfreq"],
                    info["highpass"],
                    info["lowpass"],
                    "bad" if ch["ch_name"] in info["bads"] else "good",
                ]
            )
    if events is not None and len(events):
        names = {int(v): k for k, v in (event_id or {}).items()}
        with open(path.parent / f"{base}_events.tsv", "w", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(["onset", "duration", "sample", "trial_type", "value"])
            for sample, _, value in events:
                onset = (int(sample) - raw.first_samp) / info["sfreq"]
                writer.writerow(
                    [
                        f"{onset:.6f}",
                        0,
                        int(sample),
                        names.get(int(value), "n/a"),
                        int(value),
                    ]
                )


def write_json_sidecar(path, description, sources=()):
    """The JSON sidecar of any other file (ICA, epochs, GLM, ...): what it
    is (``Description``) and what it was made from (``Sources``)."""
    path = Path(path)
    path.with_suffix(".json").write_text(
        json.dumps({"Description": description, "Sources": list(sources)}, indent=2)
    )
