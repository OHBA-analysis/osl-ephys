"""Where the pipeline writes its outputs.

Every output path of the pipeline is made in this module, and nowhere
else. That keeps the folder structure in one place, so that another
structure (e.g. BIDS derivatives) only needs to change this module.

Each stage writes to a folder named after the stage, with a folder for
each session inside it. For a config that runs each section once::

    pipeline.json                      the stages that ran here, in order
    logs/<stage>/                      a log file per session, for each run
                                       of stages (named after its first stage)
    maxfilter/<id>/                    the maxfiltered recording
    preproc/<id>/<id>_preproc-raw.fif  the preprocessed data, with the
                                       stage's other results next to it
                                       (<id>_ica.fif, <id>_events.npy, ...)
                                       and the ICA review's decisions
                                       (<id>_ica-labels.txt, <id>_bad-segments.txt)
    coreg/surfaces/<subject>/          the surfaces of the subject's
                                       structural MRI (RHINO or FreeSurfer)
    coreg/<head model>/                the coregistration
    source_recon/<head model>/         the forward model, and bem/
    source_recon/<id>/                 the beamformer filters (or the
                                       minimum-norm inverse operator)
    parcellation/<id>/<id>_atlas-Glasser52_desc-lcmvOrth_parc-raw.fif
                                       the parcel time courses, named after
                                       their atlas and method; sign flipping
                                       writes <id>_..._desc-lcmvOrthSflip_...
                                       next to them
    group/                             the results of a group stage; with by,
                                       a folder per unit: group/<unit>/
    provenance/<id>.json               what each stage did for the session,
                                       and which files it wrote
    qc/report.html                     the QC report, and qc/ica_review/<id>/:
                                       the pages to review the ICA in the
                                       browser (osl-ephys ica review)

``<head model>`` is the session's ``head_model_id``, or else its ``id``.
When each session has its own head model (the default),
``source_recon/<id>/`` holds both its forward model and its filters.

A stage that comes back is named ``preproc2``, ``coreg2``, ... or by
``name:`` in the config (e.g. ``stats``), and writes in the same way to its
own folder: ``stats/<id>/<id>_stats-raw.fif``. The stages after it read
from the folders of the coreg and source_recon stages they use (see
:func:`osl_ephys.pipeline.record.contexts`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

# The steps that write parcel time courses, and the source method each uses
# (None: its source_method option)
_PARCELLATE = {
    "parcellate": None,  # its source_method option, lcmv by default
    "beamform_and_parcellate": "lcmv",
    "minimum_norm_and_parcellate": "minimum_norm",
}


def parcellation_options(stage) -> tuple[dict, str]:
    """The options of a stage's parcellation step, and the source estimator
    it uses: ``lcmv``, or the inverse method of the minimum norm (``mne``,
    ``dspm``, ``sloreta`` or ``eloreta``), as its ``inverse_method`` option
    gives it."""
    options, estimator = {}, "lcmv"
    for name, step_options in stage.steps:
        if name in _PARCELLATE:
            options = {
                RENAMED.get(k, k): v for k, v in step_options.items()
            }  # (a stage recorded before the options were renamed)
            method = (
                _PARCELLATE[name]
                or str(step_options.get("source_method", "lcmv")).lower()
            )
            estimator = (
                "lcmv"
                if method == "lcmv"
                else str(step_options.get("inverse_method", "MNE")).lower()
            )
    return options, estimator


def atlas_label(parcellation_file) -> str:
    """A short name for an atlas, to use in file names.

    For the atlases of osl-files, the atlas and its number of parcels:
    ``Glasser52`` for ``atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz``.
    For any other file, its name without the extension, keeping only
    letters and digits: ``aparc`` for the FreeSurfer annotation ``aparc``.
    """
    name = Path(str(parcellation_file)).name
    name = re.sub(r"(\.nii\.gz|\.nii|\.annot|\.gii)$", "", name)
    fields = dict(re.findall(r"([A-Za-z]+)-([A-Za-z0-9]+)", name))
    if "atlas" in fields:
        return fields["atlas"] + fields.get("nparc", "")
    return re.sub(r"[^A-Za-z0-9]", "", name) or "atlas"


def _camel(*parts) -> str:
    """Join words into one label in camelCase, the way BIDS writes labels:
    ``lcmv``, ``orth`` and ``parcellation2`` give ``lcmvOrthParcellation2``.
    Empty words are left out."""
    parts = [str(p) for p in parts if p]
    return "".join([parts[0]] + [p[0].upper() + p[1:] for p in parts[1:]])


def unit_label(values) -> str:
    """The folder name of a unit of a group stage, made from its values of
    the ``by`` columns: ``sub-01`` for ``by: subject``, ``sub-01_faces`` for
    ``by: [subject, task]``."""
    return "_".join(re.sub(r"[^A-Za-z0-9-]", "", str(v)) for v in values)


def mri_id(session) -> str:
    """Which MRI a session uses: its ``mri_id``, else its subject, else its
    id."""
    return session.get("mri_id") or session.get("subject") or session["id"]


def _name(stage) -> str:
    """A stage's name, given the stage or its name."""
    return stage if isinstance(stage, str) else stage.name


def review_folder(stage="preproc") -> str:
    """The folder in ``qc`` of the ICA review pages of a preproc stage:
    ``ica_review``, or ``ica_review_<stage>`` for a stage not named
    preproc."""
    name = _name(stage)
    return "ica_review" if name == "preproc" else f"ica_review_{name}"


# Options renamed in version 3 (see osl_ephys.pipeline.config.RENAMED_OPTIONS)
RENAMED = {"orthogonalisation": "orthogonalization"}


# The layouts an output directory can have: this module's (the default), and
# a BIDS derivatives dataset (osl_ephys.pipeline.bids.BIDSLayout)
LAYOUTS = ("stages", "bids")


# What pipeline.json records about the layout of its output directory
SETTINGS = ("layout", "datatype", "preproc_dir", "surfaces_dir")


def recorded_settings(outdir) -> dict:
    """The layout settings an output directory's ``pipeline.json`` records:
    ``layout``, ``datatype`` for the BIDS layout, and ``preproc_dir`` and
    ``surfaces_dir`` if they were given."""
    path = Path(outdir) / "pipeline.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return {k: data[k] for k in SETTINGS if data.get(k)}


def recorded_layout(outdir) -> str | None:
    """The layout an output directory's ``pipeline.json`` records, if any."""
    return recorded_settings(outdir).get("layout")


def make_layout(outdir, kind=None, datatype=None, preproc_dir=None, surfaces_dir=None):
    """The layout of an output directory.

    Parameters
    ----------
    outdir : str or Path
        The output directory.
    kind : {"stages", "bids"}, optional
        The layout; by default the one ``pipeline.json`` records, else
        ``stages`` (:class:`Layout`). ``bids`` is a BIDS derivatives dataset
        (:class:`osl_ephys.pipeline.bids.BIDSLayout`).
    datatype : {"meg", "eeg"}, optional
        The data type of the BIDS layout, where a session's own is not known
        (see :meth:`~osl_ephys.pipeline.bids.BIDSLayout.datatype_of`): by
        default the one ``pipeline.json`` records, else ``meg``.
    preproc_dir, surfaces_dir : str or Path, optional
        Folders outside the output directory for the preprocessed data and
        the surfaces; by default those ``pipeline.json`` records, if any.
    """
    recorded = recorded_settings(outdir)
    kind = kind or recorded.get("layout") or "stages"
    if kind not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, got {kind!r}.")
    dirs = {
        "preproc_dir": preproc_dir or recorded.get("preproc_dir"),
        "surfaces_dir": surfaces_dir or recorded.get("surfaces_dir"),
    }
    if kind == "bids":
        from osl_ephys.pipeline.bids import BIDSLayout

        datatype = datatype or recorded.get("datatype") or "meg"
        return BIDSLayout(outdir, datatype=datatype, **dirs)
    return Layout(outdir, **dirs)


class Layout:
    """The paths of the pipeline's outputs in an output directory.

    Parameters
    ----------
    outdir : str or Path
        The output directory.
    preproc_dir : str or Path, optional
        Another folder for the stage named preproc than ``outdir/preproc``,
        e.g. preprocessed data kept elsewhere.
    surfaces_dir : str or Path, optional
        Another folder for the surfaces of the stage named coreg (a folder
        per subject) than ``outdir/coreg/surfaces``.
    """

    kind = "stages"

    def __init__(self, outdir, preproc_dir=None, surfaces_dir=None):
        self.outdir = Path(outdir)
        self.preproc_dir = Path(preproc_dir) if preproc_dir else None
        self.surfaces_root_dir = Path(surfaces_dir) if surfaces_dir else None

    def settings(self) -> dict:
        """What ``pipeline.json`` records about this layout."""
        return {
            "layout": self.kind,
            "preproc_dir": str(self.preproc_dir) if self.preproc_dir else None,
            "surfaces_dir": (
                str(self.surfaces_root_dir) if self.surfaces_root_dir else None
            ),
        }

    # The run

    @property
    def pipeline_file(self) -> Path:
        """The list of the stages that ran in this output directory (see
        :mod:`osl_ephys.pipeline.record`)."""
        return self.outdir / "pipeline.json"

    def record_file(self, session) -> Path:
        """What every stage did for a session, and the files it wrote:
        ``provenance/<id>.json``."""
        return self.outdir / "provenance" / f"{session['id']}.json"

    # The folders of a stage

    def stage_dir(self, stage) -> Path:
        """A stage's folder, named after the stage (for the stage named
        preproc, ``preproc_dir`` if given)."""
        if _name(stage) == "preproc" and self.preproc_dir is not None:
            return self.preproc_dir
        return self.outdir / _name(stage)

    def session_dir(self, session, stage) -> Path:
        """A session's folder in a stage: ``<stage>/<id>``."""
        return self.stage_dir(stage) / session["id"]

    def head_model(self, session) -> str:
        """The name of the folder with a session's coregistration and forward
        model: its ``head_model_id``, or else its ``id``. Sessions that share
        a head model share this folder."""
        return str(session.get("head_model_id") or session["id"])

    def surfaces_root(self, coreg="coreg") -> Path:
        """The folder with the surfaces of every subject made by a coreg
        stage: ``<stage>/surfaces``. For the FreeSurfer route this is
        FreeSurfer's ``SUBJECTS_DIR`` (with ``fsaverage`` in it)."""
        if _name(coreg) == "coreg" and self.surfaces_root_dir is not None:
            return self.surfaces_root_dir
        return self.stage_dir(coreg) / "surfaces"

    def surfaces_dir(self, session, coreg="coreg") -> Path:
        """The surfaces of a session's structural MRI:
        ``<stage>/surfaces/<subject>``, or ``<stage>/surfaces/<mri_id>``
        for a subject with several MRIs (see
        :func:`~osl_ephys.pipeline.manifest.assign_mri_ids`)."""
        return self.surfaces_root(coreg) / str(mri_id(session))

    def freesurfer_dir(self, coreg="coreg") -> Path:
        """FreeSurfer's ``SUBJECTS_DIR`` for a coreg stage on the FreeSurfer
        route: the folder with every subject's surfaces (and fsaverage)."""
        return self.surfaces_root(coreg)

    def coreg_dir(self, session, coreg="coreg") -> Path:
        """The coregistration made by a coreg stage: ``<stage>/<head model>``."""
        return self.stage_dir(coreg) / self.head_model(session)

    def forward_dir(self, session, source_recon="source_recon") -> Path:
        """The forward model made by a source_recon stage:
        ``<stage>/<head model>``."""
        return self.stage_dir(source_recon) / self.head_model(session)

    def src_dir(self, session, source_recon="source_recon") -> Path:
        """The beamformer filters (or inverse operator) made by a
        source_recon stage: ``<stage>/<id>``."""
        return self.session_dir(session, source_recon)

    def review_dir(self, stage="preproc") -> Path:
        """The browser review pages of the ICAs of a preproc stage, a folder
        per session: ``qc/ica_review`` (``qc/ica_review_<stage>`` for
        another stage). They are something to look at, like the QC report,
        and all sessions' pages are under one folder, so that the review can
        go from one session to the next. The labels the review saves are
        kept with the session's ICA (:meth:`ica_label_files`)."""
        return self.outdir / "qc" / review_folder(stage)

    def ica_label_files(self, session, stage="preproc") -> tuple[Path, Path]:
        """The ICA review's decisions for a session, next to its ICA: the
        labels of the components (``<id>_ica-labels.txt``) and the bad
        segments marked during the review (``<id>_bad-segments.txt``)."""
        folder = self.session_dir(session, stage)
        return (
            folder / f"{session['id']}_ica-labels.txt",
            folder / f"{session['id']}_bad-segments.txt",
        )

    def group_dir(self, stage, unit=None, by=None, values=None) -> Path:
        """The results of a group stage, or of one unit of it
        (``<stage>/<unit>``). ``by`` and ``values`` are the unit's columns
        and their values (the BIDS layout names the folder after them)."""
        return self.stage_dir(stage) / unit if unit else self.stage_dir(stage)

    def group_outbase(self, stage, unit=None, by=None, values=None) -> str:
        """The pattern that :func:`~osl_ephys.preproc.dataset.write_dataset`
        names the results of a group stage (or of a unit of it) with:
        ``<stage>/[<unit>/]{ftype}.{fext}``, e.g. ``groupstats/group_glm.pkl``."""
        return str(self.group_dir(stage, unit, by, values) / "{ftype}.{fext}")

    # The data files

    def preproc_file(self, session, stage) -> Path:
        """The data file a preproc stage writes for a session:
        ``<stage>/<id>/<id>_<stage>-raw.fif``. A session with a
        ``preproc_file`` column has its preprocessed data written there
        instead (the stage named preproc only)."""
        name = _name(stage)
        if name == "preproc" and session.get("preproc_file"):
            return Path(session["preproc_file"])
        return self.session_dir(session, name) / f"{session['id']}_{name}-raw.fif"

    def adopt_datatype(self, session, data) -> None:
        """Note the data type of the data a stage is about to write, for the
        layouts that name files after it (BIDS); nothing here."""

    def raw_ftype(self, stage, session=None) -> str:
        """The end of the name of a preproc stage's data file:
        ``<stage>-raw`` (``<id>_<stage>-raw.fif``)."""
        return f"{_name(stage)}-raw"

    def figure_file(self, session, stage, name) -> Path:
        """Where a figure that a step of a coreg, source_recon or
        parcellation stage made goes: ``<stage>/<id>/<stage>_<name>.png``."""
        return self.session_dir(session, stage) / f"{_name(stage)}_{name}.png"

    def outbase(self, session, stage) -> str:
        """The pattern that :func:`~osl_ephys.preproc.dataset.write_dataset`
        names a session's results of a preproc stage with, e.g.
        ``stats/<id>/{run_id}_{ftype}.{fext}``."""
        return str(self.session_dir(session, stage) / "{run_id}_{ftype}.{fext}")

    def parc_file(self, session, stage) -> Path:
        """The parcel time courses a parcellation stage writes for a session.

        The file name says how they were made, from the options of the
        stage's parcellation step: the atlas (``atlas-Glasser52``), and in
        ``desc`` the source estimator (``lcmv``, or the minimum norm's
        inverse method: ``mne``, ``dspm``, ``sloreta``, ``eloreta``) with
        ``Orth`` for symmetric orthogonalization. For example
        ``parcellation/<id>/<id>_atlas-Glasser52_desc-lcmvOrth_parc-raw.fif``.
        A later parcellation stage writes the same name to its own folder.
        """
        options, method = parcellation_options(stage)
        entities = []
        if options.get("parcellation_file"):
            entities.append(f"atlas-{atlas_label(options['parcellation_file'])}")
        orth = options.get("orthogonalization") not in (None, "none", "None")
        entities.append(f"desc-{_camel(method, 'orth' if orth else None)}")
        return (
            self.session_dir(session, stage)
            / f"{session['id']}_{'_'.join(entities)}_parc-raw.fif"
        )

    def eyes_file(self, session, stage) -> Path:
        """The eye time courses a source_recon stage writes for a session
        (see :func:`osl_ephys.source_recon.steps.beamform_eyes`):
        ``source_recon/<id>/<id>_eyes-raw.fif``."""
        return self.session_dir(session, stage) / f"{session['id']}_eyes-raw.fif"

    def flipped_file(self, parc_file, stage=None, session=None) -> Path:
        """Where the sign-flipped version of a data file goes: next to the
        original, with ``Sflip`` added to its ``desc``
        (``..._desc-lcmvOrthSflip_parc-raw.fif``), or ``desc-sflip`` for a
        file without one. A sign flip in a later group stage adds that
        stage's name as well, as both flips sit next to the same original.
        When the original is outside the output directory (e.g. a recording
        given in the sessions), the file goes to the group stage's folder
        for the session instead: ``<stage>/<id>/``."""
        parc_file = Path(parc_file)
        repeated = (
            stage.name
            if stage is not None and stage.name not in ("group", "parcellation")
            else None
        )
        added = _camel("sflip", repeated)
        name, n = re.subn(
            r"_desc-([A-Za-z0-9]+)_",
            lambda m: f"_desc-{_camel(m.group(1), added)}_",
            parc_file.name,
            count=1,
        )
        if not n:
            # No desc yet: before the suffix (``parc-raw.fif``, ``preproc-raw.fif``)
            name, n = re.subn(
                r"_([A-Za-z0-9-]+\.fif)$", rf"_desc-{added}_\1", parc_file.name
            )
        if not n:
            name = re.sub(r"\.fif$", "", parc_file.name) + f"_desc-{added}_raw.fif"
        directory = parc_file.parent
        if (
            session is not None
            and self.outdir.resolve() not in directory.resolve().parents
        ):
            directory = self.session_dir(session, stage or "group")
        return directory / name

    # The files that describe the outputs: none in this layout (the BIDS
    # layout writes a BIDS dataset's description and sidecar files)

    def prepare(self, sessions) -> None:
        """Write the files that describe the output directory, before a run."""

    def describe(self, session, stage, outputs, sources=()) -> None:
        """Write the files that describe what a stage wrote for a session
        (``outputs``: ``{kind: path}``), made from ``sources``."""

    def describe_group(self, stage, files, sources=()) -> None:
        """Write the files that describe a group stage's results."""

    # Everything a stage needs

    def stage_paths(self, session, stage, context=None, input_file=None) -> dict:
        """Every path a stage needs for a session. The steps find them in
        ``dataset["paths"]``.

        Parameters
        ----------
        session : dict
            The session.
        stage : Stage
            The stage.
        context : dict, optional
            Which stages' surfaces, coregistration and source reconstruction
            the stage uses (see :func:`osl_ephys.pipeline.record.contexts`);
            the first stage of each section by default.
        input_file : str or Path, optional
            The data file the stage reads.

        Returns
        -------
        paths : dict
            ``outdir``; ``stage_dir`` and ``session_dir``, the stage's folder
            and the session's folder in it, where the stage writes;
            ``record_file``; the folders of the surfaces, coregistration,
            forward model and filters it uses (``surfaces_dir``,
            ``freesurfer_dir``, ``coreg_dir``, ``forward_dir``, ``src_dir``); the data it reads
            (``input_file``) and the data it writes (``preproc_file`` for a
            preproc stage, ``eyes_file`` for a source_recon stage,
            ``parc_file`` for a parcellation stage); for a
            preproc stage, ``review_dir`` for ICA review pages and
            ``ica_label_file`` and ``bad_segments_file`` for the review's
            decisions. For a
            coreg, source_recon or parcellation stage, ``preproc_file`` is
            the sensor data it reads, as these steps expect.
        """
        context = context or {}
        surfaces = context.get("surfaces", "coreg")
        coreg = context.get("coreg", "coreg")
        source_recon = context.get("source_recon", "source_recon")
        paths = {
            "outdir": self.outdir,
            "stage_dir": self.stage_dir(stage),
            "session_dir": self.session_dir(session, stage),
            "record_file": self.record_file(session),
            "surfaces_dir": self.surfaces_dir(session, surfaces),
            "freesurfer_dir": self.freesurfer_dir(surfaces),
            "coreg_dir": self.coreg_dir(session, coreg),
            "forward_dir": self.forward_dir(session, source_recon),
            "src_dir": self.src_dir(session, source_recon),
            "input_file": Path(input_file) if input_file else None,
        }
        if stage.section == "preproc":
            paths["preproc_file"] = self.preproc_file(session, stage)
            paths["review_dir"] = self.review_dir(stage)
            paths["ica_label_file"], paths["bad_segments_file"] = self.ica_label_files(
                session, stage
            )
        else:
            paths["preproc_file"] = paths["input_file"]
        if stage.section == "source_recon":
            paths["eyes_file"] = self.eyes_file(session, stage)
        if stage.section == "parcellation":
            paths["parc_file"] = self.parc_file(session, stage)
        return paths


def qc_folder(stage, default) -> str:
    """The folder under the QC directory for a stage's QC: ``default``
    (``preproc``, ``parc``) for the first visit of a section, the stage's
    name for a later one."""
    return default if stage.name == stage.section else stage.name
