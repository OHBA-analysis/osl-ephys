"""Where the pipeline writes its outputs.

Every output path of the pipeline is made in this module, and nowhere
else. That keeps the folder structure in one place, so that another
structure (e.g. BIDS derivatives) only needs to change this module.

The output directory looks like this::

    pipeline.json                    the stages that ran here, in order
    maxfilter/                       maxfiltered recordings
    preproc/<id>_preproc-raw.fif     the preprocessed data of each session,
                                     with the stage's other results next to
                                     it (<id>_glm.pkl, <id>_epo.fif, ...)
    <stage>/<id>_<stage>-raw.fif     the same for a later preproc stage,
                                     e.g. stats/ for a stage named stats
    surfaces/<subject>/              the surfaces of a subject's structural MRI
    <head model>/coreg/              the coregistration and forward model
    <id>/src/                        the beamformer filters
    <id>/<id>_atlas-<atlas>_desc-<method>_parc-raw.fif
                                     the parcel time courses, named after
                                     their atlas and method, e.g.
                                     atlas-Glasser52_desc-lcmvOrth; once sign
                                     flipped, desc-lcmvOrthSflip
    <id>/provenance.json             what each stage did for the session,
                                     and which files it wrote
    group/                           the results of a group stage; with by,
                                     a folder per unit (e.g. per subject):
                                     <stage>/<unit>/
    logs/<stage>/                    a log file per session, for each run of
                                     stages (named after its first stage)

``<head model>`` is the session's ``head_model_id``, or else its ``id``.

The first time a section comes in a config, its stage is named after the
section, and writes to the places above. When a section comes back, its
stage has another name, and its outputs go elsewhere so that they do not
overwrite the first:

- a preproc or group stage writes to a folder named after the stage;
- a coreg or source_recon stage writes to ``<head model>/<stage>/`` and
  ``<id>/<stage>/``, and the stages after it use those;
- a parcellation stage adds its name to the ``desc`` of its parcel files.
"""

from __future__ import annotations

import re
from pathlib import Path

# The steps that write parcel time courses, and the source method each uses
# (None: its source_method option)
_PARCELLATE = {
    "parcellate": None,  # its source_method option, lcmv by default
    "beamform_and_parcellate": "lcmv",
    "minimum_norm_and_parcellate": "mne",
}
_METHODS = {"lcmv": "lcmv", "minimum_norm": "mne", "mne": "mne"}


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


class Layout:
    """The paths of the pipeline's outputs in an output directory.

    Parameters
    ----------
    outdir : str or Path
        The output directory.
    """

    def __init__(self, outdir):
        self.outdir = Path(outdir)

    # The run

    @property
    def pipeline_file(self) -> Path:
        """The list of the stages that ran in this output directory (see
        :mod:`osl_ephys.pipeline.record`)."""
        return self.outdir / "pipeline.json"

    # Sessions, subjects and head models

    def session_dir(self, session) -> Path:
        """A session's own folder, with its parcel time courses, filters and
        ``provenance.json``."""
        return self.outdir / session["id"]

    def surfaces_dir(self, session) -> Path:
        """The folder with the surfaces of the structural MRI of the session's
        subject."""
        return self.outdir / "surfaces" / str(session.get("subject", session["id"]))

    def head_model(self, session) -> str:
        """The name of the folder with the session's coregistration and
        forward model: its ``head_model_id``, or else its ``id``."""
        return str(session.get("head_model_id") or session["id"])

    def coreg_dir(self, session, coreg_stage=None) -> Path:
        """The folder with the coregistration made by a coreg stage."""
        folder = "coreg" if coreg_stage in (None, "coreg") else coreg_stage
        return self.outdir / self.head_model(session) / folder

    def forward_dir(self, session, coreg_stage=None, source_recon_stage=None) -> Path:
        """The folder with the forward model made by a source_recon stage.

        That is the folder of the coregistration it was made from, unless
        source_recon runs more than once: then a later source_recon stage
        has a folder of its own, so that a forward model with, e.g., another
        grid step does not overwrite the first.
        """
        if source_recon_stage in (None, "source_recon"):
            return self.coreg_dir(session, coreg_stage)
        return self.outdir / self.head_model(session) / source_recon_stage

    def src_dir(self, session, source_recon_stage=None) -> Path:
        """The folder with the beamformer filters (or minimum-norm inverse
        operator) made by a source_recon stage: ``<id>/src``, or
        ``<id>/<stage>`` for a later source_recon stage."""
        folder = "src" if source_recon_stage in (None, "source_recon") else source_recon_stage
        return self.session_dir(session) / folder

    # Stages

    def stage_dir(self, stage) -> Path:
        """The folder of a preproc, maxfilter or group stage, named after
        the stage."""
        return self.outdir / stage.name

    def preproc_file(self, session, stage) -> Path:
        """The data file a preproc stage writes for a session:
        ``<stage>/<id>_<stage>-raw.fif``. A session with a ``preproc_file``
        column has its preprocessed data written there instead (the stage
        named preproc only)."""
        if stage.name == "preproc" and session.get("preproc_file"):
            return Path(session["preproc_file"])
        return self.stage_dir(stage) / f"{session['id']}_{stage.name}-raw.fif"

    def outbase(self, stage) -> str:
        """The pattern that :func:`~osl_ephys.preproc.dataset.write_dataset`
        names the results of a preproc stage with, e.g.
        ``stats/{run_id}_{ftype}.{fext}``."""
        return str(self.stage_dir(stage) / "{run_id}_{ftype}.{fext}")

    def parc_file(self, session, stage) -> Path:
        """The parcel time courses a parcellation stage writes for a session.

        The file name says how they were made, from the options of the
        stage's parcellation step: the atlas (``atlas-Glasser52``), and in
        ``desc`` the method (``lcmv`` or ``mne``) with ``Orth`` for
        symmetric orthogonalisation. For example
        ``<id>_atlas-Glasser52_desc-lcmvOrth_parc-raw.fif``. A later
        parcellation stage adds its name to ``desc``
        (``desc-lcmvOrthParcellation2``).
        """
        options, method = {}, "lcmv"
        for name, step_options in stage.steps:
            if name in _PARCELLATE:
                options = step_options
                method = _PARCELLATE[name] or _METHODS.get(
                    str(step_options.get("source_method", "lcmv")).lower(), "lcmv"
                )
        entities = []
        if options.get("parcellation_file"):
            entities.append(f"atlas-{atlas_label(options['parcellation_file'])}")
        orth = options.get("orthogonalisation") not in (None, "none", "None")
        repeated = stage.name if stage.name != "parcellation" else None
        entities.append(f"desc-{_camel(method, 'orth' if orth else None, repeated)}")
        return self.session_dir(session) / f"{session['id']}_{'_'.join(entities)}_parc-raw.fif"

    def flipped_file(self, parc_file, stage=None, session=None) -> Path:
        """Where the sign-flipped version of a data file goes.

        Its name is the original's with ``Sflip`` added to ``desc``:
        ``..._desc-lcmvOrth_parc-raw.fif`` becomes
        ``..._desc-lcmvOrthSflip_parc-raw.fif``. A file without a ``desc``
        gets ``desc-sflip``. A sign flip in a later group stage adds that
        stage's name as well. The file goes next to the original, or in the
        session's folder when the original is outside the output directory
        (e.g. a recording given in the sessions).
        """
        parc_file = Path(parc_file)
        repeated = stage.name if stage is not None and stage.name not in ("group", "parcellation") else None
        added = _camel("sflip", repeated)
        name, n = re.subn(
            r"_desc-([A-Za-z0-9]+)_", lambda m: f"_desc-{_camel(m.group(1), added)}_", parc_file.name, count=1
        )
        if not n:
            # No desc yet: before the suffix (``parc-raw.fif``, ``preproc-raw.fif``)
            name, n = re.subn(r"_([A-Za-z0-9-]+\.fif)$", rf"_desc-{added}_\1", parc_file.name)
        if not n:
            name = re.sub(r"\.fif$", "", parc_file.name) + f"_desc-{added}_raw.fif"
        directory = parc_file.parent
        if session is not None and self.outdir.resolve() not in directory.resolve().parents:
            directory = self.session_dir(session)
        return directory / name

    def group_dir(self, stage, unit=None) -> Path:
        """The folder with the results of a group stage, or of one unit of
        it (``<stage>/<unit>``)."""
        return self.stage_dir(stage) / unit if unit else self.stage_dir(stage)

    def maxfilter_dir(self, stage) -> Path:
        """The folder with the recordings a maxfilter stage writes."""
        return self.stage_dir(stage)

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
            Which coreg and source_recon stages' outputs the stage uses (see
            :func:`osl_ephys.pipeline.record.contexts`); the first of each
            by default.
        input_file : str or Path, optional
            The data file the stage reads.

        Returns
        -------
        paths : dict
            The folders (``outdir``, ``session_dir``, ``surfaces_dir``,
            ``coreg_dir``, ``forward_dir``, ``src_dir``, ``stage_dir``), the
            data the stage reads (``input_file``) and the data it writes
            (``preproc_file`` for a preproc stage, ``parc_file`` for a
            parcellation stage). For a coreg, source_recon or parcellation
            stage, ``preproc_file`` is the sensor data it reads, as these
            steps expect.
        """
        context = context or {}
        coreg, source_recon = context.get("coreg"), context.get("source_recon")
        paths = {
            "outdir": self.outdir,
            "session_dir": self.session_dir(session),
            "surfaces_dir": self.surfaces_dir(session),
            "coreg_dir": self.coreg_dir(session, coreg),
            "forward_dir": self.forward_dir(session, coreg, source_recon),
            "src_dir": self.src_dir(session, source_recon),
            "stage_dir": self.stage_dir(stage),
            "input_file": Path(input_file) if input_file else None,
        }
        if stage.section == "preproc":
            paths["preproc_dir"] = self.stage_dir(stage)
            paths["preproc_file"] = self.preproc_file(session, stage)
        else:
            paths["preproc_file"] = paths["input_file"]
        if stage.section == "parcellation":
            paths["parc_file"] = self.parc_file(session, stage)
        return paths

    # Where earlier versions of osl-ephys left their outputs. Output
    # directories from before the stages recorded the files they wrote are
    # read from these places

    def legacy_preproc_file(self, session) -> Path:
        return self.outdir / "preproc" / f"{session['id']}_preproc-raw.fif"

    def legacy_glm_file(self, session) -> Path:
        return self.outdir / "preproc" / f"{session['id']}_glm.pkl"

    def legacy_parc_file(self, session) -> Path:
        return self.session_dir(session) / f"{session['id']}_parc-raw.fif"


def qc_folder(stage, default) -> str:
    """The folder under the QC directory for a stage's QC: ``default``
    (``preproc``, ``parc``) for the first visit of a section, the stage's
    name for a later one."""
    return default if stage.name == stage.section else stage.name
