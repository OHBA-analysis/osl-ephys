"""Where the pipeline writes its outputs.

Every path of the pipeline's outputs is made here, so that another layout
(e.g. BIDS derivatives) only has to replace this module's rules. The default
layout, under the output directory::

    pipeline.json                    the stages run here, in pipeline order
    maxfilter/                       maxfiltered files (<raw name>_proc-sss.fif)
    preproc/<id>_preproc-raw.fif     a preproc stage, with its other results
                                     (<id>_glm.pkl, <id>_epo.fif, ...); a stage
                                     named <stage>: <stage>/<id>_<stage>-raw.fif
    surfaces/<subject>/              the surfaces of a subject's structural MRI
    <head model>/coreg/              coregistration and forward model; a
                                     repeated coreg or source_recon stage
                                     writes to <head model>/<stage>/
    <id>/src/                        beamformer filters; a repeated
                                     source_recon stage: <id>/<stage>/
    <id>/<id>_atlas-<atlas>_desc-<method>_parc-raw.fif
                                     parcel time courses, named after their
                                     atlas and method (e.g. atlas-Glasser52,
                                     desc-lcmvOrth); sign flipped:
                                     desc-<method>Sflip
    <id>/provenance.json             the records of the session's stages, with
                                     the files each wrote
    group/                           a group stage; by units: <stage>/<unit>/
    logs/                            log files

A stage named after its section (the default the first time a section comes
in a config) writes where that section always wrote; the name of a repeated
stage goes into its folder or, for the parcel files, its ``desc``.
"""

from __future__ import annotations

import re
from pathlib import Path

# The steps that write parcel time courses, and the method each uses
_PARCELLATE = {
    "parcellate": None,  # its source_method option, lcmv by default
    "beamform_and_parcellate": "lcmv",
    "minimum_norm_and_parcellate": "mne",
}
_METHODS = {"lcmv": "lcmv", "minimum_norm": "mne", "mne": "mne"}


def atlas_label(parcellation_file) -> str:
    """A short label for an atlas, for file names: ``Glasser52`` for the
    osl-files atlas ``atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz``,
    else the file's name without its extension and with only letters and
    digits (``aparc`` for a FreeSurfer annotation)."""
    name = Path(str(parcellation_file)).name
    name = re.sub(r"(\.nii\.gz|\.nii|\.annot|\.gii)$", "", name)
    fields = dict(re.findall(r"([A-Za-z]+)-([A-Za-z0-9]+)", name))
    if "atlas" in fields:
        return fields["atlas"] + fields.get("nparc", "")
    return re.sub(r"[^A-Za-z0-9]", "", name) or "atlas"


def _camel(*parts) -> str:
    """Parts of a label joined in camelCase, as BIDS labels are written:
    ``lcmv``, ``orth``, ``parcellation2`` -> ``lcmvOrthParcellation2``."""
    parts = [str(p) for p in parts if p]
    return "".join([parts[0]] + [p[0].upper() + p[1:] for p in parts[1:]])


def unit_label(values) -> str:
    """A folder name for a unit of a group stage, from its ``by`` values."""
    return "_".join(re.sub(r"[^A-Za-z0-9-]", "", str(v)) for v in values)


class Layout:
    """The paths of the pipeline's outputs under ``outdir``.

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
        """The record of the stages run in this output directory."""
        return self.outdir / "pipeline.json"

    # Sessions, subjects and head models

    def session_dir(self, session) -> Path:
        """A session's own folder: its records, filters and parcel data."""
        return self.outdir / session["id"]

    def surfaces_dir(self, session) -> Path:
        """The surfaces of the session's subject's structural MRI."""
        return self.outdir / "surfaces" / str(session.get("subject", session["id"]))

    def head_model(self, session) -> str:
        """The id that owns the session's coregistration and forward model."""
        return str(session.get("head_model_id") or session["id"])

    def coreg_dir(self, session, coreg_stage=None) -> Path:
        """The coregistration of a coreg stage."""
        folder = "coreg" if coreg_stage in (None, "coreg") else coreg_stage
        return self.outdir / self.head_model(session) / folder

    def forward_dir(self, session, coreg_stage=None, source_recon_stage=None) -> Path:
        """The forward model of a source_recon stage: with the coregistration
        it was made from, or in the stage's own folder for a repeated stage."""
        if source_recon_stage in (None, "source_recon"):
            return self.coreg_dir(session, coreg_stage)
        return self.outdir / self.head_model(session) / source_recon_stage

    def src_dir(self, session, source_recon_stage=None) -> Path:
        """The beamformer filters (or inverse operator) of a source_recon stage."""
        folder = "src" if source_recon_stage in (None, "source_recon") else source_recon_stage
        return self.session_dir(session) / folder

    # Stages

    def stage_dir(self, stage) -> Path:
        """The folder of a preproc or maxfilter stage, or of a group stage
        without units: named after the stage."""
        return self.outdir / stage.name

    def preproc_file(self, session, stage) -> Path:
        """The data a preproc stage writes: ``<stage>/<id>_<stage>-raw.fif``,
        or the manifest's ``preproc_file`` for the stage named preproc."""
        if stage.name == "preproc" and session.get("preproc_file"):
            return Path(session["preproc_file"])
        return self.stage_dir(stage) / f"{session['id']}_{stage.name}-raw.fif"

    def outbase(self, stage) -> str:
        """The template :func:`~osl_ephys.preproc.dataset.write_dataset`
        names a preproc stage's results with."""
        return str(self.stage_dir(stage) / "{run_id}_{ftype}.{fext}")

    def parc_file(self, session, stage) -> Path:
        """The parcel time courses a parcellation stage writes, named after
        the atlas and the method of its parcellation step:
        ``<id>_atlas-Glasser52_desc-lcmvOrth_parc-raw.fif``. A repeated
        stage adds its name to the ``desc``."""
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
        """The sign-flipped version of parcel time courses: ``Sflip`` added
        to the ``desc`` (and the stage's name for a repeated group stage),
        next to the original, or in the session's folder when the original
        is not in the output directory."""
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
        """The results of a group stage, or of one of its units."""
        return self.stage_dir(stage) / unit if unit else self.stage_dir(stage)

    def maxfilter_dir(self, stage) -> Path:
        """The maxfiltered files of a maxfilter stage."""
        return self.stage_dir(stage)

    def stage_paths(self, session, stage, context=None, input_file=None) -> dict:
        """The paths a session's stage works with, as ``dataset["paths"]``.

        Parameters
        ----------
        session : dict
            The session.
        stage : Stage
            The stage.
        context : dict, optional
            The names of the coreg and source_recon stages whose outputs the
            stage uses (the latest before it).
        input_file : str or Path, optional
            The data the stage reads.

        Returns
        -------
        paths : dict
            ``outdir``, ``session_dir``, ``surfaces_dir``, ``coreg_dir``,
            ``forward_dir``, ``src_dir``; ``stage_dir`` and the stage's
            output (``preproc_file`` of a preproc stage, ``parc_file`` of a
            parcellation stage); and ``input_file``. For the coreg,
            source_recon and parcellation stages ``preproc_file`` is the
            sensor data they read.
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

    # Older output directories, written before the stages recorded their
    # outputs: where those runs left the data a later stage reads

    def legacy_preproc_file(self, session) -> Path:
        return self.outdir / "preproc" / f"{session['id']}_preproc-raw.fif"

    def legacy_glm_file(self, session) -> Path:
        return self.outdir / "preproc" / f"{session['id']}_glm.pkl"

    def legacy_parc_file(self, session) -> Path:
        return self.session_dir(session) / f"{session['id']}_parc-raw.fif"


def qc_folder(stage, default) -> str:
    """The QC folder of a session stage: ``default`` (``preproc``, ``parc``)
    for the stage named after its section, else the stage's name."""
    return default if stage.name == stage.section else stage.name
