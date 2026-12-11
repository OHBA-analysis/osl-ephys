"""Coregistration, forward model, beamforming and parcellation on the test
recordings, against the MNI152 surfaces (no FSL needed)."""

import mne
import pytest

from osl_ephys import files
from osl_ephys.parcellation.parcellation import get_parcellation
from osl_ephys.pipeline import provenance, run_batch
from osl_ephys.pipeline.config import load_config

CONFIG = """
preproc:
  - resample: {sfreq: 100}
coreg:
  - extract_fiducials_and_headshape: {}
  - coregister: {use_nose: false, allow_mri_scaling: true}
source_recon:
  - forward_model: {model: Single Layer, gridstep: 12}
parcellation:
  - beamform_and_parcellate:
      chantypes: [mag, grad]
      rank: {meg: 60}
      parcellation_file: atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz
      orthogonalisation: symmetric
group:
  - sign_flip: {n_embeddings: 5, method: spectral}
"""


@pytest.fixture(scope="module")
def sessions():
    return [
        {"id": "elekta", "subject": "sub-01", "raw_file": files.test_data.elekta},
        {"id": "elekta2", "subject": "sub-01", "raw_file": files.test_data.elekta},
    ]


def test_source_reconstruction_on_mni152_surfaces(sessions, tmp_path):
    results = run_batch(CONFIG, sessions, tmp_path, n_workers=2)
    assert {s for _, s, _, _ in results} == {"ok"}, results

    for id_ in ("elekta", "elekta2"):
        records = provenance.read_records(tmp_path / "provenance" / f"{id_}.json")
        session_record = [e for e in records if e["section"] == "session"]
        assert session_record[0]["subject"] == "sub-01"
        coreg = tmp_path / "coreg" / id_
        source = tmp_path / "source_recon" / id_
        assert (coreg / "head_scaledmri-trans.fif").exists()
        assert (coreg / "coreg.png").exists()
        assert (source / "model-fwd.fif").exists()
        assert (source / "bem" / "inner_skull.surf").exists()
        assert (source / "filters-lcmv.h5").exists()
        # Each stage records the files it wrote for the session
        outputs = {provenance.stage_of(e): e.get("outputs", {}) for e in records}
        assert outputs["coreg"] == {
            "transform": str(coreg / "head_scaledmri-trans.fif")
        }
        assert outputs["source_recon"]["forward_model"] == str(source / "model-fwd.fif")
        assert outputs["source_recon"]["source_grid"] == str(
            source / "model-mni-grid.nii.gz"
        )
        assert outputs["parcellation"]["filters"] == str(source / "filters-lcmv.h5")
        assert outputs["parcellation"]["raw"].endswith("_desc-lcmvOrth_parc-raw.fif")
        parc_dir = tmp_path / "parcellation" / id_
        parc = mne.io.read_raw_fif(
            parc_dir / f"{id_}_atlas-Glasser52_desc-lcmvOrth_parc-raw.fif",
            verbose=False,
        )
        assert len(mne.pick_types(parc.info, misc=True)) == 52
        assert get_parcellation(parc.info) == {
            "parcellation_file": "atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz",
            "freesurfer": False,
            "n_parcels": 52,
            "source_method": "lcmv",
            "orthogonalisation": "symmetric",
        }
        flipped_file = (
            parc_dir / f"{id_}_atlas-Glasser52_desc-lcmvOrthSflip_parc-raw.fif"
        )
        assert flipped_file.exists()
        # The records of the sign-flipped file put the config back together
        flipped = mne.io.read_info(flipped_file, verbose=False)
        pipeline = load_config(provenance.get_pipeline(flipped))
        expected = load_config(CONFIG)
        assert pipeline["stages"] == expected["stages"]
    assert (tmp_path / "qc" / "parc" / "elekta" / "psd_topo.webp").exists()
    assert (tmp_path / "qc" / "coreg" / "elekta" / "coreg.webp").exists()
    assert (tmp_path / "qc" / "group" / "sign_flip" / "sign_flip.webp").exists()
    # The beamformer's QC: the rank of the data, the dipoles and the power
    import json

    for name in ("rank.webp", "sources.webp"):
        assert (tmp_path / "qc" / "src" / "elekta" / name).exists()
    summary = json.loads(
        (tmp_path / "qc" / "src" / "elekta" / "summary.json").read_text()
    )
    assert summary["rank_used"] == 60 and summary["rank_estimated"] >= 60
    report = (tmp_path / "qc" / "report.html").read_text()
    assert (
        "Head shape distance, mean (mm)" in report and "Match after flipping" in report
    )
    assert "Fewest dipoles in a parcel" in report
    assert "Rank of the data" in report and "src/{id}/sources.webp" in report


MINIMUM_NORM_CONFIG = """
preproc:
  - resample: {sfreq: 100}
coreg:
  - extract_fiducials_and_headshape: {}
  - coregister: {use_nose: false, allow_mri_scaling: true}
source_recon:
  - forward_model: {model: Single Layer, gridstep: 12}
  - minimum_norm: {chantypes: [mag, grad], rank: {meg: 60}}
parcellation:
  - parcellate:
      source_method: minimum_norm
      parcellation_file: atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz
      orthogonalisation: symmetric
group:
  - sign_flip: {n_embeddings: 5, method: spectral}
"""


@pytest.mark.parametrize(
    "inverse_method, estimator",
    [(None, "mne"), ("dSPM", "dspm"), ("sLORETA", "sloreta"), ("eLORETA", "eloreta")],
)
def test_volumetric_minimum_norm_on_mni152_surfaces(
    sessions, tmp_path, inverse_method, estimator
):
    config = MINIMUM_NORM_CONFIG
    if inverse_method is not None:
        config = config.replace(
            "source_method: minimum_norm",
            f"source_method: minimum_norm\n      inverse_method: {inverse_method}",
        )
    # Both sessions: sign flipping needs two
    results = run_batch(config, sessions, tmp_path, n_workers=2, qc_dir=False)
    assert {s for _, s, _, _ in results} == {"ok"}, results
    inverse = tmp_path / "source_recon" / "elekta" / "op-inv.fif"
    assert inverse.exists()
    records = provenance.read_records(tmp_path / "provenance" / "elekta.json")
    outputs = {provenance.stage_of(e): e.get("outputs", {}) for e in records}
    assert outputs["source_recon"]["inverse_operator"] == str(inverse)
    assert "filters" not in outputs["source_recon"]
    # The estimator is in the name: desc-mneOrth, desc-dspmOrth, ...
    parc_dir = tmp_path / "parcellation" / "elekta"
    parc = mne.io.read_raw_fif(
        parc_dir / f"elekta_atlas-Glasser52_desc-{estimator}Orth_parc-raw.fif",
        verbose=False,
    )
    assert len(mne.pick_types(parc.info, misc=True)) == 52
    assert (
        parc_dir / f"elekta_atlas-Glasser52_desc-{estimator}OrthSflip_parc-raw.fif"
    ).exists()


def keep_this(dataset, userargs):
    dataset["kept"] = 1
    return dataset


def test_preproc_and_qc_directories_can_be_elsewhere(sessions, tmp_path):
    results = run_batch(
        "preproc:\n  - resample: {sfreq: 100}\n  - keep_this: {}\n",
        [{**sessions[0], "age": 30}],
        tmp_path / "osl",
        n_workers=1,
        preproc_dir=tmp_path / "preproc",
        qc_dir=tmp_path / "qc",
        extra_funcs=[keep_this],
    )
    assert results[0][1] == "ok", results
    assert (tmp_path / "preproc" / "elekta" / "elekta_preproc-raw.fif").exists()
    assert not (tmp_path / "osl" / "preproc").exists()
    # What a custom step adds is saved, the settings and inputs of the run are not
    pickles = [f.name for f in (tmp_path / "preproc" / "elekta").glob("*.pkl")]
    assert pickles == ["elekta_kept.pkl"]
    assert (tmp_path / "qc" / "report.html").exists()
    # Recorded, so that later runs (and the ICA review) find it
    from osl_ephys.pipeline.layout import make_layout

    assert make_layout(tmp_path / "osl").preproc_file({"id": "elekta"}, "preproc") == (
        tmp_path / "preproc" / "elekta" / "elekta_preproc-raw.fif"
    )
