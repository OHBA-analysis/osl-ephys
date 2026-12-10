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


@pytest.mark.fsl
def test_source_reconstruction_on_mni152_surfaces(sessions, tmp_path):
    results = run_batch(CONFIG, sessions, tmp_path, n_workers=2)
    assert {s for _, s, _, _ in results} == {"ok"}, results

    for id_ in ("elekta", "elekta2"):
        session_record = [e for e in provenance.read_records(tmp_path / id_) if e["section"] == "session"]
        assert session_record[0]["subject"] == "sub-01"
        coreg = tmp_path / id_ / "coreg"
        assert (coreg / "head_scaledmri-trans.fif").exists()
        assert (coreg / "coreg.png").exists()
        assert (coreg / "model-fwd.fif").exists()
        assert (tmp_path / id_ / "src" / "filters-lcmv.h5").exists()
        # Each stage records the files it wrote for the session
        outputs = {provenance.stage_of(e): e.get("outputs", {}) for e in provenance.read_records(tmp_path / id_)}
        assert outputs["coreg"] == {"transform": str(coreg / "head_scaledmri-trans.fif")}
        assert outputs["source_recon"]["forward_model"] == str(coreg / "model-fwd.fif")
        assert outputs["source_recon"]["source_grid"] == str(coreg / "model-mni-grid.nii.gz")
        assert outputs["parcellation"]["filters"] == str(tmp_path / id_ / "src" / "filters-lcmv.h5")
        assert outputs["parcellation"]["raw"].endswith("_desc-lcmvOrth_parc-raw.fif")
        parc = mne.io.read_raw_fif(
            tmp_path / id_ / f"{id_}_atlas-Glasser52_desc-lcmvOrth_parc-raw.fif", verbose=False
        )
        assert len(mne.pick_types(parc.info, misc=True)) == 52
        assert get_parcellation(parc.info) == {
            "parcellation_file": "atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz",
            "freesurfer": False,
            "n_parcels": 52,
            "source_method": "lcmv",
            "orthogonalisation": "symmetric",
        }
        flipped_file = tmp_path / id_ / f"{id_}_atlas-Glasser52_desc-lcmvOrthSflip_parc-raw.fif"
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
    summary = json.loads((tmp_path / "qc" / "src" / "elekta" / "summary.json").read_text())
    assert summary["rank_used"] == 60 and summary["rank_estimated"] >= 60
    report = (tmp_path / "qc" / "report.html").read_text()
    assert "Head shape distance, mean (mm)" in report and "Match after flipping" in report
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
"""


@pytest.mark.fsl
def test_volumetric_minimum_norm_on_mni152_surfaces(sessions, tmp_path):
    results = run_batch(
        MINIMUM_NORM_CONFIG, sessions[:1], tmp_path, n_workers=1, qc_dir=False
    )
    assert results[0][1] == "ok", results
    assert (tmp_path / "elekta" / "freesurfer" / "op-inv.fif").exists()
    outputs = {provenance.stage_of(e): e.get("outputs", {}) for e in provenance.read_records(tmp_path / "elekta")}
    assert outputs["source_recon"]["inverse_operator"] == str(tmp_path / "elekta" / "freesurfer" / "op-inv.fif")
    assert "filters" not in outputs["source_recon"]
    parc = mne.io.read_raw_fif(
        tmp_path / "elekta" / "elekta_atlas-Glasser52_desc-mneOrth_parc-raw.fif", verbose=False
    )
    assert len(mne.pick_types(parc.info, misc=True)) == 52
