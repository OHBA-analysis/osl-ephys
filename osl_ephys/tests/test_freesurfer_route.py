"""The FreeSurfer route on MNE's fsaverage: coregistration, surface forward
model, minimum norm and surface parcellation, without FreeSurfer itself."""

import os
from pathlib import Path

import mne
import pytest

from osl_ephys import files
from osl_ephys.pipeline import run_batch

FSAVERAGE = (
    Path(
        os.environ.get("SUBJECTS_DIR", Path.home() / "mne_data" / "MNE-fsaverage-data")
    )
    / "fsaverage"
)

CONFIG = """
preproc:
  - resample: {sfreq: 100}
coreg:
  - recon_all: {}
  - coregister: {n_init: 5}
source_recon:
  - forward_model: {spacing: oct5, ico: 3}
  - minimum_norm: {chantypes: [mag, grad], rank: {meg: 60}}
parcellation:
  - parcellate: {source_method: minimum_norm, parcellation_file: aparc, method: mean_flip}
"""


@pytest.mark.skipif(
    not FSAVERAGE.exists(),
    reason="MNE's fsaverage is not downloaded (mne.datasets.fetch_fsaverage)",
)
def test_freesurfer_route_on_fsaverage(tmp_path):
    # FreeSurfer's SUBJECTS_DIR is the coreg stage's surfaces folder
    (tmp_path / "coreg" / "surfaces").mkdir(parents=True)
    (tmp_path / "coreg" / "surfaces" / "fsaverage").symlink_to(FSAVERAGE)
    sessions = [
        {"id": "elekta", "subject": "fsaverage", "raw_file": files.test_data.elekta}
    ]

    results = run_batch(
        CONFIG,
        sessions,
        tmp_path,
        n_workers=1,
        qc_dir=False,
        surface_extraction_method="freesurfer",
    )
    assert results[0][1] == "ok", results

    for folder, name in (
        ("coreg", "coreg-trans.fif"),
        ("coreg", "coreg.json"),
        ("source_recon", "space-src.fif"),
        ("source_recon", "model-fwd.fif"),
        ("source_recon", "op-inv.fif"),
    ):
        assert (tmp_path / folder / "elekta" / name).exists(), name
    parc = mne.io.read_raw_fif(
        tmp_path
        / "parcellation"
        / "elekta"
        / "elekta_atlas-aparc_desc-mne_parc-raw.fif",
        verbose=False,
    )
    assert len(mne.pick_types(parc.info, misc=True)) == 68
    assert "bankssts-lh" in parc.ch_names


@pytest.mark.skipif(
    not FSAVERAGE.exists(),
    reason="MNE's fsaverage is not downloaded (mne.datasets.fetch_fsaverage)",
)
def test_freesurfer_route_in_the_bids_layout(tmp_path):
    # FreeSurfer's SUBJECTS_DIR is sourcedata/freesurfer, as fMRIPrep has it
    (tmp_path / "sourcedata" / "freesurfer").mkdir(parents=True)
    (tmp_path / "sourcedata" / "freesurfer" / "fsaverage").symlink_to(FSAVERAGE)
    sessions = [
        {
            "id": "elekta",
            "subject": "fsaverage",
            "task": "rest",
            "raw_file": files.test_data.elekta,
        }
    ]
    results = run_batch(
        CONFIG,
        sessions,
        tmp_path,
        n_workers=1,
        qc_dir=False,
        surface_extraction_method="freesurfer",
        layout="bids",
    )
    assert results[0][1] == "ok", results
    data = tmp_path / "sub-fsaverage" / "meg"
    for folder, name in (
        ("coreg", "coreg-trans.fif"),
        ("source_recon", "model-fwd.fif"),
        ("source_recon", "op-inv.fif"),
    ):
        assert (data / folder / name).exists(), name
    parc = data / "sub-fsaverage_task-rest_atlas-aparc_desc-mne_meg.fif"
    assert len(mne.pick_types(mne.io.read_info(parc, verbose=False), misc=True)) == 68
    # With its sidecar files
    assert (data / "sub-fsaverage_task-rest_atlas-aparc_desc-mne_channels.tsv").exists()
