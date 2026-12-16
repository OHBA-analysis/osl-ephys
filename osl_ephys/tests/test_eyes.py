"""The activity of the eyes, reconstructed from the MEG of the Elekta test
recording against the MNI152 surfaces (no FSL needed)."""

import shutil
from pathlib import Path

import mne
import nibabel as nib
import numpy as np
import pytest

from osl_ephys import files
from osl_ephys.parcellation.parcellation import get_parcellation
from osl_ephys.pipeline import run_batch
from osl_ephys.session import Session
from osl_ephys.source_recon.beamforming import (
    eye_time_courses,
    lcmv_beamformer,
    mri_includes_eyes,
)
from osl_ephys.source_recon.beamforming.eyes import (
    EYE_CENTERS_MNI,
    EYE_CHANNELS,
    _eye_leadfields,
)
from osl_ephys.utils.picks import data_picks

CONFIG = """
preproc:
  - resample: {sfreq: 100}
coreg:
  - extract_fiducials_and_headshape: {}
  - coregister: {use_nose: false, allow_mri_scaling: true}
source_recon:
  - forward_model: {model: Single Layer, gridstep: 12}
  - beamform: {chantypes: [mag, grad], rank: {meg: 60}}
  - beamform_eyes: {}
parcellation:
  - parcellate:
      parcellation_file: atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz
      orthogonalization: symmetric
      eyes: true
"""


@pytest.fixture(scope="module")
def outdir(tmp_path_factory):
    outdir = tmp_path_factory.mktemp("eyes")
    sessions = [
        {"id": "elekta", "subject": "sub-01", "raw_file": files.test_data.elekta}
    ]
    results = run_batch(CONFIG, sessions, outdir, n_workers=1)
    assert {s for _, s, _, _ in results} == {"ok"}, results
    return outdir


@pytest.fixture
def session(outdir):
    return Session(
        outdir=outdir,
        id="elekta",
        surfaces_dir=files.mni152_surfaces.directory,
        preproc_file=outdir / "preproc" / "elekta" / "elekta_preproc-raw.fif",
    )


def test_parcel_file_has_the_eyes_after_the_parcels(outdir):
    (parc_file,) = (outdir / "parcellation").rglob("*_parc-raw.fif")
    raw = mne.io.read_raw_fif(parc_file, verbose=False)
    assert raw.ch_names[52:56] == EYE_CHANNELS
    assert raw.get_channel_types(picks=EYE_CHANNELS) == ["eog"] * 4
    assert np.all(np.std(raw.get_data(picks=EYE_CHANNELS), axis=1) > 0)
    # Parcel steps (e.g. sign flipping) leave the eyes out
    assert data_picks(raw.info) == [f"parcel_{i}" for i in range(52)]
    assert get_parcellation(raw.info)["eyes"] is True


def test_beamform_eyes_writes_the_eyes_of_the_parcel_file(outdir):
    (parc_file,) = (outdir / "parcellation").rglob("*_parc-raw.fif")
    eyes_file = outdir / "source_recon" / "elekta" / "elekta_eyes-raw.fif"
    parc = mne.io.read_raw_fif(parc_file, verbose=False)
    eyes = mne.io.read_raw_fif(eyes_file, verbose=False)
    assert eyes.get_channel_types(picks=EYE_CHANNELS) == ["eog"] * 4
    assert eyes.n_times == parc.n_times
    np.testing.assert_allclose(
        eyes.get_data(picks=EYE_CHANNELS), parc.get_data(picks=EYE_CHANNELS)
    )


@pytest.mark.parametrize("head_model", ["sphere", "bem"])
def test_simulated_eye_movements_are_recovered(session, tmp_path, head_model):
    raw = mne.io.read_raw_fif(session.preproc_file, preload=True, verbose=False)
    raw.pick(["mag", "grad"])

    # Independent horizontal and vertical gaze, the same for both eyes, as
    # strong as the rest of the data
    rng = np.random.default_rng(0)
    n, sfreq = raw.n_times, int(raw.info["sfreq"])
    horizontal = np.repeat(rng.uniform(-1, 1, n // sfreq + 1), sfreq)[:n]
    vertical = np.repeat(rng.uniform(-1, 1, n // 70 + 1), 70)[:n]
    L = _eye_leadfields(session, raw.ch_names, head_model)
    eyes = np.outer(L[:, 0] + L[:, 2], horizontal) + np.outer(
        L[:, 1] + L[:, 3], vertical
    )
    data = raw.get_data()
    raw._data = data + np.linalg.norm(data) / np.linalg.norm(eyes) * eyes

    session.filters_file = str(tmp_path / "filters-lcmv.h5")
    lcmv_beamformer(session, raw.copy(), chantypes=["mag", "grad"], rank={"meg": 60})
    eye_data = eye_time_courses(
        session, raw, reject_by_annotation=None, head_model=head_model
    )

    def corr(a, b):
        return np.corrcoef(a, b)[0, 1]

    for i, truth, other in [
        (0, horizontal, vertical),
        (1, vertical, horizontal),
        (2, horizontal, vertical),
        (3, vertical, horizontal),
    ]:
        # Positive is right (horizontal) or up (vertical)
        assert corr(eye_data[i], truth) > 0.8, (head_model, EYE_CHANNELS[i])
        assert abs(corr(eye_data[i], other)) < 0.2, (head_model, EYE_CHANNELS[i])


def test_eeg_filters_are_an_error(session):
    with pytest.raises(ValueError, match="MEG channels only"):
        _eye_leadfields(session, ["EEG001"], "sphere")


def test_mri_includes_eyes_detects_defacing(tmp_path):
    # The MNI152 T1 and its (identity) registration, as a session's MRI
    surfaces_dir = tmp_path / "surfaces"
    surfaces_dir.mkdir()
    for name in ("smri.nii.gz", "mni_mri-trans.fif"):
        shutil.copy(Path(files.mni152_surfaces.directory) / name, surfaces_dir / name)
    session = Session(outdir=tmp_path, id="mri", surfaces_dir=surfaces_dir)
    assert mri_includes_eyes(session)

    # Zero the face in front of the eye centers, as defacing does
    img = nib.load(surfaces_dir / "smri.nii.gz")
    mri = img.get_fdata()
    ijk = np.indices(mri.shape).reshape(3, -1).T
    xyz = nib.affines.apply_affine(img.affine, ijk).reshape(*mri.shape, 3)
    face = (xyz[..., 1] > EYE_CENTERS_MNI[0, 1] + 8) & (
        xyz[..., 2] < EYE_CENTERS_MNI[0, 2] + 20
    )
    mri[face] = 0
    nib.save(nib.Nifti1Image(mri, img.affine, img.header), surfaces_dir / "smri.nii.gz")
    assert not mri_includes_eyes(session)
