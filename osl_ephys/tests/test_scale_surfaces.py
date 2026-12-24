"""Scaling the surfaces to the headshape."""

import shutil
from pathlib import Path

import mne
import nibabel as nib
import numpy as np
import pytest

from osl_ephys import files, rhino
from osl_ephys.session import Session, SurfaceFilenames

coreg = pytest.importorskip("osl_ephys.rhino.coregistration")  # needs fslpy
forward = pytest.importorskip("osl_ephys.rhino.forward")

SCALING = np.diag([1.08, 0.95, 1.04])
COORDS_MNI = np.array([[-40, -20, 50], [30, 40, 10], [0, -90, 5]], dtype=float)


@pytest.fixture
def surfaces_dir(tmp_path):
    """A copy of the MNI152 surfaces (whose MRI space is MNI space)."""
    outdir = tmp_path / "surfaces"
    shutil.copytree(files.mni152_surfaces.directory, outdir)
    return outdir


@pytest.fixture
def preproc_file(tmp_path):
    """A recording whose headshape is the MNI152 scalp, scaled."""
    img = nib.load(files.mni152_surfaces.file("outskin_mesh.nii.gz"))
    scalp = nib.affines.apply_affine(img.affine, np.argwhere(img.get_fdata() > 0))
    scalp = scalp[scalp[:, 2] > -40]
    rng = np.random.default_rng(0)
    points = scalp[rng.choice(len(scalp), 500, replace=False)]
    nasion, lpa, rpa = [1, 85, -41], [-83, -20, -65], [83, -20, -65]
    montage = mne.channels.make_dig_montage(
        nasion=SCALING @ nasion / 1000,
        lpa=SCALING @ lpa / 1000,
        rpa=SCALING @ rpa / 1000,
        hsp=points @ SCALING / 1000,
        coord_frame="head",
    )
    info = mne.create_info(["EEG001"], 100, "eeg")
    raw = mne.io.RawArray(np.zeros((1, 100)), info)
    raw.set_montage(montage, on_missing="ignore")
    file = tmp_path / "sub_preproc-raw.fif"
    raw.save(file)
    return str(file)


def _add_warp(surfaces_dir):
    """Save a smooth displacement field (mm) as the nonlinear registration."""
    std = nib.load(files.mask.file("MNI152_T1_2mm_brain.nii.gz"))
    x, y, z = np.meshgrid(*[np.linspace(0, np.pi, n) for n in std.shape], indexing="ij")
    field = np.stack([6 * np.sin(y), 5 * np.sin(z), 4 * np.sin(x)], axis=-1)
    file = SurfaceFilenames(str(surfaces_dir)).mri2mni_warp_file
    nib.save(nib.Nifti1Image(field.astype(np.float32), std.affine), file)


def test_the_scaling_is_recovered(surfaces_dir, preproc_file, tmp_path):
    outdir = tmp_path / "scaled"
    coreg.scale_surfaces_to_headshape(preproc_file, str(surfaces_dir), str(outdir))
    # The MRI space of the MNI152 surfaces is MNI space
    xform = mne.read_trans(SurfaceFilenames(str(outdir)).mni_mri_t_file)["trans"]
    assert np.allclose(xform[:3, :3], SCALING, atol=0.02)


@pytest.mark.fsl
def test_the_nonlinear_registration_is_scaled(surfaces_dir, preproc_file, tmp_path):
    _add_warp(surfaces_dir)
    original = SurfaceFilenames(str(surfaces_dir))
    coords = forward._mni_to_mri(original, COORDS_MNI)
    assert np.linalg.norm(coords - COORDS_MNI, axis=1).min() > 2  # the warp is used

    # Scaling surfaces that are already scaled composes the two scalings
    source = str(surfaces_dir)
    for name in ["scaled", "scaled_twice"]:
        outdir = str(tmp_path / name)
        coreg.scale_surfaces_to_headshape(preproc_file, source, outdir)
        scaled = SurfaceFilenames(outdir)

        # The scaling, from the MNI to MRI affines
        xforms = [mne.read_trans(s.mni_mri_t_file)["trans"] for s in (scaled, original)]
        scaling = xforms[0] @ np.linalg.inv(xforms[1])
        assert not np.allclose(scaling[:3, :3], np.eye(3), atol=0.02)
        expected = nib.affines.apply_affine(scaling, coords)
        assert np.allclose(forward._mni_to_mri(scaled, COORDS_MNI), expected, atol=1e-2)
        source = outdir


def test_a_previous_nonlinear_registration_is_removed(
    surfaces_dir, preproc_file, tmp_path
):
    outdir = tmp_path / "scaled"
    scaled = SurfaceFilenames(str(outdir))
    outdir.mkdir()
    Path(scaled.mri2mni_warp_file).touch()

    # The MNI152 surfaces only have the affine registration
    coreg.scale_surfaces_to_headshape(preproc_file, str(surfaces_dir), str(outdir))
    assert not Path(scaled.mri2mni_warp_file).exists()
    xform = mne.read_trans(scaled.mni_mri_t_file)["trans"]
    expected = nib.affines.apply_affine(xform, COORDS_MNI)
    assert np.allclose(forward._mni_to_mri(scaled, COORDS_MNI), expected)


def _coregister(preproc_file, surfaces_dir, outdir, **kwargs):
    session = Session(
        outdir=str(outdir),
        id="sub",
        preproc_file=preproc_file,
        surfaces_dir=str(surfaces_dir),
    )
    rhino.extract_fiducials_and_headshape_from_fif(session)
    kwargs = {"use_nose": False, "plot": False, **kwargs}
    coreg.coregister_head_and_mri(session, **kwargs)
    # The size of each axis in the coregistered MRI
    xforms = [
        nib.load(f).affine for f in (session.coreg.mri_file, session.surfaces.mri_file)
    ]
    sizes = np.diag(xforms[0] @ np.linalg.inv(xforms[1]))[:3]

    # MNI points should land where the head is: the headshape is the scaled scalp
    coords = forward._mni_to_scaledmri(session, COORDS_MNI)
    head_mri_t = mne.read_trans(session.coreg.head_scaledmri_t_file)["trans"]
    coords_head = nib.affines.apply_affine(np.linalg.inv(head_mri_t), coords)
    return sizes, coords_head


@pytest.mark.parametrize("option", ["headshape", True])
def test_coregistration_scales_to_the_headshape(
    option, surfaces_dir, preproc_file, tmp_path
):
    sizes, coords = _coregister(
        preproc_file, surfaces_dir, tmp_path / "out", allow_mri_scaling=option
    )
    assert np.allclose(sizes, np.diag(SCALING), atol=0.02)
    assert np.abs(coords - COORDS_MNI @ SCALING).max() < 2  # mm


def test_coregistration_scales_to_the_fiducials(surfaces_dir, preproc_file, tmp_path):
    sizes, _ = _coregister(
        preproc_file, surfaces_dir, tmp_path / "out", allow_mri_scaling="fiducials"
    )
    assert np.allclose(sizes, sizes[0])
    assert 0.95 < sizes[0] < 1.08


def test_true_falls_back_to_the_fiducials(surfaces_dir, preproc_file, tmp_path):
    args = (preproc_file, surfaces_dir, tmp_path / "out")
    expected, _ = _coregister(*args, allow_mri_scaling="fiducials")
    with pytest.warns(UserWarning, match="to the fiducials instead"):
        sizes, _ = _coregister(*args, allow_mri_scaling=True, use_headshape=False)
    assert np.allclose(sizes, expected)

    # A recording with few headshape points
    raw = mne.io.read_raw_fif(preproc_file, preload=True)
    pos = raw.get_montage().get_positions()
    montage = mne.channels.make_dig_montage(
        **{k: pos[k] for k in ["nasion", "lpa", "rpa"]},
        hsp=pos["hsp"][:5],
        coord_frame="head",
    )
    raw.set_montage(montage, on_missing="ignore")
    file = str(tmp_path / "few-raw.fif")
    raw.save(file)
    args = (file, surfaces_dir, tmp_path / "few")
    with pytest.warns(UserWarning, match="5 headshape points"):
        sizes, _ = _coregister(*args, allow_mri_scaling=True)
    assert np.allclose(sizes, expected)
    with pytest.raises(ValueError, match="too few"):
        _coregister(*args, allow_mri_scaling="headshape")


def test_the_mri_is_not_scaled_by_default(surfaces_dir, preproc_file, tmp_path):
    sizes, _ = _coregister(preproc_file, surfaces_dir, tmp_path / "out")
    assert np.allclose(sizes, 1)


def test_scaling_errors(surfaces_dir, preproc_file, tmp_path):
    args = (preproc_file, surfaces_dir, tmp_path / "out")
    with pytest.raises(ValueError, match="allow_mri_scaling must be"):
        _coregister(*args, allow_mri_scaling="head")
    with pytest.raises(ValueError, match="needs use_headshape"):
        _coregister(*args, allow_mri_scaling="headshape", use_headshape=False)

    # Surfaces cannot be scaled twice
    outdir = tmp_path / "scaled"
    coreg.scale_surfaces_to_headshape(preproc_file, str(surfaces_dir), str(outdir))
    with pytest.raises(ValueError, match="already been scaled"):
        _coregister(preproc_file, outdir, tmp_path / "out", allow_mri_scaling=True)
    sizes, _ = _coregister(preproc_file, outdir, tmp_path / "out")
    assert np.allclose(sizes, 1)


def test_scaling_needs_enough_headshape_points():
    points = np.zeros((3, 5))
    with pytest.raises(ValueError, match="too few"):
        coreg._fit_scaling_to_headshape(points, np.eye(3), points, np.eye(3))
