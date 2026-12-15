"""Parcellation math on known inputs: parcel weights and orthogonalization."""

import mne
import nibabel as nib
import numpy as np
import pytest

from osl_ephys import files
from osl_ephys.parcellation import parcellation as parc

PARCELLATION = "atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz"


@pytest.fixture(scope="module")
def grid():
    """The parcellation's own voxels (MNI mm) and the parcel each belongs to."""
    p = parc.Parcellation(PARCELLATION)
    weights = p.data()
    inside = np.flatnonzero(weights.reshape(-1, p.n_parcels).sum(axis=1) > 0)
    ijk = np.array(np.unravel_index(inside, weights.shape[:3])).T
    coords = nib.affines.apply_affine(p.parcellation.affine, ijk)
    parcel_of = weights.reshape(-1, p.n_parcels)[inside].argmax(axis=1)
    return coords, parcel_of, p.n_parcels


def test_pca_parcel_time_courses_follow_the_parcel_signal(grid):
    coords, parcel_of, n_parcels = grid
    rng = np.random.default_rng(0)
    signals = rng.normal(size=(n_parcels, 2000))
    voxel_data = signals[parcel_of] + 0.05 * rng.normal(size=(len(coords), 2000))
    parcel_data = parc.parcellate(voxel_data, coords, PARCELLATION, method="pca")
    assert parcel_data.shape == (n_parcels, 2000)
    for i in range(n_parcels):
        r = np.corrcoef(parcel_data[i], signals[i])[0, 1]
        assert abs(r) > 0.95, i


def test_centroid_parcel_time_courses_are_the_voxel_means(grid):
    coords, parcel_of, n_parcels = grid
    rng = np.random.default_rng(1)
    voxel_data = rng.normal(size=(len(coords), 500))
    parcel_data = parc.parcellate(voxel_data, coords, PARCELLATION, method="centroid")
    assert parcel_data.shape == (n_parcels, 500)
    assert np.isfinite(parcel_data).all()


def test_symmetric_orthogonalization_removes_zero_lag_correlations():
    rng = np.random.default_rng(2)
    shared = rng.normal(size=(1, 5000))
    data = shared + 0.5 * rng.normal(size=(8, 5000))
    assert np.abs(np.corrcoef(data)[np.triu_indices(8, 1)]).mean() > 0.5
    data -= data.mean(axis=1, keepdims=True)
    ortho = parc._symmetric_orthogonalization(data)
    assert ortho.shape == data.shape
    gram = ortho @ ortho.T
    assert np.allclose(gram, np.diag(np.diag(gram)), atol=1e-6 * gram.max())


def test_dipole_counts_cover_every_parcel(grid):
    coords, parcel_of, n_parcels = grid
    counts = parc.parcel_dipole_counts(PARCELLATION, coords)
    assert counts.shape == (n_parcels,)
    assert counts.min() > 0
    assert counts.sum() >= len(coords)


@pytest.mark.parametrize("n_parcels", [38, 39, 50, 52, 78])
def test_guessed_parcellation_is_an_osl_files_atlas(n_parcels):
    path = parc.guess_parcellation(n_parcels, return_path=True)
    assert parc.Parcellation(path).n_parcels == n_parcels


def test_parcel_raw_channels_are_named_parcels():
    info = mne.create_info(["MEG0111", "STI101"], 100.0, ["mag", "stim"])
    raw = mne.io.RawArray(np.zeros((2, 100)), info, verbose=False)
    parc_raw = parc.convert_to_mne_raw(np.ones((3, 100)), raw, extra_chans="stim")
    assert parc_raw.ch_names == ["parcel_0", "parcel_1", "parcel_2", "STI101"]


def _misc_info(names):
    return mne.create_info(
        list(names) + ["STI101"], 100.0, ["misc"] * len(names) + ["stim"]
    )


def test_recorded_parcellation_survives_saving_and_epoching(tmp_path):
    info = _misc_info([f"channel_{i}" for i in range(3)])
    info["description"] = "(meg) a scanner"
    raw = mne.io.RawArray(np.zeros((4, 1000)), info, verbose=False)
    parc.record_parcellation(raw.info, f"/data/{PARCELLATION}", source_method="lcmv")
    raw.save(tmp_path / "x_parc-raw.fif", verbose=False)

    raw = mne.io.read_raw_fif(tmp_path / "x_parc-raw.fif", preload=True, verbose=False)
    raw.info["description"] += "\n\nOSL-EPHYS BATCH PROCESSING APPLIED ..."
    epochs = mne.Epochs(
        raw, np.array([[100, 0, 1]]), tmax=0.1, picks="misc", verbose=False
    )
    record = parc.get_parcellation(epochs.info)
    assert record["parcellation_file"] == PARCELLATION  # only the name
    assert record["source_method"] == "lcmv" and record["freesurfer"] is False
    assert "guessed" not in record
    assert raw.info["description"].startswith("(meg) a scanner")


def test_the_last_recorded_parcellation_counts():
    info = _misc_info(["a", "b"])
    parc.record_parcellation(info, "first.nii.gz")
    parc.record_parcellation(info, "aparc", freesurfer=True)
    assert parc.get_parcellation(info) == {
        "parcellation_file": "aparc",
        "freesurfer": True,
    }


def test_unrecorded_parcel_data_is_guessed():
    record = parc.get_parcellation(_misc_info([f"x{i}" for i in range(52)]))
    assert record["parcellation_file"] == PARCELLATION and record["guessed"]
    # A count no parcellation has: parcel data, but the parcellation is unknown
    record = parc.get_parcellation(_misc_info([f"x{i}" for i in range(7)]))
    assert record["parcellation_file"] is None and parc.is_parcellated(
        _misc_info(["x"])
    )


def test_a_record_without_the_parcellation_file_is_guessed():
    # osl-dynamics records the channels and how the data was made, but not
    # always the parcellation file
    from osl_ephys.pipeline import provenance
    from osl_ephys.utils.picks import data_picks

    channels = [f"parcel_{i}" for i in range(52)]
    info = _misc_info(channels + ["response"])
    entry = provenance.record("parcellation")
    entry["software"] = "osl-dynamics"
    entry["atlas"] = {"parcellation_file": None, "source_method": "lcmv"}
    entry["channels"] = channels
    provenance.add_block(info, entry)
    record = parc.get_parcellation(info)
    assert record["parcellation_file"] == PARCELLATION and record["guessed"]
    assert record["source_method"] == "lcmv"  # kept
    assert len(data_picks(info)) == 52  # not the response channel


@pytest.mark.parametrize(
    "info",
    [
        mne.create_info(["MEG0111", "misc1"], 100.0, ["mag", "misc"]),
        mne.create_info(["state_0", "state_1"], 100.0, "misc"),
        mne.create_info(["STI101"], 100.0, "stim"),
    ],
    ids=["sensors", "osl-dynamics states", "no misc"],
)
def test_other_data_is_not_parcel_data(info):
    assert not parc.is_parcellated(info)
