"""First-level and group GLM-Epochs on parcel time courses, as in the
toolbox-paper statistics: the group permutation test needs the parcel
adjacency (from the atlas) and plots the significant clusters on the brain."""

import pickle

import glmtools
import mne
import numpy as np
import pytest

from osl_ephys.parcellation import parcellation
from osl_ephys.pipeline import run_batch

# The permutations flip the signs of the subjects at random, with no seed to set.
# With 8 subjects, 1 in 128 gives the real result back, and now and then enough of
# them for nothing to be significant; with 16 it is 1 in 32768.
N_SUBJECTS = 16
N_PARCELS = 52
SFREQ = 100.0

CONFIG = """
meta:
  event_codes: {face: 1, scrambled: 2}
preproc:
  - find_events: {min_duration: 0.005}
  - epochs: {picks: misc, tmin: -0.1, tmax: 0.3}
  - glm_add_regressor: {name: face, rtype: Categorical, codes: 1}
  - glm_add_regressor: {name: scrambled, rtype: Categorical, codes: 2}
  - glm_add_contrast: {name: Face-Scrambled, values: {face: 1, scrambled: -1}}
  - glm_fit: {method: epochs}
group:
  missing: skip
  steps:
    - glm_add_regressor: {name: Subject, rtype: Categorical, key: subject, codes: unique}
    - glm_add_contrast: {name: Mean, values: unique, key: subject}
    - glm_fit: {method: epochs}
    - glm_permutations: {method: epochs, type: max, contrast: Mean, nperms: 50, threshold: 95}
"""


def _parcel_raw(rng, recorded):
    """Parcel time courses with a stim channel; faces evoke a response at
    150 ms in the first 10 parcels. With ``recorded``, the parcellation is
    recorded as the parcellation step does, and the channel names are not
    the usual ones."""
    n_samples = int(60 * SFREQ)
    data = rng.standard_normal((N_PARCELS, n_samples))
    stim = np.zeros((1, n_samples))
    onsets = np.arange(int(SFREQ), n_samples - int(SFREQ), int(0.5 * SFREQ))
    t = np.arange(int(0.3 * SFREQ)) / SFREQ
    response = 5 * np.exp(-((t - 0.15) ** 2) / (2 * 0.03**2))
    for i, onset in enumerate(onsets):
        code = 1 if i % 2 == 0 else 2
        stim[0, onset : onset + 2] = code
        if code == 1:
            data[:10, onset : onset + len(t)] += response
    name = "channel" if recorded else "parcel"
    info = mne.create_info(
        [f"{name}_{i}" for i in range(N_PARCELS)] + ["STI101"],
        SFREQ,
        ["misc"] * N_PARCELS + ["stim"],
    )
    if recorded:
        parcellation.record_parcellation(
            info, "/atlases/atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz"
        )
    return mne.io.RawArray(np.vstack([data, stim]), info, verbose=False)


@pytest.fixture(params=[True, False], ids=["recorded", "guessed"])
def parcel_sessions(request, tmp_path):
    rng = np.random.default_rng(0)
    sessions = []
    for subject in range(1, 5):
        for run in range(1, 3):
            id_ = f"sub-{subject:02d}_run-{run:02d}"
            raw_file = tmp_path / "parc" / f"{id_}_sflip_parc-raw.fif"
            raw_file.parent.mkdir(exist_ok=True)
            _parcel_raw(rng, request.param).save(raw_file, verbose=False)
            sessions.append(
                {
                    "id": id_,
                    "subject": f"sub-{subject:02d}",
                    "raw_file": str(raw_file),
                    "recorded": request.param,
                }
            )
    return sessions


def test_group_glm_on_parcels(parcel_sessions, tmp_path):
    # The subjects are the covariate, as text; a session whose recording is
    # missing fails and, with missing: skip, is left out of the group GLM,
    # covariate included
    failing = {
        "id": "sub-05_run-01",
        "subject": "sub-05",
        "raw_file": str(tmp_path / "none.fif"),
    }
    outdir = tmp_path / "stats"
    results = run_batch(
        CONFIG, parcel_sessions + [failing], outdir, qc_dir=False, random_seed=0
    )
    status = {id_: s for id_, s, _, _ in results}
    assert status.pop("sub-05_run-01") == "failed"
    assert set(status.values()) == {"ok"}, results

    with open(outdir / "group" / "design_config.pkl", "rb") as f:
        design = pickle.load(f)
    assert [r["name"] for r in design.regressors] == [
        f"Subject_sub-0{i}" for i in range(1, 5)
    ]
    # Each session loads on its own subject's regressor, and only on that
    with open(outdir / "group" / "group_glm.pkl", "rb") as f:
        matrix = pickle.load(f).design.design_matrix
    assert matrix.shape == (8, 4)
    assert (matrix.sum(axis=0) == 2).all() and (matrix.sum(axis=1) == 1).all()

    with open(outdir / "group" / "group_glm_perm.pkl", "rb") as f:
        perm = pickle.load(f)
    # The group t-stats show the planted response: the 10 responding parcels
    # peak at about 150 ms, far above every other parcel. Whether the
    # permutations make it significant is not checked: glmtools draws them
    # from fresh entropy, so that depends on the run
    tstats = glmtools.fit.OLSModel(perm.perms._design, perm.perm_data).get_tstats()
    tstats = np.abs(tstats[perm.gl_con])
    peaks = tstats.max(axis=0)
    assert peaks[:10].min() > 5 * peaks[10:].max()
    peak_times = perm.times[tstats[:, :10].argmax(axis=0)]
    assert np.all((peak_times >= 0.12) & (peak_times <= 0.18))
    # The permutation test ran on the Mean contrast: glmtools does not permute
    # the design for the first of its null values, the observed max-stat
    assert perm.perms.nulls.shape == (50,)
    assert perm.perms.nulls[0] == pytest.approx(tstats.max())
    assert (outdir / "group" / "group_glm_permsig95.png").exists()

    # The recorded parcellation travels from the parcel files into the group GLM
    with open(outdir / "group" / "group_glm.pkl", "rb") as f:
        record = parcellation.get_parcellation(pickle.load(f).info)
    assert (
        record["parcellation_file"]
        == "atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz"
    )
    assert record.get("guessed", False) != parcel_sessions[0]["recorded"]


def test_run_batch_points_covs_users_to_the_session_columns(tmp_path):
    with pytest.raises(TypeError, match="add_covariates"):
        run_batch(CONFIG, [{"id": "a", "raw_file": "x.fif"}], tmp_path, covs={"a": [1]})


def test_the_design_plot_groups_the_regressors_of_one_covariate():
    import matplotlib

    matplotlib.use("Agg")
    from types import SimpleNamespace

    from osl_ephys.glm.design_plot import _groups, plot_design

    names = ["Mean", "Subject_a", "Subject_b", "Subject_c", "Age"]
    assert _groups(names, {"Subject": names[1:4]}) == [
        ("Mean", 0, 1),
        ("Subject (3)", 1, 3),
        ("Age", 4, 1),
    ]
    design = SimpleNamespace(
        design_matrix=np.eye(5),
        regressor_names=names,
        contrasts=np.ones((1, 5)),
        contrast_names=["All"],
    )
    fig = plot_design(design, {"Subject": names[1:4]})
    labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert labels == ["Mean", "Subject (3)", "Age"]


def _face_epochs(rng, effect):
    """Epochs of 4 parcels with two conditions that differ in the first one."""
    events = np.c_[np.arange(40) * 100, np.zeros(40, int), np.tile([1, 2], 20)]
    data = rng.standard_normal((40, 4, 21))
    data[::2, 0, 10:] += effect
    info = mne.create_info([f"parcel_{i}" for i in range(4)], 100.0, "misc")
    return mne.EpochsArray(data, info, events, tmin=-0.1, verbose=False)


def test_glm_epochs_takes_concatenated_epochs(tmp_path):
    """Epochs of several runs fit as one, and as a file they were saved to."""
    from osl_ephys.glm import glm_epochs

    rng = np.random.default_rng(0)
    runs = [_face_epochs(rng, 3) for _ in range(2)]
    epochs = mne.concatenate_epochs(runs, verbose=False)
    epochs.save(tmp_path / "test-epo.fif", verbose=False)
    config = glmtools.design.DesignConfig()
    config.add_regressor(name="A", rtype="Categorical", codes=1)
    config.add_regressor(name="B", rtype="Categorical", codes=2)
    config.add_contrast(name="A-B", values={"A": 1, "B": -1})
    for x in (epochs, tmp_path / "test-epo.fif"):
        cope = glm_epochs(config, x).model.copes[0]
        assert cope.shape == (4, 21)
        assert cope[0, 10:].mean() == pytest.approx(3, abs=0.3)
    with pytest.raises(TypeError, match="MNE epochs"):
        glm_epochs(config, np.zeros(3))


def test_the_group_plot_draws_the_parcels_and_contrast_asked_for(monkeypatch):
    import importlib

    from osl_ephys.glm import glm_epochs, group_glm_epochs

    # osl_ephys.glm.glm_spectrum is the function of that name
    glm_spectrum_module = importlib.import_module("osl_ephys.glm.glm_spectrum")
    rng = np.random.default_rng(0)
    config = glmtools.design.DesignConfig()
    config.add_regressor(name="A", rtype="Categorical", codes=1)
    config.add_regressor(name="B", rtype="Categorical", codes=2)
    config.add_simple_contrasts()
    group = group_glm_epochs([glm_epochs(config, _face_epochs(rng, 3)) for _ in "abc"])
    drawn = []

    def plot_joint_spectrum(xvect, psd, info, title=None, ax=None):
        drawn.append(psd)
        for _ in range(2):
            ax.inset_axes([0, 0, 1, 1])

    monkeypatch.setattr(glm_spectrum_module, "plot_joint_spectrum", plot_joint_spectrum)
    group.plot_joint_contrast(gcontrast=0, fcontrast=1, metric="tstats")
    np.testing.assert_allclose(drawn[0], group.model.tstats[0, 1].T)


def _group_with_a_response(kind):
    """A group GLM of N_SUBJECTS subjects where channel 20 and two of its neighbors
    respond from 0.10 to 0.15 s, and channel 40 negatively later. Returns it
    with the first three channels."""
    from osl_ephys.glm import glm_epochs, group_glm_epochs
    from osl_ephys.utils.simulate import simulate_raw_from_template

    if kind == "parcels":
        info = mne.create_info([f"parcel_{i}" for i in range(N_PARCELS)], 100.0, "misc")
        adjacency = parcellation.spatial_dist_adjacency(
            "atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz", dist=40
        )
    else:
        info = simulate_raw_from_template(100).pick("mag").info
        with info._unlock():
            info["sfreq"] = 100.0
            info["projs"] = []  # they would spread the response to other sensors
        adjacency = mne.channels.find_ch_adjacency(info, "mag")[0].toarray()
    others = [c for c in np.flatnonzero(adjacency[20]) if c not in (20, 40)]
    channels = sorted([20, *(int(c) for c in others[-2:])])

    rng = np.random.default_rng(0)
    config = glmtools.design.DesignConfig()
    config.add_regressor(name="Mean", rtype="Constant")
    config.add_simple_contrasts()
    first_levels = []
    for _ in range(N_SUBJECTS):
        data = rng.standard_normal((20, len(info.ch_names), 41))
        data[:, channels, 20:26] += 6
        data[:, 40, 32:36] -= 6
        events = np.c_[np.arange(20), np.zeros(20, int), np.ones(20, int)]
        epochs = mne.EpochsArray(data, info, events, tmin=-0.1, verbose=False)
        first_levels.append(glm_epochs(config, epochs))
    return group_glm_epochs(first_levels), channels


@pytest.mark.parametrize("kind", ["parcels", "sensors"])
def test_cluster_permutations_find_the_response(kind, monkeypatch):
    """Neighboring channels form one cluster, in a time window and a selection
    of channels too, and the plot shows it at its own times and channels."""
    from osl_ephys.glm import SensorClusterPerm, glm_base

    group, channels = _group_with_a_response(kind)
    names = group.info["ch_names"]
    # A selection that moves the channels to other positions in the data
    picks = [n for i, n in enumerate(names) if i >= 10 or i in channels]
    picked = [names.index(n) for n in picks]
    drawn = {}
    monkeypatch.setattr(
        glm_base,
        "plot_joint_clusters",
        lambda times, obs, clusters, *args, **kwargs: drawn.update(clusters=clusters),
    )
    for window in ({}, {"tmin": 0.05, "tmax": 0.3, "picks": picks}):
        perm = SensorClusterPerm(
            group, 0, nperms=100, cluster_forming_threshold=20, **window
        )
        clusters, _ = perm.get_sig_clusters(95)
        positive = [c for c in clusters if c[0] > 0]
        negative = [c for c in clusters if c[0] < 0]
        assert len(positive) == 1 and len(negative) == 1
        # Relative to the null distribution of the absolute cluster statistic
        assert positive[0][1] > 95 and negative[0][1] > 95

        found = positive[0][2][1]
        found = {picked[c] for c in found} if window else set(found.tolist())
        assert found == set(channels)

        perm.plot_sig_clusters(95)
        times, chans = next(c[2] for c in drawn["clusters"] if c[0] > 0)
        assert set(chans.tolist()) == set(channels)
        assert group.times[times].min() == pytest.approx(0.10)
        assert group.times[times].max() == pytest.approx(0.15)


def test_cluster_permutations_of_a_spectrum_in_a_frequency_range(monkeypatch):
    import importlib
    from types import SimpleNamespace

    from osl_ephys.glm import ClusterPermuteGLMSpectrum, group_glm_spectrum_from_array

    # osl_ephys.glm.glm_spectrum is the function of that name
    module = importlib.import_module("osl_ephys.glm.glm_spectrum")
    info = mne.create_info([f"parcel_{i}" for i in range(N_PARCELS)], 100.0, "misc")
    freqs = np.arange(1.0, 41.0)
    data = np.random.default_rng(0).standard_normal(
        (N_SUBJECTS, 1, N_PARCELS, len(freqs))
    )
    data[:, 0, 20, 9:13] += 100
    group = group_glm_spectrum_from_array(
        data, spectrum_config=SimpleNamespace(freqvals=freqs), info=info
    )
    perm = ClusterPermuteGLMSpectrum(
        group, 0, nperms=100, cluster_forming_threshold=20, fmin=5, fmax=30
    )
    drawn = []
    monkeypatch.setattr(
        module,
        "plot_joint_spectrum_clusters",
        lambda f, obs, clusters, *args, **kwargs: drawn.extend(clusters),
    )
    perm.plot_sig_clusters(95)
    assert len(drawn) == 1
    rows, channels = drawn[0][2]
    assert set(channels.tolist()) == {20}
    np.testing.assert_array_equal(np.unique(freqs[rows]), [10, 11, 12, 13])
