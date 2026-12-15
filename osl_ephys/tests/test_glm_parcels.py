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
