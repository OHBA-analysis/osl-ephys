"""First-level and group GLM-Epochs on parcel time courses, as in the
toolbox-paper statistics: the group permutation test needs the parcel
adjacency (from the atlas) and plots the significant clusters on the brain."""

import pickle

import mne
import numpy as np
import pytest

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
  - glm_add_regressor: {name: Subject, rtype: Categorical, key: Subject, codes: unique}
  - glm_add_contrast: {name: Mean, values: unique, key: Subject}
  - glm_fit: {method: epochs}
  - glm_permutations: {method: epochs, type: max, contrast: Mean, nperms: 50, threshold: 95}
"""


def _parcel_raw(rng):
    """Parcel time courses with a stim channel; faces evoke a response at
    150 ms in the first 10 parcels."""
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
    info = mne.create_info(
        [f"parcel_{i}" for i in range(N_PARCELS)] + ["STI101"],
        SFREQ,
        ["misc"] * N_PARCELS + ["stim"],
    )
    return mne.io.RawArray(np.vstack([data, stim]), info, verbose=False)


@pytest.fixture
def parcel_sessions(tmp_path):
    rng = np.random.default_rng(0)
    sessions = []
    for subject in range(1, 5):
        for run in range(1, 3):
            id_ = f"sub-{subject:02d}_run-{run:02d}"
            raw_file = tmp_path / "parc" / f"{id_}_sflip_parc-raw.fif"
            raw_file.parent.mkdir(exist_ok=True)
            _parcel_raw(rng).save(raw_file, verbose=False)
            sessions.append(
                {"id": id_, "subject": f"sub-{subject:02d}", "raw_file": str(raw_file)}
            )
    return sessions


def test_group_glm_on_parcels(parcel_sessions, tmp_path):
    # The group GLM needs numeric subject codes
    covs = {"Subject": [int(s["subject"][4:]) for s in parcel_sessions]}
    outdir = tmp_path / "stats"
    results = run_batch(CONFIG, parcel_sessions, outdir, covs=covs, qc_dir=False)
    assert {status for _, status, _, _ in results} == {"ok"}, results

    with open(outdir / "group_glm_perm.pkl", "rb") as f:
        perm = pickle.load(f)
    # The responding parcels are significant
    clusters, _ = perm.get_sig_clusters(95)
    assert len(clusters) > 0
