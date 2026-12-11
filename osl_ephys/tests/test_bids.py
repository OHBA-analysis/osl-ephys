"""Reading the sessions of a BIDS dataset."""

import sys

import mne
import numpy as np
import pytest

from osl_ephys import files

mne_bids = pytest.importorskip("mne_bids")


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """Two runs of sub-01 in a visit called meg, its MRI in a visit called
    mri, participants.tsv, and a bad channel in the second run's
    channels.tsv."""
    root = tmp_path_factory.mktemp("bids") / "ds"
    raw = mne.io.read_raw_fif(files.test_data.elekta, verbose=False)
    events = mne.find_events(raw, verbose=False)
    event_id = {f"cond{c}": int(c) for c in np.unique(events[:, 2])}
    for run in ("01", "02"):
        path = mne_bids.BIDSPath(subject="01", session="meg", task="test", run=run, datatype="meg", root=root)
        mne_bids.write_raw_bids(raw, path, events=events, event_id=event_id, overwrite=True, verbose=False)
    path.update(run="02")
    mne_bids.mark_channels(path, ch_names=["MEG0113"], status="bad", verbose=False)
    anat = root / "sub-01" / "ses-mri" / "anat"
    anat.mkdir(parents=True)
    (anat / "sub-01_ses-mri_T1w.nii.gz").write_bytes(b"")
    (root / "participants.tsv").write_text("participant_id\tage\tsex\nsub-01\t31\tn/a\n")
    return root, event_id


def test_each_recording_is_a_session(dataset):
    from osl_ephys.pipeline.bids import load_bids

    root, _ = dataset
    sessions = load_bids(root)
    assert [s["id"] for s in sessions] == ["sub-01_ses-meg_task-test_run-01", "sub-01_ses-meg_task-test_run-02"]
    first = sessions[0]
    assert (first["subject"], first["visit"], first["task"], first["run"]) == ("sub-01", "meg", "test", "01")
    assert first["raw_file"].endswith("sub-01_ses-meg_task-test_run-01_meg.fif")
    assert first["bids_root"] == str(root)
    # The MRI of another visit of the subject
    assert first["smri_file"].endswith("ses-mri/anat/sub-01_ses-mri_T1w.nii.gz")
    # The columns of participants.tsv, without the missing ones
    assert first["age"] == "31" and "sex" not in first
    # A selection, with or without the keys
    assert [s["run"] for s in load_bids(root, subjects="sub-01", runs="02")] == ["02"]
    with pytest.raises(ValueError, match="No meg recordings"):
        load_bids(root, tasks="rest")


def test_the_event_codes_come_from_the_events_files(dataset):
    from osl_ephys.pipeline.bids import event_codes, load_bids

    root, event_id = dataset
    assert event_codes(load_bids(root)) == event_id


def test_run_batch_takes_the_dataset_folder(dataset, tmp_path):
    from osl_ephys.pipeline import run_batch

    root, _ = dataset
    # No event codes in the config: they come from events.tsv
    config = "preproc:\n  - find_events: {min_duration: 0.005}\n  - resample: {sfreq: 100}"
    results = run_batch(config, str(root), tmp_path, n_workers=1, qc_dir=False)
    assert {s for _, s, _, _ in results} == {"ok"}, results
    id_ = "sub-01_ses-meg_task-test_run-02"
    raw = mne.io.read_raw_fif(tmp_path / "preproc" / id_ / f"{id_}_preproc-raw.fif", verbose=False)
    # Read with its sidecar files: the bad channel of channels.tsv
    assert "MEG0113" in raw.info["bads"]


def test_without_mne_bids_the_error_says_how_to_install_it(dataset, monkeypatch):
    from osl_ephys.pipeline.bids import load_bids

    monkeypatch.setitem(sys.modules, "mne_bids", None)
    with pytest.raises(ImportError, match=r"osl-ephys\[bids\]"):
        load_bids(dataset[0])
