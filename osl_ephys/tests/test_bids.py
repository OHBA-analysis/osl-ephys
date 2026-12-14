"""Reading the sessions of a BIDS dataset, and writing a BIDS derivatives dataset."""

import sys
from pathlib import Path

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
        path = mne_bids.BIDSPath(
            subject="01", session="meg", task="test", run=run, datatype="meg", root=root
        )
        mne_bids.write_raw_bids(
            raw, path, events=events, event_id=event_id, overwrite=True, verbose=False
        )
    path.update(run="02")
    mne_bids.mark_channels(path, ch_names=["MEG0113"], status="bad", verbose=False)
    anat = root / "sub-01" / "ses-mri" / "anat"
    anat.mkdir(parents=True)
    (anat / "sub-01_ses-mri_T1w.nii.gz").write_bytes(b"")
    (root / "participants.tsv").write_text(
        "participant_id\tage\tsex\nsub-01\t31\tn/a\n"
    )
    return root, event_id


def test_each_recording_is_a_session(dataset):
    from osl_ephys.pipeline.bids import load_bids

    root, _ = dataset
    sessions = load_bids(root)
    assert [s["id"] for s in sessions] == [
        "sub-01_ses-meg_task-test_run-01",
        "sub-01_ses-meg_task-test_run-02",
    ]
    first = sessions[0]
    assert (first["subject"], first["visit"], first["task"], first["run"]) == (
        "sub-01",
        "meg",
        "test",
        "01",
    )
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
    config = (
        "preproc:\n  - find_events: {min_duration: 0.005}\n  - resample: {sfreq: 100}"
    )
    results = run_batch(config, str(root), tmp_path, n_workers=1, qc_dir=False)
    assert {s for _, s, _, _ in results} == {"ok"}, results
    id_ = "sub-01_ses-meg_task-test_run-02"
    raw = mne.io.read_raw_fif(
        tmp_path / "preproc" / id_ / f"{id_}_preproc-raw.fif", verbose=False
    )
    # Read with its sidecar files: the bad channel of channels.tsv
    assert "MEG0113" in raw.info["bads"]


def test_without_mne_bids_the_error_says_how_to_install_it(dataset, monkeypatch):
    from osl_ephys.pipeline.bids import load_bids

    monkeypatch.setitem(sys.modules, "mne_bids", None)
    with pytest.raises(ImportError, match=r"osl-ephys\[bids\]"):
        load_bids(dataset[0])


def test_the_bids_layout_names_files_after_the_session():
    from osl_ephys.pipeline import config as cfg
    from osl_ephys.pipeline.bids import BIDSLayout

    layout = BIDSLayout("/d")
    session = {
        "id": "x",
        "subject": "sub-01",
        "visit": "meg",
        "task": "faces",
        "run": "01",
    }
    stages = {
        s.name: s
        for s in cfg.load_config(
            [
                {"preproc": ["resample"]},
                {
                    "parcellation": [
                        {
                            "parcellate": {
                                "parcellation_file": "atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz",
                                "orthogonalisation": "symmetric",
                            }
                        }
                    ]
                },
                {
                    "group": {
                        "name": "groupstats",
                        "by": "subject",
                        "steps": ["glm_fit"],
                    }
                },
            ]
        )["stages"]
    }
    data = "/d/sub-01/ses-meg/meg/sub-01_ses-meg_task-faces_run-01"
    assert (
        str(layout.preproc_file(session, stages["preproc"]))
        == f"{data}_desc-preproc_meg.fif"
    )
    assert (
        str(layout.parc_file(session, stages["parcellation"]))
        == f"{data}_atlas-Glasser52_desc-lcmvOrth_meg.fif"
    )
    assert str(layout.surfaces_dir(session)) == "/d/sub-01/anat/coreg"
    assert str(layout.freesurfer_dir()) == "/d/sourcedata/freesurfer"
    assert str(layout.coreg_dir(session)) == "/d/sub-01/ses-meg/meg/coreg"
    # A head model shared by the subject's sessions is the subject's
    assert (
        str(layout.coreg_dir({**session, "head_model_id": "sub-01"}))
        == "/d/sub-01/meg/coreg"
    )
    # A group stage by subject writes to the subject's folder; over subjects, to group/
    assert layout.group_outbase(
        stages["groupstats"], "sub-01", ["subject"], ["sub-01"]
    ) == ("/d/sub-01/meg/sub-01_desc-groupstats_{ftype}.{fext}")
    assert layout.group_outbase(stages["groupstats"], "faces", ["task"], ["faces"]) == (
        "/d/group/groupstats/task-faces/{ftype}.{fext}"
    )
    assert str(layout.review_dir()) == "/d/qc/ica_review"


def test_run_batch_writes_a_bids_derivatives_dataset(dataset, tmp_path):
    import json

    from osl_ephys.pipeline import run_batch

    root, _ = dataset
    out = tmp_path / "derivatives" / "osl-ephys"
    config = [
        {"preproc": ["find_events", {"resample": {"sfreq": 100}}]},
        {
            "preproc": {
                "name": "stats",
                "save": ["epochs"],
                "steps": [{"epochs": {"tmin": -0.1, "tmax": 0.2}}],
            }
        },
    ]
    results = run_batch(config, str(root), out, layout="bids", n_workers=1)
    assert {s for _, s, _, _ in results} == {"ok"}, results

    description = json.loads((out / "dataset_description.json").read_text())
    assert description["DatasetType"] == "derivative"
    assert description["GeneratedBy"][0]["Name"] == "osl-ephys"
    assert "age" in (out / "participants.tsv").read_text()
    assert "qc/" in (out / ".bidsignore").read_text()
    assert json.loads((out / "pipeline.json").read_text())["layout"] == "bids"

    base = out / "sub-01" / "ses-meg" / "meg" / "sub-01_ses-meg_task-test_run-02"
    assert Path(f"{base}_desc-preproc_meg.fif").exists()
    sidecar = json.loads(Path(f"{base}_desc-preproc_meg.json").read_text())
    assert sidecar["SamplingFrequency"] == 100
    assert sidecar["Sources"] == [
        "bids:raw:sub-01/ses-meg/meg/sub-01_ses-meg_task-test_run-02_meg.fif"
    ]
    channels = Path(f"{base}_desc-preproc_channels.tsv").read_text().splitlines()
    assert any(
        line.startswith("MEG0113\t") and line.endswith("\tbad") for line in channels
    )
    events = Path(f"{base}_desc-preproc_events.tsv").read_text().splitlines()
    assert events[0].split("\t") == [
        "onset",
        "duration",
        "sample",
        "trial_type",
        "value",
    ]
    assert events[1].split("\t")[3].startswith("cond")
    # The second stage's epochs, described
    assert Path(f"{base}_desc-stats_epo.fif").exists()
    epo = json.loads(Path(f"{base}_desc-stats_epo.json").read_text())
    assert epo["Sources"] == [
        f"bids::sub-01/ses-meg/meg/sub-01_ses-meg_task-test_run-02_desc-preproc_meg.fif"
    ]
    assert (out / "qc" / "report.html").exists()

    # An output directory keeps its layout
    with pytest.raises(ValueError, match="'bids' layout"):
        run_batch(config, str(root), out, layout="stages")


def test_bids_names_must_tell_the_sessions_apart(tmp_path):
    from osl_ephys.pipeline import run_batch

    sessions = [
        {"id": f"r{i}", "subject": "sub-01", "raw_file": str(files.test_data.elekta)}
        for i in (1, 2)
    ]
    with pytest.raises(ValueError, match="same BIDS name"):
        run_batch(
            "preproc:\n  - resample: {sfreq: 100}", sessions, tmp_path, layout="bids"
        )


def test_eeg_picked_from_meg_and_eeg_is_written_as_eeg(dataset, tmp_path):
    from osl_ephys.pipeline import run_batch
    from osl_ephys.pipeline.bids import load_bids

    root, _ = dataset
    sessions = load_bids(root, runs="01")
    out = tmp_path / "derivatives"
    # The recording's EOG and EMG channels stand in for its EEG; the first
    # stage keeps only them, the second reads that data
    config = [
        {
            "preproc": [
                {"set_channel_types": {"EOG061": "eeg", "EMG064": "eeg"}},
                {"pick": {"picks": "eeg"}},
                {"resample": {"sfreq": 100}},
            ]
        },
        {
            "preproc": {
                "name": "stats",
                "steps": [{"filter": {"l_freq": 1, "h_freq": None}}],
            }
        },
    ]
    results = run_batch(config, sessions, out, layout="bids", n_workers=1)
    assert {s for _, s, _, _ in results} == {"ok"}, results
    base = "sub-01_ses-meg_task-test_run-01"
    eeg = out / "sub-01" / "ses-meg" / "eeg"
    for desc in ("preproc", "stats"):
        assert (eeg / f"{base}_desc-{desc}_eeg.fif").exists()
        assert (eeg / f"{base}_desc-{desc}_eeg.json").exists()
        assert (eeg / f"{base}_desc-{desc}_channels.tsv").exists()
    assert not (out / "sub-01" / "ses-meg" / "meg").exists()
    # Without a pick the data keeps its MEG channels and stays meg
    meg_out = tmp_path / "meg"
    run_batch(
        "preproc:\n  - resample: {sfreq: 100}",
        sessions,
        meg_out,
        layout="bids",
        n_workers=1,
    )
    assert (
        meg_out / "sub-01" / "ses-meg" / "meg" / f"{base}_desc-preproc_meg.fif"
    ).exists()


def test_the_data_type_of_a_file_and_of_data():
    from osl_ephys.pipeline.bids import data_datatype, file_datatype

    assert file_datatype("sub-01_task-x_desc-preproc_eeg.fif") == "eeg"
    assert file_datatype("/a/sub-01_task-x_meg.fif") == "meg"
    assert file_datatype("sub-01_preproc-raw.fif") is None
    raw = mne.io.read_raw_fif(files.test_data.elekta, verbose=False)
    assert data_datatype(raw.info) == "meg"
    eeg = raw.copy().set_channel_types({"EOG061": "eeg"}).pick("eeg")
    assert data_datatype(eeg.info) == "eeg"
    assert data_datatype(raw.copy().pick("stim").info) is None


def test_maxfiltered_data_saved_with_the_bids_recording(dataset, tmp_path):
    import json
    import shutil

    from osl_ephys.pipeline import run_batch
    from osl_ephys.pipeline.bids import load_bids

    root = tmp_path / "ds"
    shutil.copytree(dataset[0], root)
    config = "maxfilter:\n  - maxwell_filter: {autobad: false, save_with_raw: true}"
    sessions = load_bids(root, runs="01")
    results = run_batch(config, sessions, tmp_path / "out", n_workers=1, qc_dir=False)
    assert {s for _, s, _, _ in results} == {"ok"}, results
    meg = root / "sub-01" / "ses-meg" / "meg"
    base = "sub-01_ses-meg_task-test_run-01_proc-sss"
    assert (meg / f"{base}_meg.fif").exists()
    sidecar = json.loads((meg / f"{base}_meg.json").read_text())
    assert sidecar["SamplingFrequency"] and sidecar["Sources"]
    assert (meg / f"{base}_channels.tsv").exists()
    # Reading the dataset gives the raw recordings, or with processing the
    # maxfiltered ones
    assert [s["id"] for s in load_bids(root)] == [
        "sub-01_ses-meg_task-test_run-01",
        "sub-01_ses-meg_task-test_run-02",
    ]
    assert [s["id"] for s in load_bids(root, processing="sss")] == [
        "sub-01_ses-meg_task-test_run-01_proc-sss"
    ]
