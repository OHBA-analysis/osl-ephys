"""run_chain and run_batch on the test recordings."""

import csv

import mne
import numpy as np
import pytest

from osl_ephys import files
from osl_ephys.pipeline import run_batch, run_chain

CONFIG = """
preproc:
  - filter: {l_freq: 1, h_freq: 40}
  - resample: {sfreq: 100}
  - bad_segments: {segment_len: 100, picks: mag}
"""


@pytest.fixture(scope="module")
def sessions():
    return [
        {"id": "elekta", "subject": "sub-01", "raw_file": files.test_data.elekta},
        {"id": "ctf", "subject": "sub-02", "raw_file": files.test_data.ctf},
        {"id": "missing", "subject": "sub-03", "raw_file": "/nowhere/missing-raw.fif"},
    ]


def test_run_chain_in_memory(sessions):
    dataset = run_chain(CONFIG, sessions[0])
    assert isinstance(dataset["raw"], mne.io.BaseRaw)
    assert dataset["raw"].info["sfreq"] == 100
    assert "bad_segment" in " ".join(dataset["raw"].annotations.description)
    assert dataset["session"]["id"] == "elekta"


def test_run_batch_writes_outputs_and_isolates_failures(sessions, tmp_path):
    results = run_batch(CONFIG, sessions, tmp_path, n_workers=2, qc_dir=False)

    status = {id_: s for id_, s, _, _ in results}
    assert status == {"elekta": "ok", "ctf": "ok", "missing": "failed"}

    for id_ in ("elekta", "ctf"):
        out = tmp_path / "preproc" / id_ / f"{id_}_preproc-raw.fif"
        assert out.exists(), out
        assert mne.io.read_raw_fif(out, verbose=False).info["sfreq"] == 100
        assert (tmp_path / "logs" / "preproc" / f"{id_}.log").exists()
    # Only results are written, not the runner's own entries of the dataset
    written = {f.name for f in (tmp_path / "preproc").glob("*/*")}
    assert not any(
        f.endswith(("_session.pkl", "_paths.pkl", "_covs.pkl")) for f in written
    ), written
    assert (tmp_path / "logs" / "preproc" / "missing.log.err").exists()
    with open(tmp_path / "logs" / "preproc" / "summary.csv") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    assert rows["missing"]["status"] == "failed"

    # A second run skips the sessions whose output exists
    results = run_batch(CONFIG, sessions[:2], tmp_path, n_workers=1, qc_dir=False)
    assert all(s == "ok" for _, s, _, _ in results)
    assert (
        "Skipping preprocessing"
        in (tmp_path / "logs" / "preproc" / "elekta.log").read_text()
    )
    # The record says where the stage's logs are, for the report
    import json

    (entry,) = json.loads((tmp_path / "pipeline.json").read_text())["stages"]
    assert entry["logs"] == "logs/preproc"


def test_run_batch_with_the_report(sessions, tmp_path):
    results = run_batch(CONFIG, sessions[:1], tmp_path, n_workers=1)
    assert results[0][1] == "ok"
    assert (tmp_path / "qc" / "report.html").exists()
    assert (tmp_path / "qc" / "preproc" / "elekta" / "summary.json").exists()
    assert (tmp_path / "qc" / "preproc" / "elekta" / "psd.webp").exists()


def test_run_batch_with_only_group_steps(tmp_path):
    # Parcel time courses made by an earlier run, given in the sessions
    ids = ["sub-01_run-01", "sub-01_run-02", "sub-02_run-01"]
    sessions = _parcel_files(tmp_path, ids, np.random.default_rng(0))

    # The summary of an earlier run in the same log directory
    (tmp_path / "logs").mkdir()
    summary = tmp_path / "logs" / "summary.csv"
    summary.write_text("id,status,seconds,message\nsub-01_run-01,ok,1.0,\n")

    config = "group:\n  - sign_flip: {n_embeddings: 3}"
    results = run_batch(config, sessions, tmp_path, qc_dir=False)

    assert results == []
    from osl_ephys.pipeline import provenance

    for id_ in ids:
        # Next to the original
        flipped = tmp_path / "parcellation" / id_ / f"{id_}_desc-sflip_parc-raw.fif"
        (entry,) = provenance.read_blocks(
            mne.io.read_info(flipped, verbose=False), "group"
        )
        assert entry["config"] == {"group": [{"sign_flip": {"n_embeddings": 3}}]}
        assert entry["sign_flip"]["template"] in ids
        assert {"correlation_before", "correlation_after"} <= set(entry["sign_flip"])
    assert not list((tmp_path / "logs").glob("*.log*"))
    assert summary.read_text() == "id,status,seconds,message\nsub-01_run-01,ok,1.0,\n"


@pytest.mark.parametrize(
    "config, sessions, expected",
    [
        (CONFIG, [{"id": "a", "raw_file": "x.fif"}], []),
        (
            "parcellation:\n  - parcellate: {parcellation_file: x.nii.gz}",
            [{"id": "a", "smri_file": "t1.nii.gz"}],
            ["mask", "parcellation"],
        ),
        (
            "coreg:\n  - coregister: {}",
            [{"id": "a", "smri_file": "t1.nii.gz"}, {"id": "b"}],
            ["surface/mni152"],
        ),
    ],
    ids=["preproc", "parcellation", "coreg without an MRI"],
)
def test_the_data_a_config_needs_is_fetched_up_front(
    config, sessions, expected, monkeypatch
):
    from osl_ephys.files import _fetch
    from osl_ephys.pipeline import batch, config as cfg

    fetched = []
    monkeypatch.setattr(_fetch, "fetch_directory", fetched.append)
    batch._fetch_data(cfg.load_config(config), sessions)
    assert fetched == expected


def test_a_failed_download_stops_the_run_before_the_sessions(
    sessions, tmp_path, monkeypatch
):
    from osl_ephys.files import _fetch

    def offline(subdirectory):
        raise _fetch.DownloadError("no network")

    monkeypatch.setattr(_fetch, "fetch_directory", offline)
    config = "source_recon:\n  - forward_model: {model: Single Layer}"
    with pytest.raises(_fetch.DownloadError):
        run_batch(config, sessions[:1], tmp_path, qc_dir=False)
    assert not (tmp_path / "logs").exists()


def _parcel_files(directory, ids, rng):
    """Parcel time courses where a parcellation stage writes them, and the
    sessions that give them as their data."""
    info = mne.create_info([f"parcel_{i}" for i in range(5)], 100.0, "misc")
    sessions = []
    for id_ in ids:
        path = directory / "parcellation" / id_ / f"{id_}_parc-raw.fif"
        path.parent.mkdir(parents=True)
        raw = mne.io.RawArray(rng.standard_normal((5, 1000)), info, verbose=False)
        raw.save(path, verbose=False)
        sessions.append({"id": id_, "raw_file": str(path)})
    return sessions


def test_a_group_stage_with_a_missing_session_stops_by_default(tmp_path):
    from osl_ephys.pipeline.batch import MissingInputs

    sessions = _parcel_files(tmp_path, ["s1", "s2"], np.random.default_rng(0))
    config = "group:\n  - sign_flip: {n_embeddings: 3}"
    with pytest.raises(
        MissingInputs, match=r"1 of its 3 sessions .*\(failed\).*missing: skip"
    ):
        run_batch(config, sessions + [{"id": "failed"}], tmp_path, qc_dir=False)


def test_missing_skip_leaves_out_and_names_sessions_without_parcels(tmp_path, capfd):
    import json

    ids = ["s1", "s2", "s3"]
    sessions = _parcel_files(tmp_path, ids, np.random.default_rng(0))
    config = [
        {"group": {"missing": "skip", "steps": [{"sign_flip": {"n_embeddings": 3}}]}}
    ]
    run_batch(config, sessions + [{"id": "failed"}], tmp_path, qc_dir=tmp_path / "qc")
    assert (
        "leaves out 1 of its 4 sessions, which failed before or lack its inputs: failed"
        in "".join(capfd.readouterr())
    )
    summary = json.loads(
        (tmp_path / "qc" / "group" / "sign_flip" / "summary.json").read_text()
    )
    assert summary["missing"] == ["failed"]
    assert all(
        (tmp_path / "parcellation" / i / f"{i}_desc-sflip_parc-raw.fif").exists()
        for i in ids
    )
    report = (tmp_path / "qc" / "report.html").read_text()
    assert (
        "group/sign_flip/sign_flip.webp" in report and "Match after flipping" in report
    )


def test_sign_flip_needs_two_sessions_with_parcels(tmp_path):
    sessions = _parcel_files(tmp_path, ["s1"], np.random.default_rng(0))
    config = [
        {"group": {"missing": "skip", "steps": [{"sign_flip": {"n_embeddings": 3}}]}}
    ]
    with pytest.raises(ValueError, match="at least two sessions; 1 found"):
        run_batch(config, sessions + [{"id": "s2"}], tmp_path, qc_dir=False)


def plot_group_mean(dataset, userargs):
    """A custom group step that makes a figure."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    dataset["fig"]["group_mean"] = fig
    return dataset


def test_group_figures_are_saved_and_shown_in_the_group_view(tmp_path):
    import json
    import re

    config = "group:\n  - plot_group_mean: {}"
    run_batch(
        config, [{"id": "s1"}, {"id": "s2"}], tmp_path, extra_funcs=[plot_group_mean]
    )
    assert (tmp_path / "group" / "group_mean.png").exists()
    # In the QC directory under the step that made it, a tab of the group view
    assert (tmp_path / "qc" / "group" / "plot_group_mean" / "group_mean.webp").exists()
    page = (tmp_path / "qc" / "report.html").read_text()
    data = json.loads(re.search(r"const DATA = (\{.*?\});", page).group(1))
    (stage,) = data["stages"]
    assert stage["name"] == "group" and stage["lane"] == "all"
    # The custom step's code is kept with the record, and shown
    (entry,) = json.loads((tmp_path / "pipeline.json").read_text())["stages"]
    assert "def plot_group_mean" in entry["code"]["plot_group_mean"]
    (step,) = stage["steps"]
    assert step["custom"] and "def plot_group_mean" in step["code"]
    assert [p["path"] for p in stage["results"]] == [
        "group/plot_group_mean/group_mean.webp"
    ]


def plot_in_source_recon(dataset, userargs):
    """A custom source_recon step that makes a figure."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1], [1, 0])
    dataset["fig"]["leadfield_check"] = fig
    return dataset


def test_figures_of_the_source_recon_sections_are_saved_and_shown(tmp_path):
    import json
    import re

    config = "source_recon:\n  - plot_in_source_recon: {}"
    sessions = [
        {"id": "s1", "smri_file": "t1.nii.gz"},
        {"id": "s2", "smri_file": "t1.nii.gz"},
    ]
    results = run_batch(config, sessions, tmp_path, extra_funcs=[plot_in_source_recon])
    assert {s for _, s, _, _ in results} == {"ok"}, results
    for id_ in ("s1", "s2"):
        assert (
            tmp_path / "source_recon" / id_ / "source_recon_leadfield_check.png"
        ).exists()
        assert (
            tmp_path / "qc" / "custom" / id_ / "source_recon_leadfield_check.webp"
        ).exists()
    page = (tmp_path / "qc" / "report.html").read_text()
    data = json.loads(re.search(r"const DATA = (\{.*?\});", page).group(1))
    (stage,) = data["stages"]
    assert stage["name"] == "source_recon"
    custom = next(t for t in stage["tabs"] if t["name"] == "Custom")
    assert [p["path"] for p in custom["plots"]] == [
        "custom/{id}/source_recon_leadfield_check.webp"
    ]
