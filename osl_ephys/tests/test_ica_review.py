"""Applying hand-labeled ICA components to a run's preprocessed data."""

import mne
import numpy as np
import pytest

from osl_ephys import files
from osl_ephys.preproc.ica import apply_review
from osl_ephys.preproc.ica.files import ica_files, sessions_with_ica


@pytest.fixture
def run(tmp_path):
    """A run with one session, its preprocessed data and a small ICA."""
    raw = mne.io.read_raw_fif(files.test_data.elekta, preload=True, verbose=False)
    raw.pick("mag").filter(1, 40, verbose=False).resample(100, verbose=False)
    ica = mne.preprocessing.ICA(n_components=5, random_state=0, max_iter=200)
    ica.fit(raw, verbose=False)
    preproc = tmp_path / "preproc" / "elekta"
    preproc.mkdir(parents=True)
    raw.save(preproc / "elekta_preproc-raw.fif", verbose=False)
    ica.save(preproc / "elekta_ica.fif", verbose=False)
    return tmp_path, raw, ica


def test_the_gui_route_applies_the_saved_exclusions(run):
    outdir, raw, ica = run
    ica.exclude = [0, 1]
    ica.save(ica_files(outdir, "elekta")[0], overwrite=True, verbose=False)
    assert sessions_with_ica(outdir) == ["elekta"]
    message = apply_review(outdir, "elekta")
    assert message.startswith("ok")
    cleaned = mne.io.read_raw_fif(
        outdir / "preproc" / "elekta" / "elekta_preproc-raw.fif"
    )
    assert not np.allclose(cleaned.get_data(), raw.get_data(), rtol=1e-3, atol=0)
    _check_recorded(outdir, cleaned, [0, 1])


def test_the_browser_route_reads_the_label_file(run):
    outdir, raw, ica = run
    # The review's decisions, kept next to the session's ICA
    review = outdir / "preproc" / "elekta"
    labels = ["bad" if i < 2 else "good" for i in range(ica.n_components_)]
    review.joinpath("elekta_ica-labels.txt").write_text(
        "\n".join(f"IC{i:03d}: {label}" for i, label in enumerate(labels))
    )
    review.joinpath("elekta_bad-segments.txt").write_text("1.0 2.0\n")
    message = apply_review(outdir, "elekta")
    assert message.startswith("ok")
    cleaned = mne.io.read_raw_fif(
        outdir / "preproc" / "elekta" / "elekta_preproc-raw.fif"
    )
    assert not np.allclose(cleaned.get_data(), raw.get_data(), rtol=1e-3, atol=0)
    assert "BAD_manual" in cleaned.annotations.description
    _check_recorded(outdir, cleaned, [0, 1])


def _check_recorded(outdir, cleaned, exclude):
    """The ICA file, the data's record and the QC say what was removed."""
    import json

    from osl_ephys.pipeline import provenance

    saved = mne.preprocessing.read_ica(ica_files(outdir, "elekta")[0], verbose=False)
    assert sorted(saved.exclude) == exclude and saved.labels_["manual"] == exclude
    (entry,) = provenance.read_blocks(cleaned.info, "preproc")[-1:]
    assert entry["config"]["preproc"][0]["apply_manual_ica"]["exclude"] == exclude
    summary = json.loads(
        (outdir / "qc" / "preproc" / "elekta" / "summary.json").read_text()
    )
    assert summary["ica_n_excluded"] == len(exclude)
    # What the preprocessing saved and this does not work out is kept
    assert summary["n_epochs"] == 7


@pytest.fixture(autouse=True)
def _qc(run):
    """The session's QC from its preprocessing, with a number the review
    does not work out."""
    import json

    outdir = run[0]
    qc = outdir / "qc" / "preproc" / "elekta"
    qc.mkdir(parents=True)
    (qc / "summary.json").write_text(json.dumps({"n_epochs": 7, "ica_n_excluded": 0}))


def test_the_review_pages_go_with_the_qc_and_the_labels_with_the_ica(tmp_path):
    outdir = tmp_path / "out"
    from osl_ephys.pipeline import run_batch
    from osl_ephys.preproc.ica.files import review_files, sessions_with_ica

    config = """
preproc:
  - pick: {picks: mag}
  - filter: {l_freq: 1, h_freq: 40}
  - resample: {sfreq: 100}
  - manual_ica: {picks: mag, n_components: 3, zoom_window: 30, prefill_labels: true}
"""
    results = run_batch(
        config, [files.test_data.elekta], outdir, n_workers=1, qc_dir=False
    )
    assert results[0][1] == "ok", results
    id_ = results[0][0]
    assert (outdir / "qc" / "ica_review" / id_ / "single_ic.html").exists()
    labels, bads = review_files(outdir, id_)
    assert labels == outdir / "preproc" / id_ / f"{id_}_ica-labels.txt"
    assert bads == outdir / "preproc" / id_ / f"{id_}_bad-segments.txt"
    assert not (outdir / "qc" / "ica_review" / id_ / "label.txt").exists()
    assert sessions_with_ica(outdir) == [id_]
    assert apply_review(outdir, id_).startswith("ok")


def test_importing_the_package_keeps_the_matplotlib_backend():
    """The ICA GUI chooses its interactive backend when it opens, not on import
    (which broke inline plots in notebooks and headless workers)."""
    import subprocess
    import sys

    code = (
        "import matplotlib; matplotlib.use('Agg'); "
        "import osl_ephys.preproc.ica; from osl_ephys.pipeline import run_batch; "
        "print(matplotlib.get_backend())"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().lower() == "agg"


def test_the_gui_opens_and_a_new_label_replaces_the_old(run):
    """The review window draws with current MNE and NumPy, and labeling a
    component a second time replaces its first label."""
    from types import SimpleNamespace

    from matplotlib.backend_bases import MouseEvent

    from osl_ephys.preproc.ica.gui import plot_ica

    _, raw, ica = run
    fig = plot_ica(ica, raw, show=False, stop=5)
    # Moving the mouse over the window
    move = MouseEvent("motion_notify_event", fig.canvas, 200, 200)
    fig.canvas.callbacks.process(move.name, move)
    # What a click on the component's trace does
    fig.mne.info["bads"].append(ica._ica_names[2])
    for key in ("3", "5"):  # labeled emg, then other
        fig._keypress(SimpleNamespace(key=key, inaxes=None, x=0, y=0))
    fig._close(None)
    assert ica.exclude == [2]
    assert {k: list(v) for k, v in ica.labels_.items() if len(v)} == {
        "other/manual": [2]
    }


def test_the_data_is_found_in_the_output_directory_given(
    run, tmp_path_factory, monkeypatch
):
    """The record keeps output paths as the run gave them (relative to where
    it ran). Reviewed from elsewhere, or as a copy, the run's own data is
    used: not a missing file, nor the original run's."""
    import json

    from osl_ephys.preproc.ica.files import session_files

    outdir, raw, _ = run
    recorded = "first_run/preproc/elekta/elekta_preproc-raw.fif"
    (outdir / "provenance").mkdir()
    (outdir / "provenance" / "elekta.json").write_text(
        json.dumps([{"section": "preproc", "outputs": {"raw": recorded}}])
    )
    own = outdir / "preproc" / "elekta" / "elekta_preproc-raw.fif"
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    monkeypatch.chdir(elsewhere)
    assert session_files(outdir, "elekta")[0] == own
    # A copy whose original is still where the record points
    original = elsewhere / recorded
    original.parent.mkdir(parents=True)
    raw.save(original, verbose=False)
    assert session_files(outdir, "elekta")[0] == own
