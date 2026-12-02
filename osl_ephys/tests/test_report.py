"""The QC plots and the report on the test recordings."""

import json

import mne
import numpy as np
import pytest

from osl_ephys import files
from osl_ephys.report import generate_report
from osl_ephys.preproc.qc import save_qc_plots, gen_report_from_fif


@pytest.fixture(scope="module")
def raw():
    raw = mne.io.read_raw_fif(files.test_data.elekta, preload=True, verbose=False)
    raw.filter(1, 40, verbose=False).resample(100, verbose=False)
    raw.info["bads"] = [raw.ch_names[0]]
    raw.set_annotations(mne.Annotations([1.0], [0.5], ["bad_segment_mag"]))
    return raw


def test_save_qc_plots_and_report(raw, tmp_path):
    summary = save_qc_plots(tmp_path, "elekta", raw)
    qc = tmp_path / "preproc" / "elekta"
    assert json.loads((qc / "summary.json").read_text()) == summary
    assert summary["n_bad_channels"] == 1
    assert summary["bad_percent_mag"] > 0
    for name in ["psd", "sum_square", "channel_stds", "sensors", "digitisation"]:
        assert (qc / f"{name}.webp").exists(), name

    path = generate_report(tmp_path, [{"id": "elekta"}])
    report = path.read_text()
    assert "Bad segments (%)" in report and '"elekta"' in report


def test_custom_figures_get_a_tab(raw, tmp_path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1])
    save_qc_plots(tmp_path, "elekta", raw, custom_figures={"line": fig}, plots=["psd"])
    assert (tmp_path / "preproc" / "elekta" / "custom_line.webp").exists()
    report = generate_report(tmp_path, [{"id": "elekta"}]).read_text()
    assert "Custom" in report and "custom_line.webp" in report


def test_epochs_and_manifest_columns(raw, tmp_path):
    events = mne.make_fixed_length_events(raw, duration=2.0)
    events[::2, 2] = 2
    epochs = mne.Epochs(
        raw, events, event_id={"a": 1, "b": 2}, tmin=-0.2, tmax=0.5, preload=True
    )
    summary = save_qc_plots(tmp_path, "elekta", raw, epochs=epochs, plots=["evoked"])
    assert summary["n_epochs"] == len(epochs)
    assert (tmp_path / "preproc" / "elekta" / "evoked.webp").exists()
    report = generate_report(
        tmp_path, [{"id": "elekta", "notes": "moved a lot", "raw_file": "x.fif"}]
    ).read_text()
    assert "Epochs" in report and "notes" in report and "moved a lot" in report
    assert "raw_file" not in report


def test_gen_report_from_fif(raw, tmp_path):
    fif = tmp_path / "elekta_preproc-raw.fif"
    raw.save(fif, verbose=False)
    path = gen_report_from_fif([str(fif)], tmp_path / "qc", plots=["psd"])
    assert path.exists()
    assert (tmp_path / "qc" / "preproc" / "elekta" / "psd.webp").exists()


@pytest.mark.parametrize("n_parcels, drawn", [(52, True), (7, False)], ids=["known atlas", "unknown atlas"])
def test_frequency_bands_of_parcel_data(n_parcels, drawn):
    import matplotlib

    matplotlib.use("Agg")
    from osl_ephys.preproc.qc import plot_frequency_bands

    info = mne.create_info([f"parcel_{i}" for i in range(n_parcels)], 250.0, "misc")
    with info._unlock():
        info["lowpass"] = 45.0
    data = np.random.default_rng(0).standard_normal((n_parcels, 250 * 20))
    fig = plot_frequency_bands(mne.io.RawArray(data, info, verbose=False))
    assert (fig is not None) == drawn


def test_a_run_given_only_ids_finds_the_recorded_subject(tmp_path):
    from osl_ephys.pipeline import provenance
    from osl_ephys.report import _session_row

    provenance.write_record(
        tmp_path / "s1", provenance.record("session", subject="sub-01", head_model_id="s0")
    )
    row = _session_row({"id": "s1"}, tmp_path / "qc", tmp_path, {}, None)
    assert (row["subject"], row["head_model"]) == ("sub-01", "s0")
    assert "section" not in row and "date" not in row
    # What the run was given comes first
    row = _session_row({"id": "s1", "subject": "x"}, tmp_path / "qc", tmp_path, {}, None)
    assert row["subject"] == "x"
    # A session never coregistered is its own subject
    assert _session_row({"id": "s2"}, tmp_path / "qc", tmp_path, {}, None)["subject"] == "s2"


def test_group_plots_are_in_a_tab_per_kind_of_analysis(tmp_path):
    from osl_ephys.report import _group_tabs

    for path in [
        "sign_flip/sign_flip.webp",
        "group/glm_fit/group_glmdesign_summary.webp",
        "group/glm_permutations/group_glm_permsig99.webp",
        "group/my_step/my_plot.webp",
    ]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes(b"")
    assert _group_tabs(tmp_path) == {
        "Sign flipping": ["sign_flip/sign_flip.webp"],
        "Statistics": [
            "group/glm_fit/group_glmdesign_summary.webp",
            "group/glm_permutations/group_glm_permsig99.webp",
        ],
        "my_step": ["group/my_step/my_plot.webp"],
    }
    assert _group_tabs(tmp_path / "empty") == {}
