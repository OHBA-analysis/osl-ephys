"""Manual ICA review also works for ordinary EEG without MR timing."""

import importlib
import json
import re

import mne
import numpy as np
import pytest


@pytest.mark.parametrize(
    "with_aux, ecg_threshold, mne_version, expected",
    [
        (False, None, "1.12.1", 0.3),
        (False, None, "1.13.2", 0.3),
        (True, None, "1.12.1", 0.3),
        (True, None, "1.13.2", 0.3),
        (True, 0.1, "1.13.2", 0.1),
    ],
)
def test_manual_ica_without_mr_timing_omits_ga_scores(
    tmp_path,
    monkeypatch,
    with_aux,
    ecg_threshold,
    mne_version,
    expected,
):
    monkeypatch.setattr(mne, "__version__", mne_version)
    # Reproduce CI's removed private method even in the older local install.
    monkeypatch.delattr(mne.preprocessing.ICA, "_get_ctps_threshold", raising=False)
    ica_module = importlib.import_module("osl_ephys.preproc.ica.manual.ica")
    rng = np.random.RandomState(7)
    names = ["Fz", "Cz", "Pz", "Oz"] + (["EOGU", "EOGL", "ECG"] if with_aux else [])
    types = ["eeg"] * 4 + (["eog", "eog", "ecg"] if with_aux else [])
    info = mne.create_info(names, 250, types)
    raw = mne.io.RawArray(
        rng.standard_normal((len(names), 5000)) * 1e-6, info, verbose=False
    )
    raw.set_montage("standard_1020")

    # Leave scoring and HTML generation real; skip only expensive SVG renders.
    for name in (
        "_plot_ic_summary",
        "_render_ic_topo",
        "_render_ic_zoom",
        "_render_zoom_clean",
    ):
        monkeypatch.setattr(ica_module, name, lambda *args, **kwargs: None)

    expected_ecg_threshold = expected
    if with_aux:

        def find_bads_eog(self, raw, ch_name, measure, threshold):
            assert ch_name == ["EOGU", "EOGL"]
            assert measure == "correlation"
            assert threshold == 0.35
            return [0], [np.array([-0.915, 0.2]), np.array([0.5585, 0.1])]

        monkeypatch.setattr(mne.preprocessing.ICA, "find_bads_eog", find_bads_eog)

        def find_bads_ecg(self, raw, ch_name, method, threshold):
            assert ch_name == "ECG"
            assert method == "ctps"
            assert threshold == expected_ecg_threshold
            return [0], np.array([threshold, threshold * 0.8])

        monkeypatch.setattr(mne.preprocessing.ICA, "find_bads_ecg", find_bads_ecg)
        monkeypatch.setattr(
            mne.preprocessing,
            "find_ecg_events",
            lambda *a, **k: (np.array([[250, 0, 1]]), 6, 60),
        )

    dataset = {"raw": raw, "subject": "ordinary_eeg"}
    userargs = {
        "outdir": tmp_path,
        "n_components": 2,
        "zoom_window": 30,
    }
    # Exercise the library default as well as the explicit EEG-fMRI override.
    if ecg_threshold is not None:
        userargs["ecg_threshold"] = ecg_threshold
    result = ica_module.manual_ica(dataset, userargs)

    assert result["ica"].n_components_ == 2
    for page_name in ("single_ic.html", "between_ic.html"):
        page = (tmp_path / "ordinary_eeg" / page_name).read_text()
        match = re.search(r"const scores\s*=\s*(\[.*?\]);", page)
        assert match is not None
        scores = json.loads(match.group(1))
        assert len(scores) == 2
        assert all(
            "ga_local" not in score and "ga_flag" not in score for score in scores
        )
        if with_aux:
            assert scores[0]["ecg_thr"] == expected_ecg_threshold
            assert scores[0]["ecg_flag"]
            assert not scores[1]["ecg_flag"]
            assert all(e["thr"] == 0.35 and e["flag"] for e in scores[0]["eog"])
            assert all(not e["flag"] for e in scores[1]["eog"])
            assert "const flags       = [true, false];" in page


@pytest.mark.parametrize("threshold", [-0.1, 3.0, np.nan])
def test_manual_ica_rejects_invalid_correlation_threshold(threshold):
    ica_module = importlib.import_module("osl_ephys.preproc.ica.manual.ica")
    with pytest.raises(ValueError, match="absolute correlation threshold"):
        ica_module.manual_ica({}, {"eog_threshold": threshold})


@pytest.mark.parametrize("threshold", ["auto", -0.1, np.nan])
def test_manual_ica_rejects_invalid_ctps_threshold(threshold):
    ica_module = importlib.import_module("osl_ephys.preproc.ica.manual.ica")
    with pytest.raises(ValueError, match="numeric CTPS threshold"):
        ica_module.manual_ica({}, {"ecg_threshold": threshold})


def _eeg_raw():
    rng = np.random.RandomState(7)
    info = mne.create_info(["Fz", "Cz", "Pz", "Oz"], 250, "eeg")
    raw = mne.io.RawArray(rng.standard_normal((4, 5000)) * 1e-6, info, verbose=False)
    raw.set_montage("standard_1020")
    return raw


def test_manual_ica_reviews_an_existing_ica_with_prefilled_labels(
    tmp_path, monkeypatch
):
    ica_module = importlib.import_module("osl_ephys.preproc.ica.manual.ica")
    for name in (
        "_plot_ic_summary",
        "_render_ic_topo",
        "_render_ic_zoom",
        "_render_zoom_clean",
    ):
        monkeypatch.setattr(ica_module, name, lambda *args, **kwargs: None)
    raw = _eeg_raw()
    ica = mne.preprocessing.ICA(n_components=3, random_state=0)
    ica.fit(raw, verbose=False)
    ica.exclude = [2]
    # A second fit would give a different decomposition: fail if one is attempted
    monkeypatch.setattr(
        mne.preprocessing.ICA, "fit", lambda *a, **k: pytest.fail("refitted")
    )

    userargs = {
        "outdir": tmp_path,
        "fit": False,
        "prefill_labels": True,
        "zoom_window": 30,
    }
    result = ica_module.manual_ica({"raw": raw, "ica": ica, "subject": "s"}, userargs)

    assert result["ica"] is ica
    from osl_ephys.preproc.ica.manual.io import parse_label_txt

    label_file = tmp_path / "s" / "label.txt"
    assert parse_label_txt(label_file, expected_components=3) == ([2], 0, 0, [])
    # A review in progress is not overwritten
    label_file.write_text(label_file.read_text().replace("IC000: good", "IC000: bad"))
    ica_module.manual_ica({"raw": raw, "ica": ica, "subject": "s"}, dict(userargs))
    assert parse_label_txt(label_file, expected_components=3)[0] == [0, 2]


def test_manual_ica_without_fit_needs_an_ica(tmp_path):
    ica_module = importlib.import_module("osl_ephys.preproc.ica.manual.ica")
    with pytest.raises(ValueError, match="no fitted ICA"):
        ica_module.manual_ica(
            {"raw": _eeg_raw(), "subject": "s"}, {"outdir": tmp_path, "fit": False}
        )
