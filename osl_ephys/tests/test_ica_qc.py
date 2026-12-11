"""The QC of ICA: the rejected components as they were before they were
removed, and why they were rejected."""

import json

import mne
import numpy as np
import pytest

from osl_ephys import files
from osl_ephys.preproc import steps
from osl_ephys.preproc.qc import ica_reasons, save_qc_plots


@pytest.fixture(scope="module")
def cleaned():
    """The test recording after ICA, with the eye and heart components found
    by correlation and removed."""
    raw = mne.io.read_raw_fif(files.test_data.elekta, preload=True, verbose=False)
    raw.filter(1, 40, verbose=False).resample(150, verbose=False)
    dataset = {"raw": raw, "ica": None}
    steps.ica_raw(dataset, {"picks": "meg", "n_components": 20, "random_state": 0})
    steps.ica_autoreject(
        dataset,
        {"ecgmethod": "correlation", "eogmethod": "correlation", "eogthreshold": 0.35},
    )
    return dataset


def test_the_rejected_components_are_kept_from_before_they_were_removed(cleaned):
    raw, ica = cleaned["raw"], cleaned["ica"]
    assert ica.exclude and len(ica.exclude) == len(set(ica.exclude))
    names = [ica._ica_names[c] for c in ica.exclude]
    # In the cleaned data they are zero; the kept time courses are not
    assert np.allclose(ica.get_sources(raw).pick(names).get_data(), 0, atol=1e-6)
    assert (ica.osl_sources.get_data().std(axis=1) > 0.1).all()
    # The scores they were rejected by, per EOG and ECG channel
    assert {"EOG (EOG061)", "EOG (EOG062)", "ECG (ECG063)"} <= set(ica.osl_scores)
    assert len(ica.osl_scores["EOG (EOG061)"]["scores"]) == ica.n_components_


def test_the_qc_says_why_with_the_score(cleaned, tmp_path):
    raw, ica = cleaned["raw"], cleaned["ica"]
    summary = save_qc_plots(
        tmp_path, "elekta", raw, ica=ica, plots=["ica", "ica_scores"]
    )
    first, *_ = summary["ica_rejected"]
    assert first["reasons"][0].startswith(
        ("EOG (correlates with", "ECG (correlates with")
    )
    name, value = first["score"]
    assert name.startswith(("EOG (", "ECG (")) and 0 < abs(value) <= 1
    # Counted under the kind it correlates with most
    assert sum(summary["ica_n_excluded_by_kind"].values()) == len(ica.exclude)
    assert summary["ica_n_excluded_by_kind"].get(name.split(" ")[0])
    for plot in ("ica", "ica_scores"):
        assert (tmp_path / "preproc" / "elekta" / f"{plot}.webp").exists()
    assert json.loads((tmp_path / "preproc" / "elekta" / "summary.json").read_text())[
        "ica_n_excluded"
    ] == len(ica.exclude)


def test_reasons_of_every_kind_of_label():
    class FakeICA:
        _ica_names = [f"ICA{i:03d}" for i in range(4)]
        labels_ = {
            "eog/0/EEG061": [0],
            "eog": [0],  # MNE's EOG detection
            "ecg": [1],  # ECG without a channel
            "manual": [2, 0],  # by hand
            "ICA003": "eye blink",  # icalabel, by component
        }

    ica = FakeICA()
    assert ica_reasons(ica, 0) == ["labelled by hand", "EOG (correlates with EEG061)"]
    assert ica_reasons(ica, 1) == ["ECG"]
    assert ica_reasons(ica, 2) == ["labelled by hand"]
    assert ica_reasons(ica, 3) == ["eye blink (icalabel)"]
