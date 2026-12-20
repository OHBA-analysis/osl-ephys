"""An ECG channel that finds too few heartbeats is not used for the ICA."""

import mne
import numpy as np

from osl_ephys.preproc import functions


def _raw(ecg, ch_types):
    """5 minutes at 250 Hz: noise on the other channels, the given ECG."""
    sfreq = 250.0
    rng = np.random.default_rng(0)
    others = [t for t in ch_types if t != "ecg"]
    data = np.vstack([1e-12 * rng.standard_normal((len(others), ecg.size)), ecg])
    names = [f"{t.upper()}{i:03d}" for i, t in enumerate(others)] + ["ECG063"]
    return mne.io.RawArray(data, mne.create_info(names, sfreq, others + ["ecg"]))


def _heartbeat(rate, n=75000, sfreq=250.0):
    """A train of R peaks at the given rate (a minute) on a little noise."""
    rng = np.random.default_rng(1)
    t = np.arange(n) / sfreq
    ecg = 1e-6 * rng.standard_normal(n)
    for beat in np.arange(0.5, t[-1], 60 / rate):
        ecg += 1e-3 * np.exp(-(((t - beat) / 0.01) ** 2))
    return ecg


def test_a_heartbeat_is_kept():
    raw = _raw(_heartbeat(70), ["mag"] * 4 + ["ecg"])
    assert functions._dead_ecg_channels(raw, 30) == []


def _artefacts(n=75000):
    """No heartbeat: large artefacts in the first seconds (as when a lead is
    loose) on noise. The R-peak detection takes its threshold from the first
    3 s, so it then finds only these."""
    ecg = 1e-6 * np.random.default_rng(2).standard_normal(n)
    ecg[[125, 375, 625]] = 1e-2
    return ecg


def test_too_few_heartbeats_is_dead_with_magnetometers():
    raw = _raw(_artefacts(), ["mag"] * 4 + ["ecg"])
    assert functions._dead_ecg_channels(raw, 30) == ["ECG063"]


def test_without_magnetometers_it_is_kept():
    raw = _raw(_artefacts(), ["eeg"] * 4 + ["ecg"])
    assert functions._dead_ecg_channels(raw, 30) == []
