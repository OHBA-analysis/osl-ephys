"""Parcel and state time courses are misc channels, which MNE leaves out by
default: the steps pick them by name (osl_ephys.utils.picks)."""

import mne
import numpy as np
import pytest

from osl_ephys.parcellation import parcellation as parc
from osl_ephys.preproc import steps
from osl_ephys.utils.picks import data_channels, data_picks

SFREQ = 250.0
PARCELS = [f"parcel_{i}" for i in range(3)]


def _parcel_raw(record=True, n_parcels=None, channels=True):
    """Three parcels, a response pad (a misc channel of the recording) and a
    stim channel with an event every second."""
    rng = np.random.default_rng(0)
    n = int(20 * SFREQ)
    names = PARCELS + ["MISC001", "STI101"]
    info = mne.create_info(names, SFREQ, ["misc"] * 4 + ["stim"])
    data = rng.standard_normal((5, n)) + 5.0  # an offset the baseline removes
    data[4] = 0
    data[4, np.arange(int(SFREQ), n - int(SFREQ), int(SFREQ))] = 1
    raw = mne.io.RawArray(data, info, verbose=False)
    if record:
        details = {"n_parcels": n_parcels} if n_parcels else {}
        parc.record_parcellation(
            raw.info, "atlas.nii.gz", channels=PARCELS if channels else None, **details
        )
    return raw


def _dataset(raw):
    return {
        "raw": raw,
        "events": mne.find_events(raw, verbose=False),
        "event_id": {"stim": 1},
    }


def test_the_recorded_parcels_are_the_data_not_other_misc_channels():
    raw = _parcel_raw()
    assert data_picks(raw.info) == PARCELS
    assert parc.get_parcellation(raw.info)["parcellation_file"] == "atlas.nii.gz"


def test_records_without_channels_count_the_parcels():
    # As written before the channels were recorded: parcel_<i> names and n_parcels
    assert data_picks(_parcel_raw(n_parcels=3, channels=False).info) == PARCELS


def test_unrecorded_data_by_channel_names():
    assert data_picks(_parcel_raw(record=False).info) == PARCELS
    info = mne.create_info(["a", "b"], SFREQ, "misc")
    assert data_channels(info)[:2] == ("parcels", ["a", "b"])


@pytest.mark.parametrize("channels", [True, False], ids=["record", "older record"])
def test_states_inheriting_the_parcellation_record_are_not_parcels(channels):
    # osl-dynamics copies the description of the parcel data it was given
    parcels = _parcel_raw(n_parcels=52, channels=channels)
    info = mne.create_info(
        [f"alpha_{i}" for i in range(4)] + ["STI101"], SFREQ, ["misc"] * 4 + ["stim"]
    )
    info["description"] = parcels.info["description"]
    assert data_channels(info)[:2] == ("states", [f"alpha_{i}" for i in range(4)])
    assert parc.get_parcellation(info) is None


def test_a_dynamics_record_names_the_states():
    from osl_ephys.pipeline import provenance

    info = mne.create_info(["s0", "s1", "MISC001"], SFREQ, "misc")
    provenance.add_block(
        info,
        {"section": "dynamics", "kind": "state_time_courses", "channels": ["s0", "s1"]},
    )
    assert data_channels(info)[:2] == ("states", ["s0", "s1"])


def test_sensor_data_keeps_the_mne_defaults():
    info = mne.create_info(["MEG0111", "MISC001"], SFREQ, ["mag", "misc"])
    assert data_channels(info) == (None, None, None)
    raw = mne.io.RawArray(
        np.random.default_rng(0).standard_normal((2, 2000)), info, verbose=False
    )
    userargs = {"l_freq": 1.0, "h_freq": None, "verbose": False}
    steps.mne_method({"raw": raw}, userargs, "filter")
    assert "picks" not in userargs


def test_filters_without_picks_filter_the_parcels_only():
    raw = _parcel_raw()
    before = raw.get_data()
    steps.mne_method(
        {"raw": raw}, {"l_freq": 1.0, "h_freq": None, "verbose": False}, "filter"
    )
    steps.notch_filter({"raw": raw}, {"freqs": "50", "verbose": False})
    after = raw.get_data()
    # High-passed: the offset is gone from the parcels, the response pad is untouched
    assert np.abs(after[:3].mean(axis=1)).max() < 0.1
    np.testing.assert_array_equal(after[3:], before[3:])


def test_explicit_picks_are_kept():
    raw = _parcel_raw()
    before = raw.get_data()
    steps.mne_method(
        {"raw": raw},
        {"l_freq": 1.0, "h_freq": None, "picks": ["parcel_0"], "verbose": False},
        "filter",
    )
    np.testing.assert_array_equal(raw.get_data()[1:], before[1:])


def test_epochs_keep_the_parcels_with_their_baseline():
    dataset = steps.epochs(
        _dataset(_parcel_raw()), {"tmin": -0.2, "tmax": 0.3, "verbose": False}
    )
    epochs = dataset["epochs"]
    assert epochs.ch_names == PARCELS
    pre = epochs.get_data()[..., epochs.times <= 0]
    assert np.abs(pre.mean(axis=-1)).max() < 1e-10


def test_epochs_with_picks_given_keep_them():
    dataset = steps.epochs(_dataset(_parcel_raw()), {"picks": "misc", "verbose": False})
    assert dataset["epochs"].ch_names == PARCELS + ["MISC001"]


def test_apply_baseline_corrects_the_parcels():
    dataset = steps.epochs(
        _dataset(_parcel_raw()), {"baseline": None, "verbose": False}
    )
    epochs = dataset["epochs"]
    assert np.abs(epochs.get_data()[..., epochs.times <= 0].mean(axis=-1)).min() > 1
    steps.apply_baseline(dataset, {"baseline": "-0.2 0"})
    assert np.abs(epochs.get_data()[..., epochs.times <= 0].mean(axis=-1)).max() < 1e-10
