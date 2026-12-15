"""The sensor types of the forward model follow the data unless given."""

import mne
import pytest

from osl_ephys.rhino.forward import _sensor_types


def _info(*types):
    return mne.create_info([f"ch{i}" for i in range(len(types))], 100, list(types))


@pytest.mark.parametrize(
    "types, model, expected",
    [
        (("mag", "grad"), "Single Layer", (True, False)),
        (("mag", "grad"), "Triple Layer", (True, False)),
        (("eeg",), "Single Layer", (False, True)),
        (("eeg",), "Triple Layer", (False, True)),
        (("mag", "eeg"), "Single Layer", (True, False)),
        (("mag", "eeg"), "Triple Layer", (True, True)),
    ],
)
def test_the_sensor_types_follow_the_data(types, model, expected):
    assert _sensor_types(_info(*types), model) == expected


def test_given_sensor_types_are_kept():
    assert _sensor_types(_info("mag", "eeg"), "Single Layer", meg=False, eeg=True) == (
        False,
        True,
    )


def test_data_without_meg_or_eeg_is_an_error():
    with pytest.raises(ValueError, match="no MEG or EEG channels"):
        _sensor_types(_info("eog", "stim"), "Single Layer")
