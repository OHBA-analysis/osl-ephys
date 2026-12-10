"""Defaults of the LCMV beamformer that depend on the channel types."""

import pytest

from osl_ephys.source_recon.beamforming import lcmv


@pytest.mark.parametrize(
    "chantypes, expected",
    [
        (["mag"], True),
        (["grad"], True),
        (["mag", "grad"], True),
        (["meg"], True),
        (["eeg"], False),
        (["eeg", "mag", "grad"], False),
    ],
)
def test_reduce_rank_only_by_default_for_meg(chantypes, expected):
    # MEG is nearly blind to the radial orientation, EEG is not.
    assert lcmv._default_reduce_rank(chantypes) is expected
