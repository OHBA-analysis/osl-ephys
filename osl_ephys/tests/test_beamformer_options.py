"""Beamformer options that depend on the data: the reduce_rank default and the
rank check."""

import mne
import numpy as np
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


def _rank_deficient_cov(ch_types, rank, seed=0):
    """A covariance of the given rank over 10 channels of each type."""
    rng = np.random.default_rng(seed)
    names = [f"{t.upper()}{i:02d}" for t in ch_types for i in range(10)]
    info = mne.create_info(names, 100.0, [t for t in ch_types for _ in range(10)])
    mixing = rng.standard_normal((len(names), rank))
    return mne.Covariance(mixing @ mixing.T, names, [], [], nfree=1000), info


def test_rank_at_or_below_the_data_rank_is_accepted():
    cov, info = _rank_deficient_cov(["mag"], rank=5)
    assert lcmv._check_data_rank(cov, {"mag": 5}, info) == {"mag": 5}
    assert lcmv._check_data_rank(cov, {"mag": 3}, info) == {"mag": 3}


def test_rank_above_the_data_rank_is_an_error():
    cov, info = _rank_deficient_cov(["mag"], rank=5)
    with pytest.raises(ValueError, match="mag data has rank 5"):
        lcmv._check_data_rank(cov, {"mag": 6}, info)
    # No MaxFilter in info, so rank='info' is the number of channels (10)
    with pytest.raises(ValueError, match="mag data has rank 5"):
        lcmv._check_data_rank(cov, "info", info)


def test_rank_keyed_by_a_channel_type_mne_does_not_use_is_an_error():
    cov, info = _rank_deficient_cov(["mag"], rank=5)
    with pytest.raises(ValueError, match="keys \\['meg'\\]"):
        lcmv._check_data_rank(cov, {"meg": 5}, info)
    # Magnetometers and gradiometers together have a single 'meg' rank
    cov, info = _rank_deficient_cov(["mag", "grad"], rank=5)
    with pytest.raises(ValueError, match="single 'meg' rank"):
        lcmv._check_data_rank(cov, {"mag": 5, "grad": 5}, info)
    assert lcmv._check_data_rank(cov, {"meg": 5}, info) == {"meg": 5}


def test_rank_data_is_the_rank_of_the_data():
    cov, info = _rank_deficient_cov(["mag", "grad"], rank=5)
    assert lcmv._check_data_rank(cov, "data", info) == {"meg": 5}
