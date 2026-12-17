"""Which channels hold the data.

MNE-Python counts only sensor channels (MEG, EEG, ...) as data. Parcel time courses
and the state or mode time courses of osl-dynamics are stored as ``misc``
channels, which MNE-Python leaves out by default: a filter without ``picks`` leaves
them as they are, and epochs are not baseline-corrected. The steps of
osl-ephys therefore give MNE-Python these channels as ``picks`` (see
:func:`data_picks`).

They are found by name, not by type: a parcel file can also carry misc
channels of the recording (``extra_chans``), e.g. a response pad. The names
are those the data records in ``info["description"]`` (the ``channels`` of
the last parcellation record, or of an osl-dynamics ``dynamics`` record),
else those named like parcels (``parcel_0``) or states (``alpha_0``,
``state_0``, ``mode_0``), else all misc channels.
"""

from __future__ import annotations

import re

import mne

# Data with any of these channel types is sensor data
SENSOR_TYPES = dict(
    meg=True,
    ref_meg=True,
    eeg=True,
    seeg=True,
    ecog=True,
    dbs=True,
    fnirs=True,
    csd=True,
)

_PARCEL_NAME = re.compile(r"parcel_\d+")
# osl-dynamics names its time courses alpha_<i>; older files state/mode
_STATE_NAME = re.compile(r"(alpha|state|mode)_?\d+|.*(state|mode).*")


def data_channels(info):
    """What the misc channels of the data are, and which channels hold it.

    Parameters
    ----------
    info : mne.Info
        Info of the data.

    Returns
    -------
    kind : {'parcels', 'states'} or None
        None for sensor data, or data without misc channels.
    names : list of str or None
        The channels that hold the parcel or state time courses, in the
        order of the data; None for sensor data.
    record : dict or None
        The record that names them (see :mod:`osl_ephys.pipeline.provenance`),
        if any.
    """
    if len(mne.pick_types(info, **SENSOR_TYPES, exclude=[])):
        return None, None, None
    misc = [info["ch_names"][i] for i in mne.pick_types(info, misc=True, exclude=[])]
    if not misc:
        return None, None, None

    # The last record that says which channels hold the data
    for entry in reversed(_channel_records(info)):
        names = _recorded_names(entry, misc)
        if names:
            kind = "states" if entry["section"] == "dynamics" else "parcels"
            return kind, names, entry

    # Without a record that fits, by their names
    states = [ch for ch in misc if _STATE_NAME.fullmatch(ch)]
    if states:
        return "states", states, None
    parcels = [ch for ch in misc if _PARCEL_NAME.fullmatch(ch)]
    return "parcels", parcels or misc, None


def data_picks(info):
    """The channels that hold the data, as ``picks`` for MNE-Python.

    Parameters
    ----------
    info : mne.Info
        Info of the data.

    Returns
    -------
    picks : list of str or None
        The parcel or state channels (see :func:`data_channels`); None for
        sensor data, so that MNE-Python's own default (its data channels) applies.
    """
    return data_channels(info)[1]


def _channel_records(info):
    """The parcellation and osl-dynamics records, oldest first."""
    from osl_ephys.pipeline import provenance

    return [
        entry
        for entry in provenance.read_blocks(info)
        if entry["section"] == "dynamics"
        or (
            entry["section"] == "parcellation"
            and ("atlas" in entry or "parcellation_file" in entry)
        )
    ]


def _recorded_names(entry, misc):
    """The channels of the data that a record names, or [] if it does not fit
    the data (e.g. the parcellation record that state time courses inherit
    from the parcel data they were inferred from)."""
    if entry.get("channels"):
        return [ch for ch in entry["channels"] if ch in misc]
    # Records written before the channels were: by the number of parcels
    details = entry.get("atlas", entry)
    n_parcels = details.get("n_parcels")
    if n_parcels is None:
        if entry["section"] != "parcellation" or all(
            _STATE_NAME.fullmatch(ch) for ch in misc
        ):
            return []
        return misc
    parcels = [ch for ch in misc if _PARCEL_NAME.fullmatch(ch)]
    for names in (parcels, misc):
        if len(names) == n_parcels:
            return names
    return []
