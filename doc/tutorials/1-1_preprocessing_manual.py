"""
Preprocessing step by step
==========================

Preprocessing pipelines rarely carry over unchanged from one dataset to
another: the study design, the noise and the participants all differ. So before
automating anything, apply the steps one at a time and look at the data after
each one. Here we do that for one MEG recording, with MNE-Python and osl-ephys:

1. Loading and looking at the data
2. Filtering and downsampling
3. Detecting bad segments and channels
4. Removing heart and eye artifacts with ICA
5. Epoching

The :doc:`next tutorial <1-2_preprocessing_config>` puts the same steps in a
config. See also the `MNE-Python preprocessing tutorials
<https://mne.tools/stable/auto_tutorials/preprocessing/index.html>`_.

1. Loading and looking at the data
**********************************

We use the first run of subject 1 of the `Wakeman & Henson (2015)
<https://doi.org/10.1038/sdata.2015.1>`_ face recognition dataset, from
`OpenNeuro ds000117 <https://openneuro.org/datasets/ds000117>`_. It was
recorded on an Elekta VectorView (102 magnetometers and 204 planar
gradiometers).

The authors have already run MaxFilter on it, which removes noise from outside
the head and corrects for head movement. Elekta/MEGIN recordings need this as
their first step: see "What is MaxFilter and how do I use it?" in the
:doc:`FAQ <../faq>`.

:py:func:`osl_ephys.datasets.wakeman_henson` downloads the recording the first
time (about 900 MB) and returns a dict per recording, with its ``id`` and
``raw_file``. ``mri=False`` leaves out the structural MRI, which is only needed
for source reconstruction.
"""

import os

import matplotlib.pyplot as plt
import mne
import numpy as np

import osl_ephys
from osl_ephys import datasets

outdir = os.path.join(os.getcwd(), "preprocessed")
os.makedirs(outdir, exist_ok=True)

session = datasets.wakeman_henson(subjects=1, runs=1, mri=False)[0]
raw = mne.io.read_raw_fif(session["raw_file"], preload=True)
print(raw.info)

#%%
# MNE-Python holds a continuous recording in a ``Raw`` object. ``raw.info``
# describes the recording, and ``raw.get_data()`` gives the data as an array of
# channels by time points.
#
# This recording stores its EOG and ECG as EEG channels, so we set their types.
# It also has 70 EEG channels, which we leave out:

raw.set_channel_types({"EEG061": "eog", "EEG062": "eog", "EEG063": "ecg"})
raw.pick(["meg", "eog", "ecg", "stim"])
print(raw.get_data().shape)

#%%
# The stimulus channel has a trigger for each picture, with a code for its type
# (a famous, unfamiliar or scrambled face) and whether it is shown for the first
# time, again immediately, or again later. ``min_duration`` ignores triggers
# that are too short to be real:

event_id = {
    "famous/first": 5, "famous/immediate": 6, "famous/last": 7,
    "unfamiliar/first": 13, "unfamiliar/immediate": 14, "unfamiliar/last": 15,
    "scrambled/first": 17, "scrambled/immediate": 18, "scrambled/last": 19,
}
events = mne.find_events(raw, min_duration=0.005)
mne.viz.plot_events(events, raw.info["sfreq"], raw.first_samp, event_id=event_id, on_missing="ignore")

#%%
# Browse the recording: the arrow keys move through time and channels.

raw.plot(n_channels=20)

#%%
# The variance over time and over channels is a quick way to find artifacts. We
# will look at it after each step, so we write a function for it:


def plot_variance(raw):
    """Plot the variance of the good data over time and over the sensors."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for row, (ch_type, unit) in zip(axes, (("grad", "(T/m)²"), ("mag", "T²"))):
        data = raw.get_data(picks=ch_type, reject_by_annotation="NaN")
        row[0].plot(raw.times, np.nanvar(data, axis=0))
        row[0].set(title=f"{ch_type}: over time", xlabel="Time (s)", ylabel=f"Variance {unit}")
        info = raw.copy().pick(ch_type).info
        im, _ = mne.viz.plot_topomap(np.nanvar(data, axis=1), info, axes=row[1], show=False)
        row[1].set_title(f"{ch_type}: over sensors")
        fig.colorbar(im, ax=row[1], label=f"Variance {unit}")
    fig.tight_layout()
    plt.show()


plot_variance(raw)

#%%
# There is a large peak at about 20 s, when the head position coils were
# switched on.
#
# The power spectrum shows other artifacts: line noise at 50 Hz and its
# harmonics, and the head position coils around 300 Hz. The recording was
# sampled at 1100 Hz, so the spectrum goes up to 550 Hz:

raw.compute_psd(picks="meg").plot()
plt.show()

#%%
# 2. Filtering and downsampling
# *****************************
#
# Three filters remove artifacts that are in every recording:
#
# - a **high-pass** filter removes slow drifts;
# - a **low-pass** filter removes high-frequency noise, such as muscle activity;
# - a **notch** filter removes line noise (50 Hz in Europe, 60 Hz in the USA).
#
# The cut-offs depend on your question: keep the frequencies you want to
# analyze. ``raw.filter`` changes the data in place, so we filter a copy to
# compare before and after:

raw_filt = raw.copy().filter(l_freq=0.25, h_freq=100)
raw_filt.notch_filter(freqs=(50, 100), picks="meg")

fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharey="row")
for column, (data, title) in enumerate(((raw, "before"), (raw_filt, "after"))):
    data.compute_psd(picks="meg", fmax=150).plot(axes=axes[:, column], show=False)
    axes[0, column].set_title(f"Gradiometers, {title}")
    axes[1, column].set_title(f"Magnetometers, {title}")
plt.show()

#%%
# The line noise has gone, and the power drops above 100 Hz. The effect of the
# high-pass filter is easier to see in the time course of a channel:

fig, axes = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
for ax, (data, title) in zip(axes, ((raw, "before"), (raw_filt, "after"))):
    ax.plot(data.times, data.get_data(picks=[0])[0])
    ax.set(title=f"{raw.ch_names[0]}, {title}", xlabel="Time (s)")
plt.show()

#%%
# With nothing left above 100 Hz, we can downsample to 250 Hz, which makes
# everything that follows faster. Always downsample *after* the low-pass filter:
# frequencies above half the new sampling rate would otherwise appear as lower
# ones (`aliasing <https://en.wikipedia.org/wiki/Aliasing>`_). Passing the
# events converts them to the new sampling rate.

raw_filt, events = raw_filt.resample(sfreq=250, events=events)
plot_variance(raw_filt)

#%%
# 3. Detecting bad segments and channels
# **************************************
#
# Large artifacts are left, for example from movements and muscle twitches.
# You can mark them by hand, or detect them:
# :py:func:`osl_ephys.preproc.detect_bad_segments` splits the recording into
# segments and looks for outliers in their standard deviation with a
# `generalized ESD test <https://www.jstor.org/stable/1268549>`_. We run it on
# each channel type, as their units differ:

raw_bads = osl_ephys.preproc.detect_bad_segments(raw_filt.copy(), picks="grad")
raw_bads = osl_ephys.preproc.detect_bad_segments(raw_bads, picks="mag")
plot_variance(raw_bads)

#%%
# With the default settings (segments of 1000 samples, significance level 0.05)
# the peak at 20 s has gone, but some shorter ones are left. Shorter segments
# find them:

raw_bads = osl_ephys.preproc.detect_bad_segments(raw_filt.copy(), picks="grad", segment_len=100)
raw_bads = osl_ephys.preproc.detect_bad_segments(raw_bads, picks="mag", segment_len=100)
plot_variance(raw_bads)

#%%
# There is no single right answer: try other settings until the variance looks
# even over time. Besides ``segment_len`` and ``significance_level``, try
# ``mode="diff"`` (outliers in how fast the signal changes) and ``metric``.
#
# Bad channels are detected in the same way. This recording has none, which is
# common in MEG and less so in EEG:

raw_bads = osl_ephys.preproc.detect_bad_channels(raw_bads, picks="grad")
raw_bads = osl_ephys.preproc.detect_bad_channels(raw_bads, picks="mag")
print("Bad channels:", raw_bads.info["bads"])

#%%
# Nothing has been deleted: bad segments are annotations, and bad channels are
# listed in ``raw.info["bads"]``. MNE-Python and osl-ephys functions leave them
# out. The browser shows bad segments in red and bad channels in gray, and you
# can add to them: click a channel, or press ``a`` and drag over a period.

raw_bads.plot(duration=100, n_channels=50)

#%%
# 4. Removing heart and eye artifacts with ICA
# ********************************************
#
# Heartbeats and blinks last the whole recording, so we cannot leave those
# segments out. Independent component analysis (ICA) separates the data into
# components; we find the ones that hold these artifacts and remove them. The
# :doc:`ICA tutorial <1-3_preprocessing_ica>` explains each choice below.
#
# We fit the ICA on a copy high-pass filtered at 1 Hz, as slow drifts make it
# less reliable. ``random_state`` makes the result the same each time. The fit
# takes a minute or two.

ica = mne.preprocessing.ICA(n_components=60, random_state=42)
ica.fit(raw_bads.copy().filter(l_freq=1, h_freq=None))

#%%
# The components that correlate with the ECG and EOG channels are the likely
# artifacts:

ecg_components, _ = ica.find_bads_ecg(raw_bads, ch_name="EEG063", method="correlation")
eog_components, _ = ica.find_bads_eog(raw_bads, ch_name=["EEG061", "EEG062"])
print("Heart:", ecg_components)
print("Eyes:", eog_components)

#%%
# In MEG, expect 1-3 components for the heart and 1-2 for the eyes. The
# detection can miss components or flag wrong ones, so always check them by eye:

ica.exclude = sorted(set(ecg_components + eog_components))
ica.plot_properties(raw_bads, picks=ica.exclude)

#%%
# To change the selection, edit ``ica.exclude``, or click the components in
# osl-ephys's ICA window (from a Python session, not a notebook):
#
# .. code-block:: python
#
#     from osl_ephys.preproc.ica import plot_ica
#     plot_ica(ica, raw_bads)
#
# ``ica.apply`` then removes the components from the data:

clean = ica.apply(raw_bads.copy())

ica.save(os.path.join(outdir, "sub-01_run-01_ica.fif"), overwrite=True)
clean.save(os.path.join(outdir, "sub-01_run-01_preproc-raw.fif"), overwrite=True)

#%%
# 5. Epoching
# ***********
#
# Finally, we cut the clean data into epochs, from 0.5 s before to 1.5 s after
# each picture. Epochs that overlap a bad segment are dropped:

epochs = mne.Epochs(clean, events, tmin=-0.5, tmax=1.5, event_id=event_id, preload=True)
print(epochs)

#%%
# We also drop the epochs in which a channel's peak-to-peak amplitude is too
# large: an artifact we missed, or a large eye movement in the EOG.

epochs.drop_bad({"eog": 6e-4, "mag": 4e-11, "grad": 4e-10})  # in V, T and T/m
epochs.save(os.path.join(outdir, "sub-01_run-01_epo.fif"), overwrite=True)

#%%
# The names of the events select epochs: ``epochs["famous/first"]``, or all the
# famous faces with ``epochs["famous"]``. Their average is the evoked response:

epochs["famous"].average(picks="meg").plot()

#%%
# These steps are a starting point. Your data may need others, such as
# interpolating bad channels in EEG, so keep looking at it. The :doc:`next
# tutorial <1-2_preprocessing_config>` writes these steps as a config and runs
# them with one function.
