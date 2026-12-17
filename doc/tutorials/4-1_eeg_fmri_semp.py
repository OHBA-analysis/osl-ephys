"""
Removing MR artifacts from EEG-fMRI with SEMP
=============================================

EEG recorded inside an MRI scanner has artifacts much larger than the brain
signal:

- the **gradient artifact**, from the switching of the scanner's gradients. It
  repeats with every fMRI volume and slice.
- the **pulse artifact**, from movements of the electrodes and blood with each
  heartbeat.

SEMP (Simultaneous EEG-fMRI Preprocessing), which is part of osl-ephys, adds
steps that remove them to the usual preprocessing. In this tutorial we:

1. Download a recording
2. Find the timing of the scanner
3. Clean the recording step by step
4. Compare it with a recording made outside the scanner
5. Run the same steps from a config

1. Downloading a recording
**************************

We use one subject of the `NATVIEW dataset
<https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html>`_, who watched a
flickering checkerboard inside the scanner (``checker``) and outside it
(``checkerout``). This downloads both recordings the first time (about 730 MB):
"""

import json
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from osl_ephys.preproc.semp import psd_plot, temp_plot

url = "https://fcp-indi.s3.amazonaws.com/data/Projects/NATVIEW_EEGFMRI/raw_data/sub-01/ses-01"
data_dir = Path("natview/sub-01/ses-01")


def download(name):
    """Download a file of the session, unless it is already there."""
    path = data_dir / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(f"{url}/{name}", path)
    return path


checker_file = download("eeg/sub-01_ses-01_task-checker_eeg.set")
checkerout_file = download("eeg/sub-01_ses-01_task-checkerout_eeg.set")
bold_file = download("func/sub-01_ses-01_task-checker_bold.json")

raw = mne.io.read_raw_eeglab(checker_file, preload=True)
print(raw)

#%%
# 2. Finding the timing of the scanner
# ************************************
#
# SEMP needs three values, which depend on how your data were acquired:
#
# - ``tr_interval``: the time between two fMRI volumes (TR);
# - ``slice_interval``: the time between two slices;
# - ``tr_event_key``: the annotation in the EEG that marks the start of a volume.
#
# The first two are in the description of the fMRI data. The slices are acquired
# in groups at the same time, so we count the different times. Their spacing is
# not perfectly regular, so we divide the TR by their number:

bold = json.loads(bold_file.read_text())
TR_INTERVAL = bold["RepetitionTime"]
SLICE_INTERVAL = TR_INTERVAL / len(np.unique(bold["SliceTiming"]))
print(f"TR: {TR_INTERVAL} s, slice interval: {SLICE_INTERVAL:.4f} s")

#%%
# For the third, look for the annotation that repeats once per TR:

annotations = pd.DataFrame({"label": raw.annotations.description, "onset": raw.annotations.onset})
print(annotations.groupby("label")["onset"].agg(
    count="size", median_gap=lambda onsets: onsets.diff().median()
))

#%%
# It is ``R128``, every 2.1 s. (Some scanners also have a trigger for the helium
# pump, whose artifact is above 40 Hz. This recording does not.)

TR_EVENT_KEY = ["R128"]

#%%
# 3. Cleaning the recording step by step
# **************************************
#
# We run each step by hand, to look at the data after it. ``run_step`` runs a step
# by the name and options it has in a config. Steps read and change a ``dataset``
# dict, to which we add the timing of the scanner:

from osl_ephys.pipeline.registry import find_function


def run_step(dataset, name, **options):
    print(f"Running {name} {options}")
    dataset.update(find_function(name, "preproc").func(dataset, options))


def new_dataset(raw):
    return {"raw": raw, "events": None, "event_id": None, "epochs": None, "ica": None, "fig": {}}


def plot(dataset, title):
    """Plot the spectrum and the time course of a channel; return the spectrum."""
    spectrum = psd_plot(dataset["raw"], name=title, picks="eeg", fmin=1, fmax=125, dB=True)
    temp_plot(dataset["raw"], channel="Pz", name=f"{title}, Pz")
    plt.show()
    return spectrum


dataset = new_dataset(raw)
dataset["subject"] = "sub-01_ses-01"
dataset["tr_interval"] = TR_INTERVAL
dataset["slice_interval"] = SLICE_INTERVAL
dataset["tr_event_key"] = TR_EVENT_KEY

run_step(dataset, "set_channel_types", ECG="ecg", EOGL="eog", EOGU="eog")
psd_before = plot(dataset, "Before")

#%%
# The sharp peaks are the gradient artifact. The largest are at multiples of the slice
# rate (18 Hz), with smaller ones around them at multiples of the volume rate. In the
# time course it starts when the scanner does, and hides everything else.
#
# The gradient artifact
# ---------------------
#
# The artifact is nearly the same for every volume, and the brain signal is not. So
# the average over volumes is an estimate of the artifact, which we subtract
# (average artifact subtraction, AAS). ``epoch_aas`` averages 30 volumes around each
# one, to follow slow changes.
#
# First we remove the line noise, cut the recording into an epoch per volume, and
# crop the time when the scanner was off. The notch filter must come before
# ``create_TR_epoch``, as ``epoch_aas`` writes the epochs back into the recording.

run_step(dataset, "notch_filter", freqs="60 120")
run_step(dataset, "create_TR_epoch")
run_step(dataset, "crop_TR", preserve_epochs=True)
run_step(dataset, "epoch_aas", epoch_key="tr_ep", overwrite="new", picks="all", window_length=30, fit=False)
plot(dataset, "After AAS")

#%%
# The first and last 15 volumes have no full window around them, so they may be
# cleaned less well. We filter only now, as a filter would have spread the gradient
# artifact in time. We then crop 5 s at each end, and downsample.

run_step(dataset, "filter", l_freq=0.5, h_freq=125, method="iir", iir_params={"order": 5, "ftype": "butter"})
run_step(dataset, "mid_crop", edge=5)
run_step(dataset, "resample", sfreq=250)

#%%
# Bad segments and channels
# -------------------------
#
# These steps are the same as for any recording (see the :doc:`preprocessing
# tutorial <1-1_preprocessing_manual>`):

run_step(dataset, "bad_segments", segment_len=500, picks="eeg", significance_level=0.1, detect_zeros=False)
run_step(dataset, "bad_segments", segment_len=500, picks="eeg", mode="diff", significance_level=0.1, detect_zeros=False)
run_step(dataset, "bad_channels", picks="eeg", significance_level=0.1)
run_step(dataset, "bad_segments", segment_len=2500, picks="eog", detect_zeros=False)
print("Bad channels:", dataset["raw"].info["bads"])

#%%
# The pulse artifact, and what is left of the gradient artifact
# -------------------------------------------------------------
#
# ICA removes the pulse artifact together with the blinks: ``ica_autoreject`` labels
# the components that follow the ECG and the EOG. ``slice_reject`` adds those with
# peaks at the slice rate, which are what is left of the gradient artifact, and
# removes all the labeled components. The ECG threshold is lower than usual (0.1),
# as the ECG is itself noisy in the scanner.

run_step(dataset, "ica_raw", n_components=0.999, picks="eeg", l_freq=1, random_state=42)
run_step(dataset, "ica_autoreject", eogthreshold=0.35, ecgmethod="ctps", ecgthreshold=0.1, apply=False)
print("ECG and EOG components:", dataset["ica"].exclude)
run_step(dataset, "slice_reject")
print("With the slice components:", dataset["ica"].exclude)

#%%
# Finally we interpolate the bad channels and use the average reference:

run_step(dataset, "bad_channels", picks="eeg", significance_level=0.1)
run_step(dataset, "interpolate_bads")
run_step(dataset, "set_eeg_reference", projection=False)
psd_after = plot(dataset, "After")

#%%
# 4. Comparing with a recording outside the scanner
# *************************************************
#
# The cleaning should remove the scanner's peaks and leave a normal EEG spectrum. The
# recording outside the scanner shows what that looks like. We clean it in the same
# way, without the steps for the scanner:

reference = new_dataset(mne.io.read_raw_eeglab(checkerout_file, preload=True))
run_step(reference, "set_channel_types", ECG="ecg", EOGL="eog", EOGU="eog")
run_step(reference, "notch_filter", freqs="60 120")
run_step(reference, "filter", l_freq=0.5, h_freq=125, method="iir", iir_params={"order": 5, "ftype": "butter"})
run_step(reference, "resample", sfreq=250)
run_step(reference, "bad_segments", segment_len=500, picks="eeg", significance_level=0.1, detect_zeros=False)
run_step(reference, "bad_segments", segment_len=500, picks="eeg", mode="diff", significance_level=0.1, detect_zeros=False)
run_step(reference, "bad_channels", picks="eeg", significance_level=0.1)
run_step(reference, "ica_raw", n_components=0.999, picks="eeg", l_freq=1, random_state=42)
run_step(reference, "ica_autoreject", eogthreshold=0.35, ecgmethod="ctps")
run_step(reference, "interpolate_bads")
run_step(reference, "set_eeg_reference", projection=False)
psd_reference = plot(reference, "Outside the scanner")

fig, ax = plt.subplots(figsize=(10, 5))
for spectrum, label in (
    (psd_before, "in the scanner, before"),
    (psd_after, "in the scanner, after"),
    (psd_reference, "outside the scanner"),
):
    ax.plot(spectrum.freqs, 10 * np.log10(spectrum.get_data().mean(axis=0)), label=label)
ax.set(xlabel="Frequency (Hz)", ylabel="Power (dB), mean over channels", xlim=(1, 125))
ax.legend()
plt.show()

#%%
# The gradient artifact is 20 to 60 dB above the EEG before the cleaning. After it, the
# spectrum is close to that outside the scanner, with small peaks left above 50 Hz.
# (The sharp peak at 12 Hz outside the scanner is the response to the flickering
# checkerboard.)
#
# 5. The same steps in a config
# *****************************
#
# To process many recordings we write the steps as a config. An extra function gives
# the steps the timing of the scanner. It also sets a ``tracer``: numbers to follow
# through the pipeline, here the power at the slice rate compared to the beta band.
#
# ``ckpt_report`` plots the data and the tracer at that point in the pipeline, and
# ``summary`` plots the tracer over all of them. Both go to the QC report.

from functools import partial

from osl_ephys.pipeline import run_batch
from osl_ephys.preproc.semp import psd_band_ratio


def initialize(dataset, userargs):
    dataset["tr_interval"] = TR_INTERVAL
    dataset["slice_interval"] = SLICE_INTERVAL
    dataset["tr_event_key"] = TR_EVENT_KEY
    slice_rate = 1 / SLICE_INTERVAL
    dataset["tracer"] = {
        "psd_slice": partial(
            psd_band_ratio, band1=[slice_rate - 1, slice_rate + 1], band2="beta", fn1=np.mean
        ),
    }
    return dataset


config = """
preproc:
  - initialize: {}
  - init_tracer: {}
  - set_channel_types: {ECG: ecg, EOGL: eog, EOGU: eog}
  - notch_filter: {freqs: 60 120}
  - create_TR_epoch: {}
  - crop_TR: {preserve_epochs: true}
  - ckpt_report: {ckpt_name: raw, dB: false}
  - epoch_aas: {epoch_key: tr_ep, overwrite: new, picks: all, window_length: 30, fit: false}
  - ckpt_report: {ckpt_name: after_aas, key_to_print: tr_ep, dB: false}
  - filter: {l_freq: 0.5, h_freq: 125, method: iir, iir_params: {order: 5, ftype: butter}}
  - mid_crop: {edge: 5}
  - resample: {sfreq: 250}
  - bad_segments: {segment_len: 500, picks: eeg, significance_level: 0.1, detect_zeros: false}
  - bad_segments: {segment_len: 500, picks: eeg, mode: diff, significance_level: 0.1, detect_zeros: false}
  - bad_channels: {picks: eeg, significance_level: 0.1}
  - bad_segments: {segment_len: 2500, picks: eog, detect_zeros: false}
  - ica_raw: {n_components: 0.999, picks: eeg, l_freq: 1, random_state: 42}
  - ica_autoreject: {eogthreshold: 0.35, ecgmethod: ctps, ecgthreshold: 0.1, apply: false}
  - slice_reject: {}
  - ckpt_report: {ckpt_name: after_ica, dB: false}
  - bad_channels: {picks: eeg, significance_level: 0.1}
  - interpolate_bads: {}
  - set_eeg_reference: {projection: false}
  - cleanup: {keywords: [noise_]}
  - summary: {}
"""

sessions = [{"id": "sub-01_ses-01", "raw_file": str(checker_file)}]  # add your recordings here
run_batch(config, sessions, "semp", extra_funcs=[initialize], random_seed=42)

#%%
# The cleaned data are in ``semp/preproc``, and the report is
# ``semp/qc/report.html``. (``cleanup`` drops the copies of the removed artifact,
# which would otherwise be saved too.)
#
# To choose the ICA components by hand instead of with ``ica_autoreject`` and
# ``slice_reject``, see the :doc:`next tutorial <4-2_eeg_fmri_ica_review>`.
