"""
Labeling ICA components in the browser (EEG-fMRI)
=================================================

Automatic detection misses some artifact components and flags some wrong ones. In
EEG-fMRI, where the artifacts are large and varied, it is worth labeling the
components by hand. The ``manual_ica`` step makes a web page per recording with
everything you need to decide. In this tutorial we:

1. Run the preprocessing up to the ICA
2. Label the components in the browser
3. Remove the components labeled bad
4. Finish the preprocessing

It works for any EEG recording: leave out the steps for the scanner. For MEG, the
review window of the :ref:`ICA tutorial <ica-review>` does the same.

1. Running the preprocessing up to the ICA
******************************************

We use the recording and the steps of the :doc:`previous tutorial
<4-1_eeg_fmri_semp>`, which explains them. The recording is downloaded the first
time (about 320 MB).
"""

from pathlib import Path
from urllib.request import urlretrieve

from osl_ephys.pipeline import run_batch

url = "https://fcp-indi.s3.amazonaws.com/data/Projects/NATVIEW_EEGFMRI/raw_data/sub-01/ses-01"
name = "eeg/sub-01_ses-01_task-checker_eeg.set"
checker_file = Path("natview/sub-01/ses-01") / name
if not checker_file.exists():
    checker_file.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(f"{url}/{name}", checker_file)


def initialize(dataset, userargs):
    """The timing of the scanner, from the previous tutorial."""
    dataset["tr_interval"] = 2.1
    dataset["slice_interval"] = 2.1 / 38
    dataset["tr_event_key"] = ["R128"]
    return dataset


config = """
preproc:
  - initialize: {}
  - set_channel_types: {ECG: ecg, EOGL: eog, EOGU: eog}
  - notch_filter: {freqs: 60 120}
  - create_TR_epoch: {}
  - crop_TR: {preserve_epochs: true}
  - epoch_aas: {epoch_key: tr_ep, overwrite: new, picks: all, window_length: 30, fit: false}
  - filter: {l_freq: 0.5, h_freq: 125, method: iir, iir_params: {order: 5, ftype: butter}}
  - mid_crop: {edge: 5}
  - resample: {sfreq: 250}
  - bad_segments: {segment_len: 500, picks: eeg, significance_level: 0.1, detect_zeros: false}
  - bad_segments: {segment_len: 500, picks: eeg, mode: diff, significance_level: 0.1, detect_zeros: false}
  - bad_channels: {picks: eeg, significance_level: 0.1}
  - bad_segments: {segment_len: 2500, picks: eog, detect_zeros: false}
  - manual_ica: {n_components: 0.999, picks: eeg, l_freq: 1.0, seed: 42, ecg_threshold: 0.1, eog_threshold: 0.35}
  - cleanup: {keywords: [noise_]}
"""

sessions = [{"id": "sub-01_ses-01", "raw_file": str(checker_file)}]
run_batch(config, sessions, "semp_manual", extra_funcs=[initialize], random_seed=42)

#%%
# ``manual_ica`` fits the ICA and makes the review pages, but removes nothing.
# Compared with the previous tutorial, it replaces ``ica_raw``, ``ica_autoreject``
# and ``slice_reject``, and the steps after the ICA wait until section 4.
#
# The pages show how well each component matches the ECG, the EOG and the gradient
# artifact, next to the thresholds in the config. We use an ECG threshold of 0.1,
# as the ECG is noisy in the scanner; for other EEG keep the default of 0.3. The
# score of the gradient artifact needs the timing of the scanner, and is left out
# without it.
#
# 2. Labeling the components in the browser
# *****************************************
#
# In a terminal, start the review:
#
# .. code-block:: shell
#
#     osl-ephys ica review semp_manual --browser
#
# Open ``http://localhost:8000/sub-01_ses-01/single_ic.html`` and label every
# component ``good``, ``bad`` or ``unsure``. You can also mark bad periods in the
# recording. This `video
# <https://drive.google.com/file/d/1IxYQBHKlFOTMEGhLchoDoy79Gb7gTN9H/view?usp=sharing>`_
# shows how to use the page, and the :doc:`ICA tutorial <1-3_preprocessing_ica>`
# what the artifacts look like (in MEG; the maps differ in EEG).
#
# The labels are saved next to the ICA as you go, so you can stop and continue later.
#
# 3. Removing the components labeled bad
# **************************************
#
# When every component has a label, stop the review with Ctrl-C and run:
#
# .. code-block:: shell
#
#     osl-ephys ica apply semp_manual sub-01_ses-01
#
# or in Python:

from osl_ephys.preproc.ica import apply_review

print(apply_review("semp_manual", "sub-01_ses-01"))

#%%
# This removes the components labeled bad from the preprocessed data, and annotates
# the bad periods as ``BAD_manual``. A recording in which only some of the components
# have a label is skipped.
#
# 4. Finishing the preprocessing
# ******************************
#
# Interpolating the bad channels and re-referencing come after the ICA. We run them
# as a second stage in the same output directory, which reads the cleaned data:

final_config = """
- preproc:
    name: final
    steps:
      - interpolate_bads: {}
      - set_eeg_reference: {projection: false}
"""
run_batch(final_config, sessions, "semp_manual")

#%%
# The result is in ``semp_manual/final``:

import mne

from osl_ephys.preproc.semp import psd_plot, temp_plot

clean = mne.io.read_raw_fif("semp_manual/final/sub-01_ses-01/sub-01_ses-01_final-raw.fif", preload=True)
psd_plot(clean, name="After the review", picks="eeg", fmin=1, fmax=125, dB=True)
temp_plot(clean, channel="Pz", name="After the review, Pz")
