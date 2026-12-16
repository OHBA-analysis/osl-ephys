"""
Preprocessing a dataset in parallel
===================================

In this tutorial we will use the config that we created in the :doc:`config tutorial <1-2_preprocessing_config>` to preprocess several recordings in one call. We will also see how the computations are spread over the cores of your computer.

This tutorial looks as follows:

1. **Batch processing**
2. **The report across sessions**
3. **Parallelization**
4. **Concluding remarks**
"""

#%%
# Batch processing
# ^^^^^^^^^^^^^^^^
# Once we have a preprocessing config that we think is effectively cleaning our data, we will use it on more datasets. Initially, we might want to still limit it to a few datasets, but when we're confident we will want to preprocess all data.
# Rather than running ``run_chain`` for every session separately, we can achieve batch processing with a single call to ``run_batch`` (which runs ``run_chain`` on every session and does some bookkeeping). We will first run ``run_batch`` on run 1 of subjects 1-3. Note that this function never returns the ``dataset`` (this would be too much data to keep in memory). Instead, the data is saved to disk, and the function returns the status of every session (``ok``, ``partial`` when a step warned, or ``failed``).

import os
from pprint import pprint

from osl_ephys import datasets
from osl_ephys.pipeline import run_batch

outdir = os.path.join(os.getcwd(), "preprocessed")

# The sessions: run 1 of subjects 1-3, each a dict with an id and its raw
# file (downloaded the first time, about 900 MB each)
sessions = datasets.wakeman_henson(subjects=[1, 2, 3], runs=1, mri=False)
print('Found {} sessions:'.format(len(sessions)))
pprint(sessions)

#%%
# This is the config we ended with in the :doc:`config tutorial <1-2_preprocessing_config>`, which also saved it as ``config.yaml``. ``run_batch`` takes the config as text, a dict, or the path of a YAML file.

config = """
meta:
  event_codes:
    famous/first: 5
    famous/immediate: 6
    famous/last: 7
    unfamiliar/first: 13
    unfamiliar/immediate: 14
    unfamiliar/last: 15
    scrambled/first: 17
    scrambled/immediate: 18
    scrambled/last: 19
preproc:
  - crop:               {tmin: 30}
  - find_events:        {min_duration: 0.005}
  - set_channel_types:  {EEG061: eog, EEG062: eog, EEG063: ecg}
  - filter:             {l_freq: 0.25, h_freq: 100}
  - notch_filter:       {freqs: 50 100}
  - resample:           {sfreq: 250}
  - bad_segments:       {segment_len: 100, picks: 'mag'}
  - bad_segments:       {segment_len: 100, picks: 'grad'}
  - bad_segments:       {segment_len: 500, picks: 'mag', mode: 'diff'}
  - bad_segments:       {segment_len: 500, picks: 'grad', mode: 'diff'}
  - bad_segments:       {segment_len: 1000, picks: 'eog'}
  - bad_channels:       {picks: 'mag'}
  - bad_channels:       {picks: 'grad'}
  - ica_raw:            {n_components: 20, picks: 'meg', l_freq: 1}
  - ica_autoreject:     {apply: false}
"""

# process subjects 1-3
results = run_batch(config, sessions, outdir, overwrite=True)
pprint(results)

#%% 
# The report across sessions
# ^^^^^^^^^^^^^^^^^^^^^^^^^^
# In the previous tutorial we have already seen the QC report. Now that we've processed multiple sessions, its table has one row per session, with the metrics of each:
#
# - the percentage of the recording marked as a bad segment, overall and per channel type;
# - the number of bad channels;
# - the number of ICA components rejected;
# - the number of EOG and ECG events found, and the head movement when continuous HPI was recorded.
#
# Sorting the table by a metric brings the anomalous sessions to the top, and the "highlighted only" box keeps the rows with a value far from the rest. This is how to direct your attention to specific data when processing large amounts of it. Clicking a row shows that session's plots, the same tabs as before. In this case each session has about 8-10% of its data marked as bad, most of it by the bad segment detection on the EOG, and no bad channels.
#
# Next to the report, ``outdir/logs`` has a log per session and ``summary.csv`` with the status and run time of each.
#
# Based on the report it still seems we have a reasonable preprocessing pipeline. If your dataset is particularly large, you might now want to run the same config on a couple more subjects before you process the entire dataset. Here, we will process the same three recordings again, now in parallel. The whole dataset is 16 subjects with 6 runs each: ``datasets.wakeman_henson(subjects='all', runs='all', mri=False)`` downloads all 96 recordings (about 85 GB).
#
#
# 
# Parallelization
# ^^^^^^^^^^^^^^^
# ``run_batch`` processes ``n_workers`` sessions at the same time, each in its own process. As a rule of thumb, use half the cores of your computer; if you're working on a shared computing system, discuss the appropriate setting with your IT support.
#
# Because the sessions run in separate processes, the script has to be guarded by ``if __name__ == '__main__':``, so that the worker processes do not run it again when they import it:

if __name__ == '__main__':
    n_cores = 4  # we assume you at least have 4 cores, we'll use half of these

    results = run_batch(config, sessions, outdir, n_workers=n_cores // 2, overwrite=True)
    pprint(results)

#%%
# The same run from the terminal, with the sessions in a CSV file (columns ``id`` and ``raw_file``):
#
# ``(osle) > osl-ephys run config.yaml sessions.csv preprocessed --n-workers 2``

#%% 
# Now open the report and see how well the preprocessing went.
# The table shows how much data we're throwing away. Here it is about 8-10% of each session, most of it marked by the bad segment detection on the EOG, i.e. the blinks. Whether that is too rigorous depends on your criteria: ICA can remove the blinks from the data, so you might keep these segments instead.
#
# Concluding remarks
# ^^^^^^^^^^^^^^^^^^
# You have now learned how to preprocess your MEG/EEG data, and that it typically requires some iterations before you find a preprocessing pipeline that works well for your data. This is entirely dependent on your criteria for how clean you need the data to be, taking into account how much data you want to retain, and how much time you have to optimize the pipeline.
# We've also seen that osl-ephys offers functionality on top of MNE-Python. Some of them are the unique and concise ``config`` structure, additional (preprocessing) functions, the QC report, and parallel batch processing. Because both mainly work with ``.fif`` files, they are very well integrated, as you will see in the following tutorials.
