"""
Preprocessing a dataset in parallel
===================================

Once a config works on one recording, :func:`~osl_ephys.pipeline.run_batch` runs
it on many. Here we run the config of the :doc:`config tutorial
<1-2_preprocessing_config>` on three sessions, and use the report to find the
ones that need a closer look.

1. Running the config on several sessions
*****************************************

The sessions are a list of dicts, each with an ``id`` and a ``raw_file``. We use
run 1 of subjects 1-3 (downloaded the first time, about 900 MB each):
"""

import os
from pprint import pprint

from osl_ephys import datasets
from osl_ephys.pipeline import run_batch

sessions = datasets.wakeman_henson(subjects=[1, 2, 3], runs=1, mri=False)
pprint(sessions)

#%%
# This is the config that the :doc:`config tutorial <1-2_preprocessing_config>`
# saved as ``config.yaml``; the path of that file would work too:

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
  - bad_segments:       {segment_len: 100, picks: mag}
  - bad_segments:       {segment_len: 100, picks: grad}
  - bad_segments:       {segment_len: 500, picks: mag, mode: diff}
  - bad_segments:       {segment_len: 500, picks: grad, mode: diff}
  - bad_segments:       {segment_len: 1000, picks: eog}
  - bad_channels:       {picks: mag}
  - bad_channels:       {picks: grad}
  - ica_raw:            {n_components: 20, picks: meg, l_freq: 1}
  - ica_autoreject:     {apply: false}
"""

#%%
# ``n_workers`` is the number of sessions to process at the same time, each in
# its own process. Use at most half the cores of your computer, and check that
# they fit in its memory; on a shared system, ask your IT support what is
# reasonable.

outdir = os.path.join(os.getcwd(), "preprocessed")

results = run_batch(config, sessions, outdir, n_workers=3, overwrite=True)
pprint(results)

#%%
# ``run_batch`` saves the data to ``outdir`` rather than returning it, as a whole
# dataset would not fit in memory. It returns the status of each session: ``ok``,
# ``partial`` (a step gave a warning) or ``failed``. A failed session does not
# stop the others; ``preprocessed/logs`` has the log of each one, to see what
# went wrong.
#
# The same from a terminal, with the sessions in a CSV file (columns ``id`` and
# ``raw_file``):
#
# .. code-block:: shell
#
#     osl-ephys run config.yaml sessions.csv preprocessed --n-workers 3
#
# 2. The report across sessions
# *****************************
#
# ``run_batch`` makes the QC report, ``preprocessed/qc/report.html``. Its table now
# has a row per session, with the percentage of data marked bad, the number of
# bad channels, the number of ICA components labeled, and so on. With many
# sessions you cannot look at every plot, so let the table choose them:
#
# - click a column's title to sort by it, which brings the unusual sessions to
#   the top;
# - values far from the rest of their column are highlighted;
# - click a row to see the plots of that session.
#
# Here 8-10% of each session is marked bad and there are no bad channels. Most of
# the bad data was found in the EOG: it is blinks. As ICA can remove those, you
# could leave out the ``bad_segments`` step on the EOG and keep more data.
#
# When the report looks right on a few sessions, run the whole dataset. All 16
# subjects with 6 runs each are ``datasets.wakeman_henson(subjects="all",
# runs="all", mri=False)`` (about 85 GB).
