"""
Preprocessing with a config
===========================

In the :doc:`previous tutorial <1-1_preprocessing_manual>` we ran each
preprocessing step by hand. An osl-ephys *config* lists the same steps in a few
lines of text, which makes a pipeline easy to read, share and run over many
recordings. In this tutorial we:

1. Write the config
2. Run it on one session
3. Check the result in the QC report, and refine the config
4. Review the ICA components
5. Add a step of our own
"""

import os

from osl_ephys import datasets
from osl_ephys.pipeline import run_chain
from osl_ephys.report import generate_report

outdir = os.path.join(os.getcwd(), "preprocessed")
qc_dir = os.path.join(outdir, "qc")

# The recording of the previous tutorial (downloaded the first time, about 900 MB)
session = datasets.wakeman_henson(subjects=1, runs=1, mri=False)[0]

#%%
# 1. The config
# *************
#
# A config is YAML text, or the path of a ``.yaml`` file. ``preproc`` lists the
# steps in the order they run, each with its settings (``{}`` for the defaults).
# ``meta`` gives names to the trigger codes.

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
  - bad_channels:       {picks: mag}
  - bad_channels:       {picks: grad}
  - ica_raw:            {n_components: 20, picks: meg, l_freq: 1}
  - ica_autoreject:     {apply: false}
"""

#%%
# There are two kinds of step:
#
# - **Methods of MNE-Python's** ``Raw``, such as ``filter``, ``resample`` and
#   ``crop``: the settings are the method's arguments.
# - **Steps of osl-ephys**, such as ``bad_segments`` and ``ica_raw``.
#   ``osl_ephys.pipeline.registry.registered("preproc")`` lists them, and
#   ``help(osl_ephys.preproc.steps.ica_raw)`` shows the settings of one.
#
# These are the steps of the previous tutorial, with a few differences. We crop
# the first 30 s, before the head position coils were on, and fit only 20
# components, to save time. ``ica_autoreject`` labels the components that follow
# the ECG and EOG; with ``apply: false`` it does not remove them yet, so that we
# can check them first.
#
# 2. Running it on one session
# ****************************
#
# :func:`~osl_ephys.pipeline.run_chain` runs the config on one session, a dict
# with an ``id`` and a ``raw_file``. It saves the results in ``outdir``, and plots
# for quality control (QC) in ``qc_dir``:

dataset = run_chain(config, session, outdir=outdir, qc_dir=qc_dir, overwrite=True)
print(dataset.keys())

#%%
# It returns a dict with what the steps made, and saves each item in
# ``preprocessed/preproc/sub-01_run-01``:
#
# - ``raw``: the preprocessed data, ``sub-01_run-01_preproc-raw.fif``
# - ``ica``: the ICA and its labels, ``sub-01_run-01_ica.fif``
# - ``events``: the triggers, ``sub-01_run-01_events.npy``
# - ``event_id``: their names, ``sub-01_run-01_event-id.yml``
#
# The log of the run is in ``preprocessed/logs``. Without ``outdir`` nothing is saved.
#
# 3. The QC report
# ****************
#
# :func:`~osl_ephys.report.generate_report` collects the QC plots in a web page:

generate_report(qc_dir, [session], outdir=outdir)

#%%
# Open ``preprocessed/qc/report.html`` in a web browser. A table has a row per
# session (here one), with numbers such as the percentage of data marked bad.
# Below it are tabs with the plots of the selected session:
#
# - **Summary**: the settings, and the events.
# - **Bad segments & channels**: the variance over time, with and without the
#   bad segments, and the bad channels on the sensor layout.
# - **Spectra**: the power spectrum of each channel.
# - **Artifacts**: the ICA components labeled as artifacts, and the EOG and ECG.
#
# Use it to refine the config. In **Bad segments & channels**, for example,
# there are still times with a high variance. We can look for outliers in how
# fast the signal changes (``mode: diff``), and in the EOG, by adding three steps
# before ``bad_channels``:

config = config.replace(
    "  - bad_channels:       {picks: mag}",
    """\
  - bad_segments:       {segment_len: 500, picks: mag, mode: diff}
  - bad_segments:       {segment_len: 500, picks: grad, mode: diff}
  - bad_segments:       {segment_len: 1000, picks: eog}
  - bad_channels:       {picks: mag}""",
)
print(config)

with open("config.yaml", "w") as file:  # we use it again in tutorial 1-4
    file.write(config)

run_chain("config.yaml", session, outdir=outdir, qc_dir=qc_dir, overwrite=True)
generate_report(qc_dir, [session], outdir=outdir)

#%%
# 4. Reviewing the ICA components
# *******************************
#
# The labels of ``ica_autoreject`` need checking by eye. This command, in a
# terminal, opens a window with the components of a session; click a component
# to label it or to remove its label, and close the window to save:
#
# .. code-block:: shell
#
#     osl-ephys ica review preprocessed sub-01_run-01
#
# Then remove the labeled components from the data:
#
# .. code-block:: shell
#
#     osl-ephys ica apply preprocessed sub-01_run-01
#
# The :doc:`ICA tutorial <1-3_preprocessing_ica>` shows what to look for.
#
# With ``apply: true``, ``ica_autoreject`` removes the components straight away,
# and the config can go on to epoch the clean data:
#
# .. code-block:: yaml
#
#       - ica_autoreject:     {apply: true}
#       - epochs:             {tmin: -0.5, tmax: 1.5}
#       - drop_bad:           {target: epochs, reject: {eog: 6e-4, mag: 4e-11, grad: 4e-10}}
#
# 5. Adding your own step
# ***********************
#
# Any Python function can be a step. It takes the ``dataset`` dict and the
# settings from the config, and returns the dataset. This one labels the
# components with a high kurtosis, which have rare, large deflections:

from scipy.stats import kurtosis


def ica_kurtosis(dataset, userargs):
    threshold = userargs.get("threshold", 10)
    ica = dataset["ica"]
    sources = ica.get_sources(dataset["raw"]).get_data(reject_by_annotation="omit")
    bad = [i for i, k in enumerate(kurtosis(sources, axis=1)) if k > threshold]
    print("Components with a high kurtosis:", bad)
    ica.exclude = sorted(set(ica.exclude + bad))
    return dataset


#%%
# Add it to the config by name, and pass the function in ``extra_funcs``:

custom_config = config + "  - ica_kurtosis:       {threshold: 10}\n"
dataset = run_chain(custom_config, session, extra_funcs=[ica_kurtosis])
print("Labeled components:", dataset["ica"].exclude)

#%%
# The :doc:`batch tutorial <1-4_preprocessing_batch>` runs the config on several
# sessions at once.
