# -*- coding: utf-8 -*-

"""
Interactive manual ICA review for EEG preprocessing
===================================================

``manual_ica`` works after **any OSL-Ephys EEG preprocessing pipeline**; the
other preprocessing stages below are only a NATVIEW EEG-fMRI example, chosen
because its noisy recording makes the ICA review useful to demonstrate. This
tutorial shares the NATVIEW ``sub-01/ses-01`` input and pre-ICA stages with the
EEG-fMRI tutorial. ``manual_ica`` fits and displays components without
excluding them; after browser review, ``osl-ephys ica apply`` removes the
components labelled bad from the preprocessed file.

For **ordinary EEG**, as no TR or provided slice timing: the Local/Global
dominance score of Gradient Artifact (GA L/G) won't appear, while all the
other information is still available.
"""

#%%
# 1. Download the same NATVIEW recording
# --------------------------------------
#
# Skip this download if ``sub-01/ses-01`` was already downloaded for the
# preceding EEG-fMRI tutorial. Keep ``awscli`` in a separate Conda environment
# so its dependencies do not affect SEMP.
#
# .. code-block:: bash
#
#     conda create -n aws -c conda-forge awscli
#     conda activate aws
#     mkdir -p /path/to/natview/raw_data
#     aws s3 sync \
#       s3://fcp-indi/data/Projects/NATVIEW_EEGFMRI/raw_data/sub-01/ses-01/ \
#       /path/to/natview/raw_data/sub-01/ses-01/ \
#       --no-sign-request
#     conda deactivate

#%%
# Configure the same project roots
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

#%%
NATVIEW_RAW_ROOT = '/path/to/natview/raw_data'
SEMP_TUTORIAL_RESULTS_ROOT = '/path/to/semp_tutorial_results'

print('NATVIEW_RAW_ROOT:', NATVIEW_RAW_ROOT)
print('SEMP_TUTORIAL_RESULTS_ROOT:', SEMP_TUTORIAL_RESULTS_ROOT)

#%%
# Use the same Pathfinder
# ^^^^^^^^^^^^^^^^^^^^^^^
#
# The input and metadata templates are identical to the automatic tutorial.
# Three additional kinds describe the manual-ICA output files.

#%%
from osl_pathfinder import Pathfinder

pf = Pathfinder(
    templates={
        'checker': (
            NATVIEW_RAW_ROOT
            + '/sub-{subject:02d}/ses-{session:02d}/eeg/'
            + '{foo}-checker_eeg.set'
        ),
        'checkerout': (
            NATVIEW_RAW_ROOT
            + '/sub-{subject:02d}/ses-{session:02d}/eeg/'
            + '{foo}-checkerout_eeg.set'
        ),
        'checker_eeg_json': (
            NATVIEW_RAW_ROOT
            + '/sub-{subject:02d}/ses-{session:02d}/eeg/'
            + '{foo}-checker_eeg.json'
        ),
        'checker_channels': (
            NATVIEW_RAW_ROOT
            + '/sub-{subject:02d}/ses-{session:02d}/eeg/'
            + '{foo}-checker_channels.tsv'
        ),
        'checker_events': (
            NATVIEW_RAW_ROOT
            + '/sub-{subject:02d}/ses-{session:02d}/eeg/'
            + '{foo}-checker_events.tsv'
        ),
        'checkerout_events': (
            NATVIEW_RAW_ROOT
            + '/sub-{subject:02d}/ses-{session:02d}/eeg/'
            + '{foo}-checkerout_events.tsv'
        ),
        'checker_bold_json': (
            NATVIEW_RAW_ROOT
            + '/sub-{subject:02d}/ses-{session:02d}/func/'
            + '{foo}-checker_bold.json'
        ),
        'checker_preproc': (
            SEMP_TUTORIAL_RESULTS_ROOT
            + '/checker/preproc/{subject}{session}/'
            + '{subject}{session}_preproc-raw.fif'
        ),
        'checkerout_preproc': (
            SEMP_TUTORIAL_RESULTS_ROOT
            + '/checkerout/preproc/{subject}{session}/'
            + '{subject}{session}_preproc-raw.fif'
        ),
        # The run's output directory has a folder per stage, with a folder
        # per recording in it (see the pipeline documentation)
        'checker_manual_preproc': (
            SEMP_TUTORIAL_RESULTS_ROOT
            + '/checker_manual/preproc/{subject}{session}/'
            + '{subject}{session}_preproc-raw.fif'
        ),
        'checker_manual_ica': (
            SEMP_TUTORIAL_RESULTS_ROOT
            + '/checker_manual/preproc/{subject}{session}/'
            + '{subject}{session}_ica.fif'
        ),
    },
    id='{subject:d}{session:1d}',
    anchor='checker',
)

file_id = '11'  # sub-01/ses-01
if file_id not in pf.ids:
    raise FileNotFoundError('sub-01/ses-01 checker data were not found')
print('checker:', pf.id2path(file_id, 'checker'))
print('future manual output:', pf.id2path(
    file_id, 'checker_manual_preproc', require_existence=False,
))

#%%
# 2. Run the same pipeline up to manual ICA
# -----------------------------------------
#
# These acquisition values are the values derived for NATVIEW in the EEG-fMRI
# tutorial. The initializer is the same: it attaches acquisition timing and
# optional QA metrics. (The pipeline gives every step the recording's ID and
# output folders itself.)

#%%
from functools import partial
from pathlib import Path

import numpy as np

from osl_ephys.pipeline import run_batch
from osl_ephys.preproc.semp.metric import psd_band_ratio

TR_INTERVAL = 2.1
SLICE_COUNT = 38
SLICE_INTERVAL = TR_INTERVAL / SLICE_COUNT
TR_EVENT_KEY = ['R128']
HE_EVENT_KEY = []


def initialize(dataset, userargs):
    dataset['tr_interval'] = userargs.get('tr_interval', TR_INTERVAL)
    dataset['slice_interval'] = userargs.get(
        'slice_interval', SLICE_INTERVAL
    )
    dataset['tr_event_key'] = userargs.get('tr_event_key', TR_EVENT_KEY)
    dataset['he_event_key'] = userargs.get('he_event_key', HE_EVENT_KEY)
    dataset['pf'] = pf
    dataset['orig_sfreq'] = dataset['raw'].info['sfreq']
    si = dataset['slice_interval']
    dataset['tracer'] = {
        'psd_slice': partial(
            psd_band_ratio,
            band1=[1 / si - 1, 1 / si + 1],
            band2='beta',
            fn1=np.mean,
        ),
        'psd_2slice': partial(
            psd_band_ratio,
            band1=[2 / si - 1, 2 / si + 1],
            band2=[20, 35],
            fn1=np.mean,
        ),
    }
    return dataset


# The run's output directory; the review pages go to its qc/ica_review
target_pth = Path(SEMP_TUTORIAL_RESULTS_ROOT) / 'checker_manual'
ica_review_pth = target_pth / 'qc' / 'ica_review'

# Only ``manual_ica`` is specific to this review workflow. All other stages
# here are one example of *any OSL-Ephys EEG preprocessing pipeline*: replace
# the NATVIEW-specific TR/AAS stages and initialize function for your data.
# Without dataset['tr_interval'] and dataset['slice_interval'], manual_ica
# omits the EEG-fMRI-only GA L/G score; no timing arguments are required.
config = {
    'preproc': [
        {'initialize': {}},
        {'init_tracer': {}},
        {'set_channel_types': {
            'ECG': 'ecg', 'EOGL': 'eog', 'EOGU': 'eog',
        }},
        # Notch before preloading TR epochs: AAS writes those epochs back.
        {'notch_filter': {'freqs': '60 120'}},
        {'create_TR_epoch': {}},
        {'crop_TR': {'preserve_epochs': True}},
        {'ckpt_report': {'ckpt_name': 'raw', 'dB': False}},
        {'epoch_aas': {
            'epoch_key': 'tr_ep',
            'overwrite': 'new',
            'picks': 'all',
            'window_length': 30,
            'fit': False,
        }},
        {'ckpt_report': {
            'ckpt_name': 'after_aas_removal',
            'key_to_print': 'tr_ep',
            'dB': False,
        }},
        {'filter': {
            'l_freq': 0.5,
            'h_freq': 125,
            'method': 'iir',
            'iir_params': {'order': 5, 'ftype': 'butter'},
        }},
        {'mid_crop': {'edge': 5}},
        {'resample': {'sfreq': 250}},
        {'ckpt_report': {'ckpt_name': 'after_filt', 'dB': False}},
        {'bad_segments': {
            'segment_len': 500,
            'picks': 'eeg',
            'significance_level': 0.1,
            'detect_zeros': False,
        }},
        {'bad_segments': {
            'segment_len': 500,
            'picks': 'eeg',
            'mode': 'diff',
            'significance_level': 0.1,
            'detect_zeros': False,
        }},
        {'bad_channels': {
            'picks': 'eeg',
            'significance_level': 0.1,
        }},
        {'bad_segments': {
            'segment_len': 2500,
            'picks': 'eog',
            'detect_zeros': False,
        }},
        {'manual_ica': {
            'n_components': 0.999,
            'picks': 'eeg',
            'l_freq': 1.0,
            'seed': 42,
            'ecg_threshold': 0.1,  # recommended only for EEG-fMRI; ordinary EEG defaults to 0.3. The reason for this difference is (a) signal IC rarely have a ctps > 0.1 (b) in a dataset with heavily contaminated ECG channel, 0.3 might miss some of the pulse artifacts.
            'eog_threshold': 0.35,  # Absolute Pearson correlation.
            'psd_resolution': 0.05,
        }},
        # This removes non-signal QA objects before the pipeline saves
        # the dataset. It does not alter the fitted ICA or preprocessed Raw.
        {'cleanup': {'keywords': ['noise_', 'pf']}},
    ]
}

# One session per recording: its ID and its file
sessions = [{'id': file_id, 'raw_file': str(pf.id2path(file_id, 'checker'))}]

# Set this to True and run the cell before starting the review; the run
# creates both the fitted ICA and the HTML review pages.
RUN_BATCH = False
if RUN_BATCH:
    run_batch(
        config,
        sessions,
        target_pth,
        extra_funcs=[initialize],
        overwrite=False,
        random_seed=42,
    )

#%%
# The run intentionally stops here. It writes:
#
# - ``checker_manual/preproc/11/11_preproc-raw.fif``;
# - ``checker_manual/preproc/11/11_ica.fif``, and the labels next to it
#   (``11_ica-labels.txt``);
# - ``checker_manual/qc/ica_review/11/``, the review pages;
# - ``checker_manual/qc/report.html``, the QC report (with the checkpoint
#   figures in ``checker_manual/qc/preproc/11/checkpoints``).
#
# It does not run ``ica_autoreject``, ``slice_reject``, a second bad-channel
# pass, interpolation, or re-referencing. ``manual_ica`` displays EOG, ECG, and
# residual gradient-artefact scores as review aids, but applies no components.

#%%
# 3. Review the fitted components
# --------------------------------
#
# Check that the fit batch created the page for this recording:

#%%
review_page = ica_review_pth / file_id / 'single_ic.html'
print('Review page:', review_page)
print('Exists:', review_page.is_file())

#%%
# Serve the review pages of the run:
#
# .. code-block:: bash
#
#     osl-ephys ica review /path/to/semp_tutorial_results/checker_manual --browser
#
# Open ``http://localhost:8000/11/single_ic.html`` and label every component
# ``good``, ``bad``, or ``unsure``. Bad time intervals can also be recorded.
# For a walkthrough of the review HTML, watch the `manual ICA review video
# <https://drive.google.com/file/d/1IxYQBHKlFOTMEGhLchoDoy79Gb7gTN9H/view?usp=sharing>`_.

#%%
# 4. Apply the reviewed decisions
# --------------------------------
#
# Apply recording 11 after every component has a label:
#
# .. code-block:: bash
#
#     osl-ephys ica apply /path/to/semp_tutorial_results/checker_manual 11
#
# This removes the components labelled bad from ``11_preproc-raw.fif`` (the
# file is overwritten), adds the reviewed bad intervals as ``BAD_manual``
# annotations, saves the ICA with the removed components, records the removal
# in the data, and updates the QC report's ICA plots. Incomplete or malformed
# reviews are skipped. The same in Python:

#%%
from osl_ephys.preproc.ica.apply import apply_review

RUN_APPLY = False  # Set True after completing the browser review.
if RUN_APPLY:
    print(apply_review(target_pth, file_id))

#%%
# 5. Interpolate and re-reference after review
# --------------------------------------------
#
# These operations are intentionally outside the fit batch because they belong
# after the reviewed ICA exclusions have been applied. Set ``RUN_FINISH`` to
# ``True`` and run this cell to save interpolation and average re-reference;
# the plotting cell below performs them only in memory.

#%%
import mne

RUN_FINISH = False
if RUN_FINISH:
    cleaned_path = pf.id2path(file_id, 'checker_manual_preproc')
    cleaned = mne.io.read_raw_fif(cleaned_path, preload=True)
    cleaned.interpolate_bads()
    cleaned.set_eeg_reference('average', projection=False)
    cleaned.save(cleaned_path, overwrite=True)

#%%
# Inspect the reviewed output
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# These plots use the reviewed file, not the unreviewed ICA fit. If section 4
# has not created it yet, the cell prints the missing prerequisite. The two
# PSD ranges show the same result at different scales; the time plot uses Pz
# rather than a frontal channel that may have been marked bad.

#%%
from osl_ephys.pipeline import provenance
from osl_ephys.preproc.semp import psd_plot, temp_plot

try:
    _ip = get_ipython()
except NameError:
    _ip = None
if _ip is not None and hasattr(_ip, 'kernel'):
    _ip.run_line_magic('matplotlib', 'inline')

reviewed_path = Path(pf.id2path(
    file_id, 'checker_manual_preproc', require_existence=False,
))
reviewed = (
    mne.io.read_raw_fif(reviewed_path, preload=True)
    if reviewed_path.exists() else None
)
# ``osl-ephys ica apply`` records the removal in the data
applied = reviewed is not None and any(
    'apply_manual_ica' in step
    for entry in provenance.read_blocks(reviewed.info, 'preproc')
    for step in (entry.get('config') or {}).get('preproc', [])
    if isinstance(step, dict)
)
if not applied:
    print('No reviewed output yet. Complete sections 2–4, then rerun this cell: {}'.format(reviewed_path))
else:
    # RUN_FINISH may still be False. Match the intended final state in memory
    # for plotting; only section 5 writes that state to disk.
    if reviewed.info['bads']:
        reviewed.interpolate_bads()
    if not reviewed.info['custom_ref_applied']:
        reviewed.set_eeg_reference('average', projection=False)

    psd_plot(
        reviewed, name='reviewed checker | PSD, 1–45 Hz', picks='eeg',
        fmin=1, fmax=45, resolution=0.05, dB=False,
    )
    psd_plot(
        reviewed, name='reviewed checker | PSD, 1–125 Hz', picks='eeg',
        fmin=1, fmax=125, resolution=0.05, dB=False,
    )
    plot_sfreq = reviewed.info['sfreq']
    temp_plot(
        reviewed, channel='Pz', start=round(40 * plot_sfreq),
        length=round(20 * plot_sfreq), name='reviewed checker | Pz, 40–60 s',
    )
