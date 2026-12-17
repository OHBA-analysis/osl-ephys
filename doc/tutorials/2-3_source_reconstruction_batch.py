"""
Source reconstruction of a dataset
==================================

In the :doc:`previous tutorial <2-2_source_reconstruction>` we reconstructed
one session step by step. Here we run the whole chain over several recordings
with one call to :func:`~osl_ephys.pipeline.run_batch`: preprocessing,
coregistration, beamforming, parcellation and sign flipping, followed by the
QC report. We then epoch the parcel time courses to look at the evoked
response to the faces.

We use the first run of subjects 1-3 of the `Wakeman & Henson (2015)
<https://www.nature.com/articles/sdata20151>`_ dataset. The same chain over
all 16 subjects is the `Wakeman-Henson example
<https://github.com/OHBA-analysis/osl-ephys/tree/main/examples/wakeman_henson>`_.

The steps are:

1. Downloading the data
2. Preprocessing, coregistration, source reconstruction and parcellation
3. The QC report
4. Epoching

To run this tutorial you will need to have osl-ephys and FSL installed, with
the appropriate paths specified in your environment. See the instructions on
the repo/read the docs for how to install these packages.

1. Downloading the data
***********************

:py:func:`osl_ephys.datasets.wakeman_henson` downloads the recordings
MaxFiltered by the authors (about 900 MB each) and the structural MRIs the
first time, and returns one dict per recording, with its ``id``, ``subject``,
``raw_file`` and ``smri_file``: the sessions ``run_batch`` takes.
"""

from pprint import pprint

from osl_ephys import datasets

sessions = datasets.wakeman_henson(subjects=[1, 2, 3], runs=1)
pprint(sessions)

#%%
# 2. Preprocessing, Coregistration, Source Reconstruction and Parcellation
# ************************************************************************
#
# The config has a section for each part of the chain. The ``preproc``,
# ``coreg`` and ``forward_model`` settings are those of the
# :doc:`previous tutorial <2-2_source_reconstruction>`. Then:
#
# - ``beamform`` computes LCMV filters from the magnetometers and
#   gradiometers, filtered at 1-45 Hz, and applies them to the data. MaxFilter
#   and ICA have lowered the rank of the data to about 60, so we give that
#   rank.
# - ``parcellate`` maps the voxels onto the 52 parcels of a Glasser
#   parcellation, and reduces the spatial leakage between them with a
#   symmetric orthogonalisation.
# - ``sign_flip`` is a ``group`` stage: it runs once over all sessions.
#   The sign of a parcel's time course is arbitrary after beamforming and
#   parcellation, so it can differ between sessions; ``sign_flip`` flips
#   parcels so that their signs agree across sessions, which is needed before
#   averaging over sessions.
#
# ``n_workers`` processes sessions at the same time (see the
# :doc:`parallel preprocessing tutorial <1-4_preprocessing_batch>`).

import os.path as op

from osl_ephys import rhino
from osl_ephys.pipeline import run_batch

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
  - find_events: {min_duration: 0.005}
  - set_channel_types: {EEG061: eog, EEG062: eog, EEG063: ecg}
  - filter: {l_freq: 0.5, h_freq: 125, method: iir, iir_params: {order: 5, ftype: butter}}
  - notch_filter: {freqs: 50 100}
  - resample: {sfreq: 250}
  - bad_segments: {segment_len: 500, picks: mag}
  - bad_segments: {segment_len: 500, picks: grad}
  - bad_segments: {segment_len: 500, picks: mag, mode: diff}
  - bad_segments: {segment_len: 500, picks: grad, mode: diff}
  - bad_channels: {picks: mag, significance_level: 0.1}
  - bad_channels: {picks: grad, significance_level: 0.1}
  - ica_raw: {picks: meg, n_components: 40}
  - ica_autoreject: {ecgmethod: correlation, eogmethod: correlation, eogthreshold: 0.35, apply: true}
  - interpolate_bads: {reset_bads: false}
coreg:
  - extract_surfaces: {include_nose: false}
  - extract_fiducials_and_headshape: {}
  - remove_stray_headshape_points: {nose: true, neck: false, far: false}
  - coregister: {use_nose: false, use_headshape: true}
source_recon:
  - forward_model: {model: Single Layer}
  - beamform: {chantypes: [mag, grad], rank: {meg: 60}, frequency_range: [1, 45]}
parcellation:
  - parcellate:
      parcellation_file: atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz
      orthogonalization: symmetric
group:
  - sign_flip: {n_embeddings: 15, standardize: true}
"""

# Not needed when FSLDIR is set in your environment: change this to where you installed FSL
fsl_dir = "~/fsl"
rhino.setup_fsl(fsl_dir)

outdir = "./wakeman_henson"

results = run_batch(config, sessions, outdir, n_workers=3)
pprint(results)

#%%
# 3. The QC Report
# ****************
#
# The QC report of the batch has a row per session, with tabs for the
# preprocessing, the coregistration, the source reconstruction and the sign
# flipping. Open it in a web browser, and check the coregistration of every
# session: the headshape points (red) should lie on the scalp, and the
# fiducials should be in the right place.

print(
    "View the report by opening the following file in a web browser:\n{}".format(
        op.abspath(op.join(outdir, "qc", "report.html"))
    )
)

#%%
# 4. Epoching
# ***********
#
# ``run_batch`` writes each stage's output to its own folder in ``outdir``,
# with a folder per session: the preprocessed data (with the events) in
# ``preproc/<id>``, and the parcel time courses in ``parcellation/<id>``,
# before (``desc-lcmvOrth``) and after (``desc-lcmvOrthSflip``) the sign
# flip.
#
# We epoch the sign-flipped parcel time courses of each session around the
# faces, and average them over the sessions. In this dataset a picture appears
# 34 ms after its trigger, so we shift the time axis to put the picture at 0 s.

import matplotlib.pyplot as plt
import mne
import numpy as np

from osl_ephys import preproc

evokeds = []
for session in sessions:
    sid = session["id"]
    parc_raw = mne.io.read_raw_fif(
        op.join(outdir, "parcellation", sid, f"{sid}_atlas-Glasser52_desc-lcmvOrthSflip_parc-raw.fif")
    )
    # The events found during preprocessing
    dataset = preproc.read_dataset(op.join(outdir, "preproc", sid, f"{sid}_preproc-raw.fif"))
    epochs = mne.Epochs(
        parc_raw,
        dataset["events"],
        dataset["event_id"],
        tmin=-0.2,
        tmax=0.5,
        baseline=None,
        picks="misc",
        preload=True,
    )
    epochs.shift_time(-0.034)
    print(f"{sid}: {len(epochs)} epochs")
    evokeds.append(epochs[["famous", "unfamiliar"]].average(picks="misc"))

#%%
# The parcel time courses are stored as ``misc`` channels, one per parcel.
# Averaging over the three sessions gives the evoked response to the faces.
# Because the signs were aligned across sessions, the responses of a parcel
# add up rather than cancel out.
#
# We subtract the mean of the 200 ms before the picture from each parcel
# ourselves: MNE's baseline correction leaves ``misc`` channels as they are,
# without a warning.

grand_average = mne.grand_average(evokeds)
times = grand_average.times
response = grand_average.get_data(picks="misc")
response -= response[:, (times >= -0.2) & (times < 0)].mean(axis=1, keepdims=True)

fig, ax = plt.subplots()
ax.plot(times, response.T, linewidth=0.8)
ax.axvline(0, color="k", linestyle="--")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Parcel time course (a.u.)")
ax.set_title("Evoked response to faces, one line per parcel")
plt.show()

#%%
# To reconstruct the sources on the cortical surface with FreeSurfer instead of
# on a grid through the brain, see :ref:`freesurfer-source-recon` in the FAQ.
#
# Three sessions are too few to say anything about people in general. The
# :doc:`group statistics tutorial <3-3_group_evoked_statistics>` tests the
# response over all 16 subjects.
