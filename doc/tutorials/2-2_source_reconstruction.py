"""
Source reconstruction of one session
====================================

Source reconstruction estimates the activity in the brain from the recording at
the sensors. Here we do it step by step for one session, to show how it works:

1. Preprocessing, coregistration and forward model
2. Filtering
3. Beamforming
4. Parcellation
5. The evoked response

In practice a config runs all of this, as in the :doc:`next tutorial
<2-3_source_reconstruction_batch>`.

We reconstruct a regular grid of points through the brain, with surfaces from
FSL. To reconstruct the cortical surface with FreeSurfer instead, see
:ref:`freesurfer-source-recon` in the FAQ. You need FSL as well as osl-ephys: see
the :doc:`installation page <../install>`.

We use the first run of subject 1 of the `Wakeman & Henson (2015)
<https://www.nature.com/articles/sdata20151>`_ faces dataset.
:py:func:`osl_ephys.datasets.wakeman_henson` downloads the recording (about 900
MB) and the structural MRI the first time.
"""

import os.path as op

import matplotlib.pyplot as plt
import mne
import numpy as np

from osl_ephys import datasets, parcellation, preproc, setup_fsl
from osl_ephys.pipeline import run_batch
from osl_ephys.session import Session
from osl_ephys.source_recon import beamforming

session_files = datasets.wakeman_henson(subjects=1, runs=1)[0]
print(session_files)

#%%
# 1. Preprocessing, coregistration and forward model
# **************************************************
#
# The earlier tutorials explain these steps (:doc:`preprocessing
# <1-2_preprocessing_config>`, :doc:`coregistration <2-1_coregistration>`), so we
# run them with a config. Two settings are particular to this dataset: the faces
# were removed from the MRIs to keep the participants anonymous, so the
# coregistration cannot use the nose, and we remove the headshape points on it.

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
  - forward_model: {model: Single Layer, gridstep: 10}
"""

# Only needed when FSLDIR is not set in your environment: where FSL is installed
setup_fsl("~/fsl")

outdir = "./recon"
run_batch(config, [session_files], outdir)

#%%
# Each section of the config writes to its own folder in ``outdir``. A
# :class:`~osl_ephys.session.Session` holds the paths for the steps below:

sid = session_files["id"]
session = Session(
    outdir=outdir,
    id=sid,
    surfaces_dir=op.join(outdir, "coreg", "surfaces", session_files["subject"]),
    preproc_file=op.join(outdir, "preproc", sid, f"{sid}_preproc-raw.fif"),
)

#%%
# 2. Filtering
# ************
#
# The beamformer adapts to the data it is given, so we first filter the data to
# the frequencies of interest. Most of an evoked response is between 3 and 20 Hz.
# To keep the example simple we use only the gradiometers.

raw = mne.io.read_raw_fif(session.preproc_file, preload=True)
data = raw.copy().pick("grad").filter(
    l_freq=3, h_freq=20, method="iir", iir_params={"order": 5, "ftype": "butter"}
)

#%%
# 3. Beamforming
# **************
#
# An LCMV beamformer makes a spatial filter for each point of the grid: a
# weighted sum of the sensors that keeps the activity from that point and
# suppresses the rest. The weights come from the forward model and the covariance
# of the data, without the bad segments. Two settings matter:
#
# - ``rank``: how many independent signals the data has. MaxFilter and ICA have
#   lowered it from 204 gradiometers to about 60-70. The rank must not be higher
#   than that, so we use 55 to be safe (see "What should I set ``rank`` to?" in
#   the :doc:`FAQ <../faq>`).
# - ``pick_ori="max-power-pre-weight-norm"``: at each point, estimate the source
#   in the one direction with the most power, rather than in all three.

beamforming.lcmv_beamformer(
    session,
    data,
    ["grad"],
    pick_ori="max-power-pre-weight-norm",
    rank={"grad": 55},
)

#%%
# Applying the filters gives a time course for each grid point in MNI space. We
# keep the bad segments here (``reject_by_annotation=None``), so that the time
# axis still matches the events.

voxel_data, voxel_coords = beamforming.apply_lcmv_beamformer(
    session, data, reject_by_annotation=None, reference_brain="mni"
)
print("Voxel data (voxels x time):", voxel_data.shape)

#%%
# 4. Parcellation
# ***************
#
# A parcellation reduces these voxels to a smaller number of brain regions. That
# makes the results easier to interpret, leaves fewer tests to correct for, and
# reduces the noise. We use 114 parcels: 100 cortical ones from the Schaefer atlas
# and 14 subcortical ones from the Harvard-Oxford atlas. The :doc:`parcellations
# page <../parcellations/index>` lists all the parcellations you can use.

parcellation_file = "atlas-SchaeferHarvOxf_nparc-114_space-MNI_res-8x8x8.nii.gz"
parcellation.plot_parcellation(parcellation_file)

#%%
# With ``method="pca"``, the time course of a parcel is the first principal
# component of its voxels.

parcel_data = parcellation.parcellate(
    voxel_data, voxel_coords, parcellation_file, method="pca"
)
print("Parcel data (parcels x time):", parcel_data.shape)

#%%
# 5. The evoked response
# **********************
#
# To epoch the parcel time courses with MNE-Python we put them in a ``Raw``
# object, with the bad segments of the sensor data. MNE-Python stores parcels as
# ``misc`` channels. Epochs that overlap a bad segment are dropped.

parcel_raw = parcellation.convert_to_mne_raw(parcel_data, raw)

dataset = preproc.read_dataset(session.preproc_file)  # has the events
epochs = mne.Epochs(
    parcel_raw,
    dataset["events"],
    dataset["event_id"],
    tmin=-0.2,
    tmax=0.5,
    baseline=None,
    picks="misc",
    preload=True,
)
epochs.shift_time(-0.034)  # the pictures appear 34 ms after their triggers
print(epochs)

#%%
# The average over the trials is the evoked response. We subtract the mean of the
# time before the picture ourselves, because MNE-Python's baseline correction leaves
# ``misc`` channels unchanged, without a warning. We plot the parcel with the
# largest response:

times = epochs.times
evoked = epochs.get_data().mean(axis=0)
evoked -= evoked[:, times < 0].mean(axis=1, keepdims=True)
parcel = np.abs(evoked).max(axis=1).argmax()

fig, ax = plt.subplots()
ax.plot(times, evoked[parcel])
ax.axvline(0, color="k", linestyle="--")
ax.set(title=f"Evoked response, parcel {parcel}", xlabel="Time (s)", ylabel="Parcel time course (a.u.)")
plt.show()

parcel_coords = parcellation.parcel_centers(parcellation_file)[parcel]
print("Center of the parcel (MNI, mm):", np.round(parcel_coords))

#%%
# The sign of a parcel time course is arbitrary, so it does not matter whether
# the response goes up or down. It can differ between sessions, which is why the
# :doc:`next tutorial <2-3_source_reconstruction_batch>` aligns the signs before
# averaging over sessions.
