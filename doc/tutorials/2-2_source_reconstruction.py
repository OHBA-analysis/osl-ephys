"""
Source reconstruction of one session
====================================

In this tutorial, we will step through how to do source reconstruction (and parcellation) on a single session of data from a subject in the Wakeman-Henson task MEG dataset. This is a public dataset of 16 healthy individuals (on OpenNeuro) who performed a simple visual perception task. See `Wakeman & Henson <https://www.nature.com/articles/sdata20151>`_ for more details.
 
The steps we will follow are:
 
1. Downloading the data
2. Preprocessing, surfaces, coregistration and forward model using batching
3. Temporal Filtering
4. Compute beamformer weights
5. Apply beamformer weights
6. Parcellation
7. Epoching

Note that most of these steps can be carried out more simply over multiple subjects using batching. See the :doc:`next tutorial <2-3_source_reconstruction_batch>` for an example of this. Here we break the steps down and run them manually, to give you insight into how it all works.

We reconstruct the sources on a regular grid through the brain, with head surfaces from FSL. To reconstruct them on the cortical surface with FreeSurfer instead, see :ref:`freesurfer-source-recon` in the FAQ.

To run this tutorial you will need to have osl-ephys and FSL installed, with the appropriate paths specified in your environment. See the instructions on the repo/read the docs for how to install these packages.


1. Downloading the data
***********************

We use the first run of subject 1: the recording MaxFiltered by the authors
(about 900 MB) and the subject's structural MRI (defaced, so the coregistration
should not use the nose). :py:func:`osl_ephys.datasets.wakeman_henson`
downloads them the first time and returns one dict per recording, with its
``id``, ``subject``, ``raw_file`` and ``smri_file``.
"""

import os.path as op
from pprint import pprint

from osl_ephys import datasets

session_files = datasets.wakeman_henson(subjects=1, runs=1)[0]
pprint(session_files)

#%%
# 2. Preprocessing, Surfaces, Coregistration and Forward Modeling
# ****************************************************************
#
# Here, we set the options in the ``config``, and use :func:`~osl_ephys.pipeline.run_batch`.
# The preprocessing is that of the :doc:`preprocessing tutorials <1-2_preprocessing_config>`; see the :doc:`coregistration tutorial <2-1_coregistration>` for more on the ``coreg`` section.
#
# The MRIs are defaced, so we do not use the nose. The headshape points that were digitized on the nose are removed before the coregistration, which uses the rest of the headshape points.
#
# Setting ``gridstep: 10`` means that the data will be source reconstructed to each point on a regular 3D grid, with spacings of 10mm.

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
  - forward_model: {model: Single Layer, gridstep: 10}
"""

# Not needed when FSLDIR is set in your environment: change this to where you installed FSL
fsl_dir = '~/fsl'
rhino.setup_fsl(fsl_dir)

recon_dir = "./recon"
run_batch(config, [session_files], recon_dir)

#%%
# ``run_batch`` writes each section's output to its own folder in ``recon_dir``: the preprocessed data in ``preproc/<id>``, the surfaces in ``coreg/surfaces/<subject>``, the coregistration in ``coreg/<id>`` and the forward model in ``source_recon/<id>``. A :class:`~osl_ephys.session.Session` holds these files for the steps we run by hand below.

from osl_ephys.session import Session

sid = session_files["id"]
preproc_file = op.join(recon_dir, "preproc", sid, f"{sid}_preproc-raw.fif")
session = Session(
    outdir=recon_dir,
    id=sid,
    surfaces_dir=op.join(recon_dir, "coreg", "surfaces", session_files["subject"]),
    preproc_file=preproc_file,
)
print(session)

#%%
# 3. Temporal Filtering
# *********************
# 
# We temporally filter the data to focus on the oscillatory content that we are interest in. 
# 
# Here, we assume that we will be doing an evoked response (ERF) analysis on the epoched task data, and so we filter to the frequency range where the evoked response is typically contained, here between 3 and 20 Hz.
# 

import mne

chantypes = ["grad"]

# Get and setup the data
data = mne.io.read_raw_fif(preproc_file, preload=True)
data = data.pick(chantypes)

# Filter to 3-20 Hz
print("Temporal Filtering")
data = data.filter(
    l_freq=3,
    h_freq=20,
    method="iir",
    iir_params={"order": 5, "btype": "bandpass", "ftype": "butter"},
)
print("Completed")

#%%
# 4. Compute beamformer weights
# *****************************
#
# We now compute the beamformer weights (aka filters). These are computed using the (sensors x sensors) data covariance matrix estimated from the preprocessed and the temporally filtered MEG data (contained in *data*), and the forward model of the session. The filters are saved in the session's source directory (``session.filters_file``).
# 
# Note that this automatically ignores any bad time segments when calculating the beamformer filters.
# 
# Here we source reconstructing using just the gradiometers.
# 
# The MEG data in the Wakeman and Henson dataset has been maxfiltered and so the maximum rank is ~64. We therefore slightly conservatively set the rank to be 55. This is used to regularize the estimate of the data covariance matrix. The rank must not be set above the rank of the data (ICA lowers it by one per removed component); osl-ephys raises an error naming the rank of the data if it is.
# 
# More generally, a dipole is a 3D vector in space. Setting ``pick_ori="max-power-pre-weight-norm"`` means that we are computing a scalar beamformer, by projecting this 3D vector on the direction in which there is maximum power. 
#
# For MEG the radial orientation of a dipole is nearly invisible to the sensors and mostly carries noise, so by default it is removed from the lead field before the orientation is chosen (``reduce_rank=True``). EEG is sensitive to all three orientations, so when ``chantypes`` includes ``"eeg"`` the default is ``reduce_rank=False``.

from osl_ephys import parcellation
from osl_ephys.source_recon import beamforming

# Make LCMV beamformer filters
# Note that this will exclude any bad time segments when calculating the beamformer filters
beamforming.lcmv_beamformer(
    session,
    data,
    chantypes,
    pick_ori="max-power-pre-weight-norm",
    rank={"grad": 55},
)

#%%
# 5. Applying beamformer weights
# ******************************
#
# We now apply the beamformer filters to the data to project the data into source space, on the dipole grid in MNI space.
# 
# Note that although the beamformer filters were calculated by ignoring any bad time segments, we apply the filters to all time points including the bad time segments. This will make it easier to do epoching later.

print("Applying beamformer spatial filters")

# The source space time series (dipoles x time points) and the MNI coordinates of the dipoles
recon_timeseries_mni, recon_coords_mni = beamforming.apply_lcmv_beamformer(
    session, data, reject_by_annotation=None, reference_brain="mni"
)

print("Completed")
print("Dimensions of reconstructed timeseries in MNI space is (dipoles x all_tpts) = {}".format(recon_timeseries_mni.shape))

#%%
# 6. Parcellation
# ******************
# 
# At this point, the data has been source reconstructed to dipoles (in this case, a scalar value) at each point on a regular 3D grid, with spacings of 10mm. We could then analyze the data across all these dipoles.
# 
# An alternative, is to map the data onto a brain parcellation. This reduces the number of samples in the space from number of dipoles down to number of parcels. Using a parcellation helps to boost the signal to noise ratio, boost correspondence between subjects, reduce the severity of multiple comparison correction when doing any statistics, and aids anatomical interpretability.
# 
# The parcellation we use here is a combination of cortical regions from the Harvard Oxford atlas, and selected sub-cortical regions from the Schaefer 100 parcellation. 
# 
# Let's take a look at the positions of the centers of each parcel in the parcellation.

parcellation_fname = 'atlas-SchaeferHarvOxf_nparc-114_space-MNI_res-8x8x8.nii.gz'

# plot center of mass for each parcel
p = parcellation.plot_parcellation(parcellation_fname)

#%%
# Compute Parcel Time-courses
# ---------------------------
# 
# We use this parcellation to compute the parcel time courses using the parcellation and the dipole time courses. Note that the output parcel timepoints includes all time points, including any bad time segments.
# 
# Let's now parcellate the data to compute parcel time courses. This is done using the "pca" method, where the parcel time-course is the first principal component over all voxels in the parcel, weighted by the spatial map for the parcel (see `here <https://pubmed.ncbi.nlm.nih.gov/25862259/>`_).
#
# Apply parcellation to (voxels x all_tpts) data contained in recon_timeseries_mni.
# The resulting parcel_timeseries will be (parcels x all_tpts) in MNI space
# where all_tpts includes bad time segments

parcel_ts = parcellation.parcellate(
    recon_timeseries_mni,
    recon_coords_mni,
    parcellation_fname,
    method="pca",
)

#%%
# We now put the parcel time courses into a new MNE raw object *parc_raw*. This will allow us to easily perform epoching using MNE.

# reload raw data to ensure that the stim channel is in there
raw = mne.io.read_raw_fif(preproc_file)

parc_raw = parcellation.convert_to_mne_raw(parcel_ts, raw, extra_chans="stim")
print("Dimensions of parc_raw are (nparcels x all_tpts) = {}".format(parc_raw.get_data().shape))

#%%
# 7. Epoching
# ***********
# 
# We can now perform epoching. Note that any epochs (aka trials) that contain any bad time segments will be rejected at this point.

from osl_ephys import preproc

dataset = preproc.read_dataset(preproc_file)
epochs = mne.Epochs(
    parc_raw,
    dataset["events"],
    dataset["event_id"],
    tmin=-1,
    tmax=3,
    baseline=(None, 0),
)

print("Dimensions of epochs are (good_epochs x parcels x tpts_within_epoch) = {}".format(epochs.get_data().shape))

#%%
# We can now plot a simple evoked response for this session of data, by averaging over all epochs (aka trials), for a selected parcel

import matplotlib.pyplot as plt
import numpy as np

parcel_ind = 5
print("Plotting group COPE time course for parcel:", parcel_ind)

# average over trials/epochs
erf = np.mean(epochs.get_data()[:, parcel_ind, :], axis=0)

plt.figure()
plt.plot(epochs.times, erf)
plt.title("ERF, for parcel={}".format(parcel_ind))
plt.xlabel("time (s)")
plt.ylabel("ERF")
