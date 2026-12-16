"""
Removing eye and heart artifacts with ICA
=========================================

Blinks, eye movements and the heartbeat are the largest artifacts in most MEG
recordings. Independent component analysis (ICA) separates the recording into
components with independent time courses; the artifacts end up in a few of
them, which can be removed from the data.

This tutorial fits an ICA to one MaxFiltered Elekta recording, finds the
artifact components (automatically, then by eye), removes them and checks the
result. It then does the same with an osl-ephys config, with the QC report and
the review of the components by hand.

ICA works well for blinks, eye movements and the heartbeat (much stronger in
MEG than in EEG). It is a poor tool for:

- **muscle**: it is only partly effective, as muscle activity overlaps with
  high-frequency brain activity in frequency and the cleaned data keep some of
  it (`Muthukumaraswamy, 2013 <https://doi.org/10.3389/fnhum.2013.00138>`__);
- **line noise and the head-position coils (cHPI)**: remove these with a notch
  filter or MaxFilter;
- **sensor jumps and bad channels**: mark them bad before the fit.

ICA comes after MaxFilter and after marking bad segments and channels, and
before epoching and source reconstruction.

.. contents:: On this page
   :local:
   :depth: 1
"""

#%%
# The data
# --------
#
# We use one MaxFiltered run of the `Wakeman & Henson (2015)
# <https://doi.org/10.1038/sdata.2015.1>`_ face recognition dataset (`OpenNeuro
# ds000117 <https://openneuro.org/datasets/ds000117>`_), recorded on an Elekta
# VectorView with two EOG channels and an ECG channel. The download is about
# 900 MB. Participants were asked not to blink during the fixation cross or
# the face, but to blink freely during the circle that followed, so many of the
# blinks are time-locked to the task.

import os

import matplotlib.pyplot as plt
import mne
import numpy as np

from osl_ephys import datasets

session = datasets.wakeman_henson(subjects=1, runs=1, mri=False)[0]
raw_file = session["raw_file"]

#%%
# Preprocessing before ICA
# ------------------------
#
# The steps before the ICA are those of the :doc:`preprocessing tutorials
# <1-1_preprocessing_manual>`, run with :func:`~osl_ephys.pipeline.run_chain`
# (without ``outdir`` the data stay in memory). In this dataset the EOG and ECG
# are stored as EEG channels: ``EEG061`` and ``EEG062`` are the horizontal and
# vertical EOG, ``EEG063`` the ECG. Marking bad segments and channels matters
# for ICA: a sensor jump has so much variance that it takes components for
# itself. MNE's ICA leaves out the ``BAD_`` segments and the bad channels.

from osl_ephys.pipeline import run_chain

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
  - set_channel_types: {EEG061: eog, EEG062: eog, EEG063: ecg}
  - pick: {picks: [meg, eog, ecg, stim]}
  - find_events: {min_duration: 0.005}
  - filter: {l_freq: 0.5, h_freq: 125, method: iir, iir_params: {order: 5, ftype: butter}}
  - notch_filter: {freqs: 50 100}
  - resample: {sfreq: 250}
  - bad_segments: {segment_len: 500, picks: mag}
  - bad_segments: {segment_len: 500, picks: grad}
  - bad_segments: {segment_len: 500, picks: mag, mode: diff}
  - bad_segments: {segment_len: 500, picks: grad, mode: diff}
  - bad_channels: {picks: mag, significance_level: 0.1}
  - bad_channels: {picks: grad, significance_level: 0.1}
"""

dataset = run_chain(config, raw_file, random_seed=42)
raw = dataset["raw"]
events = dataset["events"]
print(raw)
print("Bad channels:", raw.info["bads"])

#%%
# How large are the artifacts?
# ----------------------------
#
# :func:`mne.preprocessing.create_ecg_epochs` and
# :func:`~mne.preprocessing.create_eog_epochs` find the R peaks in the ECG and
# the blinks in the vertical EOG, and cut epochs around them; their averages
# show the field of each artifact.

ecg_epochs = mne.preprocessing.create_ecg_epochs(raw, ch_name="EEG063")
ecg_epochs.average().apply_baseline((None, -0.2)).plot_joint(
    picks="mag", title="Heartbeat (R peak at 0 s), magnetometers"
)

eog_epochs = mne.preprocessing.create_eog_epochs(raw, ch_name="EEG062")
eog_epochs.average().apply_baseline((None, -0.2)).plot_joint(
    picks="mag", title="Blinks (peak at 0 s), magnetometers"
)
print(f"{len(ecg_epochs)} heartbeats and {len(eog_epochs)} blinks")

#%%
# The heartbeat is a large field that changes polarity from one side of the
# helmet to the other (a deep source, far from the sensors). The blink field is
# over the front of the helmet, rotated by 90 degrees compared with EEG, so it
# does not look like the frontal blob it is in EEG.

#%%
# How many components?
# --------------------
#
# The number of components can be at most the rank of the data. MaxFilter
# reconstructs the data from a small number of components of the magnetic
# field, kept in the recording's processing history:

sss_info = raw.info["proc_history"][0]["max_info"]["sss_info"]
print("Internal SSS components:", sss_info["nfree"])
print("Rank from the info:", mne.compute_rank(raw, rank="info"))

#%%
# Estimating the rank from the data needs care: the rounding of the 32-bit
# floats in a FIF file adds a tiny noise to every channel, which
# :func:`mne.compute_rank` counts as signal with its default tolerance. With a
# relative tolerance the estimate is close to MaxFilter's number:

meg = raw.copy().pick("meg", exclude="bads").filter(1, None)
print("Default tolerance:", mne.compute_rank(meg, rank=None))
print("Relative tolerance:", mne.compute_rank(meg, rank=None, tol=1e-4, tol_kind="relative"))

#%%
# We use 60 components, a little below the rank: fewer merge artifacts with
# other activity, more than the rank makes the fit unstable. Without MaxFilter
# the rank is the number of good channels, and 40 to 64 components is common
# for MEG. A rule of thumb (untested) asks for at least 20 times the square of
# the number of components, in samples; the fit leaves out the bad segments:

n_components = 60
n_good = raw.get_data(picks="meg", reject_by_annotation="omit").shape[1]
print(f"{n_good} good samples ({n_good / raw.info['sfreq'] / 60:.1f} min); "
      f"the rule of thumb asks for {20 * n_components ** 2}")

#%%
# Fitting the ICA
# ---------------
#
# Slow drifts break the assumptions of ICA, so it is fitted on a copy of the
# data high-pass filtered at 1 Hz (`Winkler et al., 2015
# <https://doi.org/10.1109/EMBC.2015.7319296>`__), and the components
# are then removed from the data filtered at 0.5 Hz: ICA is a linear
# transformation, so it can be applied to data filtered differently.
#
# We use Picard (`Ablin et al., 2018 <https://arxiv.org/abs/1706.08171>`__),
# which typically converges faster than FastICA (MNE's default) and Infomax;
# with ``ortho=False, extended=True`` it fits the extended Infomax model (see
# :class:`mne.preprocessing.ICA`). Fix the seed so the decomposition, and any components
# chosen by hand, can be reproduced. The magnetometers and gradiometers are
# fitted together: MNE scales each channel type to unit variance first.

raw_fit = raw.copy().filter(l_freq=1, h_freq=None)

ica = mne.preprocessing.ICA(
    n_components=n_components,
    method="picard",
    fit_params=dict(ortho=False, extended=True),
    max_iter=1000,
    random_state=42,
)
ica.fit(raw_fit, picks="meg")
print(ica)
print(f"Converged in {ica.n_iter_} iterations")

#%%
# The components are ordered by the variance they explain. Their maps, for the
# magnetometers and the gradiometers (the root mean square of each pair):

ica.plot_components(ch_type="mag", nrows=6, ncols=10)
ica.plot_components(ch_type="grad", nrows=6, ncols=10)

#%%
# Finding the artifact components automatically
# ---------------------------------------------
#
# A first pass compares each component's time course with the ECG and EOG:
#
# - :meth:`~mne.preprocessing.ICA.find_bads_ecg` with ``method="ctps"``
#   uses cross-trial phase statistics (`Dammers et al., 2008
#   <https://doi.org/10.1109/TBME.2008.926677>`__): how consistent the phase
#   of a component is across heartbeats, after filtering at 8-16 Hz. MNE's
#   default threshold is 0.3.
# - :meth:`~mne.preprocessing.ICA.find_bads_eog` correlates each component with
#   each EOG channel, filtered at 1-10 Hz. We flag an absolute correlation
#   above 0.35, as osl-ephys's ``ica_autoreject`` does.

ecg_components, ecg_scores = ica.find_bads_ecg(raw, ch_name="EEG063", method="ctps")
eog_components, eog_scores = ica.find_bads_eog(
    raw, ch_name=["EEG061", "EEG062"], measure="correlation", threshold=0.35
)
print("ECG components:", ecg_components)
print("EOG components:", eog_components)

ica.plot_scores(ecg_scores, exclude=ecg_components, title="ECG (CTPS)")
ica.plot_scores(eog_scores, exclude=eog_components, title="HEOG and VEOG (correlation)")

#%%
# Automatic detection is a first pass, not the answer. It misses components
# (a heartbeat split over two components often has one below the threshold),
# depends on the quality of the ECG and EOG, and can flag many components: in
# the osl-ephys paper it flagged 27 components in one session, 26 of them as
# EOG, most of them spurious (`van Es et al., 2025
# <https://doi.org/10.3389/fnins.2025.1522675>`__). Always check the
# components by eye.
#
# Without ECG or EOG channels, ``find_bads_ecg`` builds a synthetic ECG from
# the magnetometers, and ``find_bads_eog`` can use a frontal MEG channel.
# MEGnet (`Treacher et al., 2021 <https://doi.org/10.1016/j.neuroimage.2021.118402>`__), in mne-icalabel, labels MEG components with
# a classifier trained on CTF and 4D data; on Elekta data treat its labels as
# a second opinion.

#%%
# Checking the components by eye
# ------------------------------
#
# For each candidate, and each of the first 20 or so components, look at the
# maps, the time course next to the ECG and EOG, the spectrum, and whether the
# component shows the same deflection on every heartbeat or blink.
# :meth:`~mne.preprocessing.ICA.plot_properties` shows most of these:

candidates = sorted(set(ecg_components + eog_components))
ica.plot_properties(raw, picks=candidates)

#%%
# The heartbeat-locked and blink-locked averages of every component show which
# ones follow the artifacts, including those below the automatic thresholds:

ica.plot_sources(ecg_epochs.average(), title="Components, heartbeat-locked")
ica.plot_sources(eog_epochs.average(), title="Components, blink-locked")

#%%
# What the components look like
# -----------------------------
#
# Each figure shows one component of this recording: its magnetometer and
# gradiometer maps, spectrum, averages locked to the heartbeats and the blinks,
# and 20 s of its time course under the ECG and the two EOG channels.
#
# **Blinks** (ICA000)
#
# .. image:: ../images/ica_gallery/blink.png
#    :width: 100%
#
# - Map: strongest over the eyes, with opposite polarity on the left and
#   right in the magnetometers.
# - Time course: large, brief deflections a few seconds apart, each under a
#   blink in the vertical EOG.
# - Spectrum: most of the power at low frequencies.
#
# **Heartbeat** (ICA001)
#
# .. image:: ../images/ica_gallery/heartbeat.png
#    :width: 100%
#
# - Map: a large field across the whole helmet, changing polarity from one
#   side to the other, strongest in the magnetometers.
# - Time course: a sharp spike under each R peak of the ECG, about once a
#   second; its average has the spike at 0 s and the T wave at about 0.3 s.
# - Spectrum: power spread over a broad band.
#
# The heartbeat is often split over two or three components. The second one
# here (ICA014) is weaker, with a different map, but the same locking to the
# R peak:
#
# .. image:: ../images/ica_gallery/heartbeat_2.png
#    :width: 100%
#
# **Brain activity, for comparison** (ICA007)
#
# .. image:: ../images/ica_gallery/alpha.png
#    :width: 100%
#
# - Map: dipolar, here over the top and back of the head.
# - Time course: oscillations that wax and wane, not locked to the ECG or EOG.
# - Spectrum: an alpha peak (here 11 Hz). Most components look like this one,
#   or like noise: leave them in.
#
# **Muscle** (ICA016)
#
# .. image:: ../images/ica_gallery/muscle.png
#    :width: 100%
#
# - Map: focal, at the edge of the helmet; here over the right temporal
#   muscle.
# - Time course and spectrum: high-frequency activity, with no alpha peak.
# - Removing muscle components is optional: there are often many, each small.
#
# **Horizontal eye movements** have one polarity across the front of the
# helmet, and a time course of steps under the steps of the horizontal EOG.
# This participant kept their eyes on the fixation cross, so none of the
# components here follows the horizontal EOG.
#
# **A bad sensor** gives a component whose map is one sensor or a few
# neighbors, with steps or spikes in its time course. Mark the channel or
# segment bad and fit the ICA again, rather than remove the component.

#%%
# Removing the components and checking the result
# -----------------------------------------------
#
# Here the checks confirm the automatic candidates: one blink component and
# two heartbeat components. Set ``ica.exclude`` and apply the ICA, to a copy
# so the data before and after can be compared:

ica.exclude = candidates
clean = ica.apply(raw.copy())

#%%
# The averages around the heartbeats and the blinks, before and after:

ica.plot_overlay(ecg_epochs.average(), exclude=ica.exclude)
ica.plot_overlay(eog_epochs.average(), exclude=ica.exclude)

#%%
# As a number: the strength of the field (its standard deviation over the
# magnetometers) at the peak of each artifact, after cleaning, as a fraction
# of before:

for name, evoked in (("heartbeat", ecg_epochs.average()), ("blink", eog_epochs.average())):
    before = evoked.get_data(picks="mag").std(axis=0)
    after = ica.apply(evoked.copy(), exclude=ica.exclude).get_data(picks="mag").std(axis=0)
    peak = np.argmax(before)
    print(f"{name}: {after[peak] / before[peak]:.0%} of the field left at its peak")

#%%
# The fraction of the variance the removed components explain, per sensor
# type, is the size of the artifacts. Compare it across sessions: a session
# where it is much larger than in the others is worth a look, as brain
# activity may have gone with the artifacts.

print(ica.get_explained_variance_ratio(raw, components=ica.exclude))

#%%
# The spectra differ most at low frequencies, where the blinks and the
# heartbeat have most of their power. The alpha peak should be unchanged:

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, ch_type in zip(axes, ("mag", "grad")):
    for data, label in ((raw, "before"), (clean, "after")):
        psd = data.compute_psd(picks=ch_type, fmax=45)
        ax.semilogy(psd.freqs, psd.get_data().mean(axis=0), label=label)
    ax.set_title(ch_type)
    ax.set_xlabel("Frequency (Hz)")
axes[0].legend()
plt.show()

#%%
# Finally, the evoked response to the faces. The M170 (at about 170 ms)
# should be unchanged; as the blinks are locked to the task, removing them
# changes the later part of the average:

for data, label in ((raw, "before ICA"), (clean, "after ICA")):
    epochs = mne.Epochs(
        data, events, event_id=dataset["event_id"], tmin=-0.2, tmax=1.5, picks="mag"
    )
    epochs[["famous", "unfamiliar"]].average().plot(titles=f"Faces, {label}")

#%%
# How many components to remove
# -----------------------------
#
# In MEG it is usually 1-3 components for the heartbeat, 1-2 for blinks and
# 0-2 for eye movements. Needing many more is a sign that something else is
# wrong: bad channels or segments left in the data, too few components, or a
# threshold that is too low. Each component removed also removes some brain
# activity.

#%%
# ICA in an osl-ephys pipeline: the report and the review
# --------------------------------------------------------
#
# In a config, two steps do what we did above:
#
# - ``ica_raw`` fits the ICA, on a copy of the data high-pass filtered at
#   ``l_freq`` (1 Hz by default). It takes the options of
#   :class:`mne.preprocessing.ICA`; its default method is FastICA, so ask for
#   Picard.
# - ``ica_autoreject`` labels the ECG and EOG components as above. With
#   ``apply: false`` the components are only labeled, not removed, so they can
#   be checked first.
#
# The labels are saved in the session's ICA file. The QC report shows what was
# found, the review window corrects the labels, and ``osl-ephys ica apply``
# removes the labeled components.
#
# Running the config
# ^^^^^^^^^^^^^^^^^^
#
# :func:`~osl_ephys.pipeline.run_chain` with an ``outdir`` saves the
# preprocessed data, the ICA and the QC figures, and
# :func:`~osl_ephys.report.generate_report` makes the report from them. For a
# study, :func:`~osl_ephys.pipeline.run_batch` does both for every session (see
# the :doc:`batch preprocessing tutorial <1-4_preprocessing_batch>`).

from osl_ephys.report import generate_report

ica_config = config + """
  - ica_raw: {picks: meg, n_components: 60, method: picard,
              fit_params: {ortho: false, extended: true}, max_iter: 1000,
              random_state: 42}
  - ica_autoreject: {apply: false}
"""
outdir = os.path.join(os.getcwd(), "ica_run")
run_chain(ica_config, session, outdir=outdir, qc_dir=os.path.join(outdir, "qc"),
          random_seed=42, overwrite=True)
generate_report(os.path.join(outdir, "qc"), [session], outdir=outdir)

#%%
# With the same data and settings as above, ``ica_autoreject`` labels the same
# components: ICA000 (blinks) and ICA001 and ICA014 (the heartbeat).
#
# Reading the report
# ^^^^^^^^^^^^^^^^^^
#
# Open ``ica_run/qc/report.html`` in a web browser and click the ``preproc``
# stage. The **Summary** tab has the number of components labeled ("rejected":
# with ``apply: false`` they are still in the data) and the heart and blink
# rates from the ECG and EOG:
#
# .. image:: ../images/ica_report/summary.png
#    :width: 100%
#
# The **Artifacts** tab has the evidence for each label:
#
# .. image:: ../images/ica_report/artifacts.png
#    :width: 100%
#
# 1. **Why each component was rejected**: the measure that flagged it.
# 2. **The scores of every component** with the thresholds. Look for
#    components just below a threshold, and labeled ones only just above it.
# 3. **Each labeled component**: maps, spectrum and time course. Each should
#    look like its label (compare with the gallery above); one with an alpha
#    peak, or a map like brain activity, should not be labeled.
# 4. **The EOG and ECG channels**, with the blinks and heartbeats detected. If
#    blinks or beats are missed, or a channel is flat or noisy, check the
#    components by eye whatever the labels say.
#
# With many sessions, sort the table by the number of components labeled
# (**ICA rejected**, **ICA heart**, **ICA eye**) or the heart and blink rates.
# **Needs attention** shows the flagged sessions: many more components labeled
# than the others, or a heart rate outside 40-120 beats per minute. Also check
# the sessions with no heartbeat component, which was probably missed.
#
# .. _ica-review:
#
# Correcting the labels in the review window
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# To add a missed component or remove a wrong label, open the session's ICA in
# the review window. It is interactive, so run it in a terminal:
#
# .. code-block:: shell
#
#     osl-ephys ica review ica_run sub-01_run-01
#
# .. image:: ../images/ica_report/review_window.png
#    :width: 100%
#
# The EOG and ECG channels are at the top, then the time courses of the
# components, with their maps on the left. Labeled components are colored by
# their label: here ICA000 as eye (blue) and ICA001 as heart (orange).
#
# - **Up/down arrows**: move through the components. **Left/right**: move in
#   time. **Page up/down**: more or fewer components. **Home/End**: shorter or
#   longer time. **?**: all the keys.
# - **Click a time course** to mark the component as an artifact, and again to
#   unmark it.
# - After marking, press a **number key** for the label: 1 eye (EOG), 2 heart
#   (ECG), 3 muscle (EMG), 4 hardware, 5 other. Without a number it is
#   "unknown".
# - **Close the window** to save the labels in the session's ICA file.
#
# Nothing is removed from the data yet. ``--reject all`` removes all the
# labeled components when the window is closed, and ``--reject manual`` only
# those labeled in this review. From Python: ``review_gui("ica_run",
# "sub-01_run-01")`` from ``osl_ephys.preproc.ica``.
#
# There is also a review in the web browser (``osl-ephys ica review
# --browser``), shown for EEG in the :doc:`manual ICA tutorial
# <4-2_eeg_fmri_ica_review>`.
#
# Removing the labeled components
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# ``osl-ephys ica apply ica_run`` removes the labeled components from the
# preprocessed data of every session with an ICA. It overwrites the
# preprocessed file, records the removal in the data and updates the QC; make
# the report again to see it. From Python:

from osl_ephys.preproc.ica import apply_review

print(apply_review(outdir, "sub-01_run-01"))
generate_report(os.path.join(outdir, "qc"), [session], outdir=outdir)

#%%
# After ICA
# ---------
#
# Each removed component lowers the rank of the data by one. Beamforming needs
# the rank of the data covariance (see "What should I set ``rank`` to?" in the
# :doc:`FAQ <../faq>`): after MaxFilter and ICA, it is the number of internal
# SSS components minus the number of components removed. ``rank: info`` reads
# only MaxFilter's part, so pass the rank yourself:

print("Rank for the beamformer:", sss_info["nfree"] - len(ica.exclude))

#%%
# What to report
# --------------
#
# Following `Gross et al. (2013) <https://doi.org/10.1016/j.neuroimage.2012.10.001>`__
# and the `COBIDAS MEEG guidelines <https://osf.io/a8dhx/>`__ (`Pernet et al.,
# 2020 <https://doi.org/10.1038/s41593-020-00709-0>`__), report:
#
# - the software and versions, and the ICA algorithm with its settings (and
#   its random seed, so the decomposition can be reproduced);
# - the data the ICA was fitted on: filter, sampling rate, channel types, and
#   how bad segments and channels were left out;
# - the number of components fitted, and how it was chosen;
# - how the artifact components were identified: the automatic measures and
#   thresholds, and whether they were checked by eye;
# - the number of components removed, per artifact type (mean and range over
#   sessions).
#
# The settings used here, for MaxFiltered Elekta/MEGIN data:
#
# ====================  ========================================================
# Before ICA            MaxFilter; bad segments and channels marked
# Fitting copy          1 Hz high-pass, 250 Hz
# Channels              ``meg`` (magnetometers and gradiometers together)
# Components            below the MaxFilter rank, e.g. 60 (without MaxFilter,
#                       40-64)
# Algorithm             Picard, extended Infomax, fixed seed
# Artifact detection    ECG (CTPS), EOG (correlation), then by eye
# Typical removal       heartbeat 1-3, blinks 1-2, eye movements 0-2
# ====================  ========================================================

#%%
# Further reading
# ---------------
#
# - MNE-Python: `Repairing artifacts with ICA
#   <https://mne.tools/stable/auto_tutorials/preprocessing/40_artifact_correction_ica.html>`_
#   and `Removing muscle ICA components
#   <https://mne.tools/stable/auto_examples/preprocessing/muscle_ica.html>`_.
# - FieldTrip: `Cleaning artifacts in MEG data using ICA
#   <https://www.fieldtriptoolbox.org/tutorial/preproc/ica_artifact_cleaning/>`_.
# - `The ICLabel tutorial <https://labeling.ucsd.edu/tutorial/labels>`_ (EEG,
#   but good practice for telling components apart).
#
# References:
#
# - Ablin et al. (2018). `Faster independent component analysis by
#   preconditioning with Hessian approximations <https://arxiv.org/abs/1706.08171>`__. IEEE TSP.
# - Dammers et al. (2008). `Integration of amplitude and phase statistics for
#   complete artifact removal in independent components of neuromagnetic
#   recordings <https://doi.org/10.1109/TBME.2008.926677>`__. IEEE TBME.
# - Gross et al. (2013). `Good practice for conducting and reporting MEG
#   research <https://doi.org/10.1016/j.neuroimage.2012.10.001>`__. NeuroImage.
# - Muthukumaraswamy (2013). `High-frequency brain activity and muscle
#   artifacts in MEG/EEG <https://doi.org/10.3389/fnhum.2013.00138>`__. Frontiers in Human Neuroscience.
# - Pernet et al. (2020). `Issues and recommendations from the OHBM COBIDAS
#   MEEG committee for reproducible EEG and MEG research
#   <https://doi.org/10.1038/s41593-020-00709-0>`__. Nature Neuroscience. The
#   full recommendations are in the `COBIDAS MEEG report
#   <https://osf.io/a8dhx/>`__.
# - Treacher et al. (2021). `MEGnet: automatic ICA-based artifact removal for
#   MEG using spatiotemporal convolutional neural networks
#   <https://doi.org/10.1016/j.neuroimage.2021.118402>`__. NeuroImage.
# - van Es et al. (2025). `osl-ephys: a Python toolbox for the analysis of
#   electrophysiology data <https://doi.org/10.3389/fnins.2025.1522675>`__. Frontiers in Neuroscience.
# - Winkler et al. (2015). `On the influence of high-pass filtering on ICA-based
#   artifact reduction in EEG-ERP <https://doi.org/10.1109/EMBC.2015.7319296>`__. EMBC.
