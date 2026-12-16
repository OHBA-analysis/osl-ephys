"""
Removing eye and heart artifacts with ICA
=========================================

Blinks, eye movements and the heartbeat are the largest artifacts in most MEG
recordings. Independent component analysis (ICA) separates the recording into
components with independent time courses; the artifacts end up in a few of
them, which can be removed from the data.

This tutorial goes through ICA on one MaxFiltered Elekta recording: preparing
the data, choosing the number of components, fitting, finding the artifact
components (automatically, then by eye), removing them and checking the
result. It then runs the same steps as an osl-ephys config, and goes through
the QC report and the review of the components by hand, before a CTF
recording and what to report.

ICA works well for:

- **blinks and eye movements**: large, with a fixed spatial pattern;
- **the heartbeat**: in MEG it is much stronger than in EEG, and spread over
  the whole helmet.

It is a poor tool for:

- **muscle**: many small, focal components, which overlap with brain activity
  in frequency (Muthukumaraswamy, 2013);
- **line noise and the head-position coils (cHPI)**: remove these with a notch
  filter or MaxFilter, rather than spend components on them;
- **sensor jumps and bad channels**: a component on one sensor is a sign of
  bad data; mark the channel or segment bad and fit again.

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
# We use one run of the `Wakeman & Henson (2015)
# <https://doi.org/10.1038/sdata.2015.1>`_ face recognition dataset (`OpenNeuro
# ds000117 <https://openneuro.org/datasets/ds000117>`_, CC-BY 4.0), recorded on
# an Elekta VectorView at the MRC Cognition and Brain Sciences Unit: 102
# magnetometers, 204 planar gradiometers, two EOG channels and an ECG channel.
# The authors MaxFiltered the recordings (signal space separation with head
# movement compensation); versions 1.0.4 to 1.1.0 of the dataset include those
# files, and this is the one we download (about 880 MB).
#
# Participants were asked not to blink while a face was on the screen, but to
# blink during the circle that followed it, so the blinks are time-locked to the
# task. This makes them easy to find, and also means that blinks left in the
# data would not average out of the evoked responses.

import os

import matplotlib.pyplot as plt
import mne
import numpy as np
import pooch

basedir = os.getcwd()

# The MaxFiltered run 1 of subject 1
path = (
    "derivatives/meg_derivatives/sub-01/ses-meg/meg/"
    "sub-01_ses-meg_task-facerecognition_run-01_proc-sss_meg.fif"
)
raw_file = pooch.retrieve(
    "https://openneuro.org/crn/datasets/ds000117/snapshots/1.1.0/files/"
    + path.replace("/", ":"),
    known_hash="sha256:3a875af76d7334039a208ffe07d65a3d365d0510e6b47a76ca31ecd531c30fb1",
    fname=os.path.basename(path),
    path=os.path.join(basedir, "data"),
)

#%%
# Preprocessing before ICA
# ------------------------
#
# The steps before the ICA are those of the :doc:`preprocessing tutorials
# <preprocessing_manual>`, run here with :func:`~osl_ephys.pipeline.run_chain`
# (without ``outdir`` nothing is written, and the data stay in memory):
#
# - The EOG and ECG channels are stored as EEG channels in this dataset:
#   ``EEG061`` is the horizontal EOG, ``EEG062`` the vertical EOG and
#   ``EEG063`` the ECG.
# - Band-pass filter, notch filter for the mains (50 Hz in the UK) and
#   downsample to 250 Hz.
# - Mark bad segments and channels. This matters for ICA: a sensor jump or a
#   burst of noise has so much variance that it takes components for itself.
#   ICA in MNE leaves out the segments annotated ``BAD_`` and the bad channels.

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
# Before removing anything, look at how much the heartbeat and the blinks
# contribute. :func:`mne.preprocessing.create_ecg_epochs` and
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
# over the front of the helmet. Note that in MEG the field pattern of an eye
# source is rotated by 90 degrees compared with EEG, so a blink does not look
# like the frontal blob it is in EEG.

#%%
# How many components?
# --------------------
#
# The number of components can be at most the rank of the data: the number of
# independent signals in it. MaxFilter's signal space separation reconstructs
# the data from a small number of components of the magnetic field, which is
# kept in the recording's processing history:

sss_info = raw.info["proc_history"][0]["max_info"]["sss_info"]
print("Internal SSS components:", sss_info["nfree"])
print("Rank from the info:", mne.compute_rank(raw, rank="info"))

#%%
# Estimating the rank from the data itself needs care. A FIF file stores the
# data as 32-bit floats, and the rounding adds a tiny amount of noise to every
# channel; with its default tolerance, :func:`mne.compute_rank` counts that
# noise as signal and reports full rank. With a relative tolerance the
# estimate is close to MaxFilter's number (a few more, as movement
# compensation changes the reconstruction as the head moves):

meg = raw.copy().pick("meg", exclude="bads").filter(1, None)
print("Default tolerance:", mne.compute_rank(meg, rank=None))
print("Relative tolerance:", mne.compute_rank(meg, rank=None, tol=1e-4, tol_kind="relative"))

#%%
# We use 60 components, a little below the rank. Fewer components merge
# artifacts with other activity; more than the rank makes the fit unstable.
# Without MaxFilter the rank is the number of good channels, and 40 to 64
# components is a common choice for MEG.
#
# ICA also needs enough data. A rule of thumb from the EEG community, not a
# tested one, asks for at least 20 times the square of the number of
# components, in samples. The fit leaves out the bad segments:

n_components = 60
n_good = raw.get_data(picks="meg", reject_by_annotation="omit").shape[1]
print(f"{n_good} good samples ({n_good / raw.info['sfreq'] / 60:.1f} min); "
      f"the rule of thumb asks for {20 * n_components ** 2}")

#%%
# Fitting the ICA
# ---------------
#
# Slow drifts break the assumptions of ICA, so it is fitted on a copy of the
# data high-pass filtered at 1 Hz (Winkler et al., 2015; MNE-Python recommends
# the same). The components found are then removed from the data filtered at
# 0.5 Hz: ICA is a linear transformation, so it can be applied to data filtered
# differently from the data it was fitted on.
#
# Of the algorithms in :class:`mne.preprocessing.ICA`, Picard (Ablin et al.,
# 2018) converges more reliably than FastICA, the default. With
# ``ortho=False, extended=True`` it computes extended Infomax, which also
# separates sub-Gaussian sources. Fix the seed so the decomposition can be
# reproduced, together with any list of components chosen by hand.
#
# The magnetometers and gradiometers are fitted together: MNE scales each
# channel type to unit variance before the decomposition.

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
# magnetometers and the gradiometers (for each pair of gradiometers, the root
# mean square of the two):

ica.plot_components(ch_type="mag", nrows=6, ncols=10)
ica.plot_components(ch_type="grad", nrows=6, ncols=10)

#%%
# Finding the artifact components automatically
# ---------------------------------------------
#
# A first pass compares each component's time course with the ECG and EOG
# channels:
#
# - :meth:`~mne.preprocessing.ICA.find_bads_ecg` with ``method="ctps"`` (cross-
#   trial phase statistics, Dammers et al., 2008) measures how consistent the
#   phase of a component is across heartbeats, in the 8-16 Hz band of the QRS
#   complex. The default threshold is 0.3.
# - :meth:`~mne.preprocessing.ICA.find_bads_eog` correlates each component with
#   each EOG channel, filtered at 1-10 Hz. We use an absolute correlation above
#   0.35, as osl-ephys's ``ica_autoreject`` does.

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
# depends on the quality of the ECG and EOG recordings, and can flag many
# components when its threshold is too low: in the osl-ephys paper, the
# automatic labeling flagged 27 components as EOG in one session, most of them
# spurious (van Es et al., 2025). Always check the components by eye.
#
# Without ECG or EOG channels, ``find_bads_ecg`` builds a synthetic ECG from
# the magnetometers, and ``find_bads_eog`` can use a frontal MEG channel in
# place of the EOG (it then also picks up frontal brain activity). MEGnet
# (Treacher et al., 2021), in mne-icalabel, labels MEG components with a
# classifier; it was trained on CTF and 4D data and uses the magnetometers
# only, so on Elekta data treat its labels as a second opinion.

#%%
# Checking the components by eye
# ------------------------------
#
# Look at four things for each candidate, and for each of the first 20 or so
# components, where the large artifacts are:
#
# 1. **The maps**, for both sensor types.
# 2. **The time course**, next to the ECG and EOG channels.
# 3. **The spectrum.**
# 4. **The component locked to the heartbeats or blinks**: an artifact
#    component shows the same deflection on every event.
#
# :meth:`~mne.preprocessing.ICA.plot_properties` shows the map, an image of the
# component across segments, their average, the spectrum and the variance:

candidates = sorted(set(ecg_components + eog_components))
ica.plot_properties(raw, picks=candidates)

#%%
# The ECG-locked and blink-locked averages of every component show which ones
# follow the artifacts, including those below the automatic thresholds:

ica.plot_sources(ecg_epochs.average(), title="Components, heartbeat-locked")
ica.plot_sources(eog_epochs.average(), title="Components, blink-locked")

#%%
# To go through the components one by one and label them by hand, use
# osl-ephys's review window (see :ref:`ica-review` below).

#%%
# What the components look like
# -----------------------------
#
# Each figure below shows one component of this recording: the magnetometer
# and gradiometer maps, the spectrum, the average locked to the heartbeats and
# the blinks, and 20 s of its time course under the ECG, vertical EOG and
# horizontal EOG.
#
# **Blinks** (ICA000)
#
# .. image:: ../images/ica_gallery/blink.png
#    :width: 100%
#
# - Map: strongest over the eyes, with opposite polarity on the left and
#   right in the magnetometers: the 90-degree rotation of MEG compared with
#   EEG.
# - Time course: large, brief deflections a few seconds apart, flat in
#   between; each one under a blink in the vertical EOG.
# - Blink-locked average: one large deflection, the same on every blink.
# - Spectrum: most of the power at low frequencies.
# - Usually one of the first components.
#
# **Heartbeat** (ICA001)
#
# .. image:: ../images/ica_gallery/heartbeat.png
#    :width: 100%
#
# - Map: a large field across the whole helmet, changing polarity from one
#   side to the other (a deep, distant source), strongest in the
#   magnetometers.
# - Time course: a sharp spike under each R peak of the ECG, about once a
#   second.
# - R-peak-locked average: the spike at 0 s, then a slower wave at about
#   0.3 s (the T wave).
# - Spectrum: power spread over a broad band, from the sharp shape of each
#   beat.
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
# - Map: a dipolar pattern, here over the top and back of the head.
# - Time course: oscillations that wax and wane, not locked to the ECG or
#   the EOG.
# - Spectrum: a peak in the alpha band (here 11 Hz).
# - Most components look like this one, or like noise: leave them in.
#
# **Muscle** (ICA016)
#
# .. image:: ../images/ica_gallery/muscle.png
#    :width: 100%
#
# - Map: focal, at the edge of the helmet; here over the right temporal
#   muscle.
# - Time course: high-frequency activity, continuous or in bursts.
# - Spectrum: flat up to high frequencies, with no alpha peak.
# - Removing muscle components is optional: there are often many, each small,
#   and they overlap with high-frequency brain activity.
#
# **Horizontal eye movements** (ICA002 of the CTF recording in the
# :ref:`CTF section <ica-ctf>`)
#
# This participant kept their eyes on the fixation cross, and no component
# follows the horizontal EOG. The CTF recording below has one:
#
# .. image:: ../images/ica_gallery/eye_movement.png
#    :width: 100%
#
# - Map: one polarity across the front of the helmet. This is the 90-degree
#   rotation again: the MEG map of a horizontal eye movement looks like the
#   EEG map of a blink, and the MEG map of a blink like the EEG map of a
#   horizontal eye movement.
# - Time course: steps, each under a step of the horizontal EOG with the
#   opposite sign, rather than the brief deflections of blinks.
# - Correlation with the horizontal EOG (filtered at 1-10 Hz, as
#   ``find_bads_eog`` does): 0.89.
#
# **A bad sensor** gives a component whose map is one sensor or a few
# neighbors, with steps or spikes in its time course. Do not just remove the
# component: mark the channel or segment bad and fit the ICA again.

#%%
# Removing the components and checking the result
# -----------------------------------------------
#
# Once the list is final, set ``ica.exclude`` and apply the ICA, which removes
# those components from the data. The ICA is applied to a copy here, so the
# data before and after can be compared.

# Here the checks confirm the automatic candidates: one blink component and
# two heartbeat components
ica.exclude = candidates
clean = ica.apply(raw.copy())

#%%
# Check that the artifacts are gone and that the brain signal is not. First the
# averages around the heartbeats and the blinks, before and after:

ica.plot_overlay(ecg_epochs.average(), exclude=ica.exclude)
ica.plot_overlay(eog_epochs.average(), exclude=ica.exclude)

#%%
# The same as a number: the strength of the field (its standard deviation
# over the magnetometers) at the peak of each artifact, after cleaning, as a
# fraction of before:

for name, evoked in (("heartbeat", ecg_epochs.average()), ("blink", eog_epochs.average())):
    before = evoked.get_data(picks="mag").std(axis=0)
    after = ica.apply(evoked.copy(), exclude=ica.exclude).get_data(picks="mag").std(axis=0)
    peak = np.argmax(before)
    print(f"{name}: {after[peak] / before[peak]:.0%} of the field left at its peak")

#%%
# The fraction of the variance of the data that the removed components
# explain, per sensor type, is the size of the artifacts. The heartbeat is
# strong in the magnetometers, so here it is large there. Compare it across
# sessions: a session where it is much larger than in the others is worth a
# look, as brain activity may have gone with the artifacts.

print(ica.get_explained_variance_ratio(raw, components=ica.exclude))

#%%
# The spectra before and after differ most at low frequencies, where the
# blinks and the heartbeat have most of their power; the heartbeat's sharp
# peaks also have some power at higher frequencies. The alpha peak (about
# 10 Hz) should be unchanged:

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
# Finally, the evoked response to the faces. The early response (the M170, at
# about 170 ms) should be unchanged. As the blinks are locked to the task, they
# also add to the average, and removing them changes its later part:

for data, label in ((raw, "before ICA"), (clean, "after ICA")):
    epochs = mne.Epochs(
        data, events, event_id=dataset["event_id"], tmin=-0.2, tmax=1.5, picks="mag"
    )
    epochs[["famous", "unfamiliar"]].average().plot(titles=f"Faces, {label}")

#%%
# How many components to remove
# -----------------------------
#
# There is no fixed number, but in MEG it is usually 1-3 components for the
# heartbeat, 1-2 for blinks and 0-2 for eye movements. Needing many more is a
# sign that something else is wrong: bad channels or segments left in the
# data, too few components, or a threshold that is too low. Each component
# removed also removes some brain activity; removing too many, especially
# frontal ones, removes signal of interest.

#%%
# ICA in an osl-ephys pipeline: the report and the review
# --------------------------------------------------------
#
# For a study, ICA is part of the preprocessing config. Two steps do what we
# did above:
#
# - ``ica_raw`` fits the ICA, on a copy of the data high-pass filtered at
#   ``l_freq`` (1 Hz by default). It takes the same options as
#   :class:`mne.preprocessing.ICA`. Its default method is FastICA, so ask for
#   Picard explicitly.
# - ``ica_autoreject`` labels the ECG and EOG components with ``find_bads_ecg``
#   (CTPS) and ``find_bads_eog`` (correlation above 0.35). With
#   ``apply: false`` the components are only labeled, not removed, so that
#   they can be checked first.
#
# The labels are saved in the session's ICA file, next to its preprocessed
# data. The QC report then shows what was found, the review window corrects
# the labels, and ``osl-ephys ica apply`` removes the labeled components.
#
# Running the config
# ^^^^^^^^^^^^^^^^^^
#
# We add the two steps to the config above and run it on the same recording,
# this time writing the outputs: :func:`~osl_ephys.pipeline.run_chain` with an
# ``outdir`` saves the preprocessed data, the ICA and the QC figures, and
# :func:`~osl_ephys.report.generate_report` makes the report from them. For a
# study, :func:`~osl_ephys.pipeline.run_batch` does both for every session (see
# the :doc:`batch preprocessing tutorial <preprocessing_batch>`).

from osl_ephys.report import generate_report

ica_config = config + """
  - ica_raw: {picks: meg, n_components: 60, method: picard,
              fit_params: {ortho: false, extended: true}, max_iter: 1000,
              random_state: 42}
  - ica_autoreject: {apply: false}
"""
outdir = os.path.join(basedir, "ica_run")
session = {"id": "sub-01_run-01", "raw_file": raw_file}
run_chain(ica_config, session, outdir=outdir, qc_dir=os.path.join(outdir, "qc"),
          random_seed=42, overwrite=True)
generate_report(os.path.join(outdir, "qc"), [session], outdir=outdir)

#%%
# The fit uses the same data and settings as the one above, so it finds the
# same components: ``ica_autoreject`` labels ICA000 (blinks) and ICA001 and
# ICA014 (the heartbeat).
#
# Reading the report
# ^^^^^^^^^^^^^^^^^^
#
# Open ``ica_run/qc/report.html`` in a web browser and click the ``preproc``
# stage. The table lists the sessions, and the tabs on the right show the QC of
# the selected one. The **Summary** tab has the number of components labeled
# and the heart and blink rates from the ECG and EOG:
#
# .. image:: ../images/ica_report/summary.png
#    :width: 100%
#
# "3 of 60 components rejected" means labeled: with ``apply: false`` they are
# still in the data.
#
# The **Artifacts** tab has the evidence for each label:
#
# .. image:: ../images/ica_report/artifacts.png
#    :width: 100%
#
# Go through it from the top:
#
# 1. **Why each component was rejected**: the measure that flagged it.
# 2. **The scores of every component** with the thresholds. Look for
#    components just below a threshold (a second heartbeat component often
#    is), and labeled ones only just above it.
# 3. **Each labeled component**: its maps, spectrum, time course over the
#    whole recording and 10 s around its largest deflection. Each should look
#    like its label (compare with the gallery above): a blink component
#    frontal, with large, brief deflections; a heartbeat component spread
#    over the helmet, with a spike once a second. A component with an alpha
#    peak, or a map like brain activity, should not be labeled.
# 4. **The EOG and ECG channels**, with the blinks and heartbeats detected in
#    them. The labels depend on these channels: if blinks or beats are
#    missed (no tick), or a channel is flat or noisy, check the components
#    by eye whatever the labels say.
#
# Here the labels are right: ICA000 is the blink component, and ICA001 and
# ICA014 the heartbeat.
#
# With many sessions, the table helps find the ones to check first. Its
# columns include the number of components labeled (**ICA rejected**), of
# them for the heart (**ICA heart**) and the eyes (**ICA eye**), and the heart
# and blink rates; click a column to sort by it. **Needs attention** shows
# only the flagged sessions: those with many more components labeled than
# the others, or a heart rate outside 40-120 beats per minute. Also check
# the sessions with no heartbeat component: in MEG the heartbeat usually
# has one, so it was probably missed.
#
# .. _ica-review:
#
# Correcting the labels in the review window
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# To check every component, add a missed one or remove a wrong label, open
# the session's ICA in the review window. It is interactive, so run it in a
# terminal:
#
# .. code-block:: shell
#
#     osl-ephys ica review ica_run sub-01_run-01
#
# .. image:: ../images/ica_report/review_window.png
#    :width: 100%
#
# The EOG and ECG channels are at the top, then the time courses of the
# components, with the gradiometer (root mean square of each pair) and
# magnetometer maps of each on the left. Labeled components are colored by
# their label: here ICA000 as eye (blue) and ICA001 as heart (orange).
#
# - **Up/down arrows**: move through the components. **Left/right**: move in
#   time. **Page up/down**: show more or fewer components. **Home/End**:
#   shorten or lengthen the time shown. **?** (or the Help button): all the
#   keys.
# - **Click a time course** to mark the component as an artifact, and click
#   it again to unmark it. Unmarking an automatically labeled component
#   removes its label.
# - After marking a component, press a **number key** to say what it is:
#   1 eye (EOG), 2 heart (ECG), 3 muscle (EMG), 4 hardware, 5 other. A
#   component marked without a number is labeled "unknown". Pressing another
#   number replaces the label.
# - **Close the window** to save the labels in the session's ICA file.
#
# Nothing is removed from the data yet. ``--reject all`` removes all the
# labeled components when the window is closed, and ``--reject manual`` only
# those labeled in this review.
#
# The same from Python, for a session of a run:
#
# .. code-block:: python
#
#     from osl_ephys.preproc.ica import review_gui
#
#     review_gui("ica_run", "sub-01_run-01")
#
# There is also a review in the web browser, with a page for each component,
# made by the ``manual_ica`` step and served by ``osl-ephys ica review
# --browser``; the :doc:`manual ICA tutorial <preprocessing_manual-ica>`
# shows it for EEG.
#
# Removing the labeled components
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# ``osl-ephys ica apply ica_run`` removes the labeled components from the
# preprocessed data of every session of the run with an ICA (or of the
# sessions named after the output directory). It overwrites the preprocessed
# file, records the removal in the data, and updates the session's QC; make
# the report again to see it. From Python:

from osl_ephys.preproc.ica import apply_review

print(apply_review(outdir, "sub-01_run-01"))
generate_report(os.path.join(outdir, "qc"), [session], outdir=outdir)

#%%
# Then check the result as in "Removing the components and checking the
# result" above, on the cleaned file
# (``ica_run/preproc/sub-01_run-01/sub-01_run-01_preproc-raw.fif``).

#%%
# .. _ica-ctf:
#
# CTF data
# --------
#
# CTF data go through the same steps. We use a resting-state recording from
# the Open MEG Archive (OMEGA; Niso et al., 2016), `OpenNeuro ds000247
# <https://openneuro.org/datasets/ds000247>`_ (CC0): 10 minutes with the eyes
# open, on a 275-channel CTF system at the Montreal Neurological Institute,
# with an ECG and vertical and horizontal EOG channels. A CTF recording is a
# folder (``.ds``) of several files; the download is about 1.7 GB. As the
# dataset asks: this data was obtained from the OpenNeuro database; its
# accession number is ds000247.

ds_dir = "sub-0002/ses-01/meg/sub-0002_ses-01_task-rest_run-01_meg.ds/"
stem = "sub-0002_ses-01_task-rest_run-01_meg"
ctf_checksums = {
    "ClassFile.cls": "0e0b83b556348fc74685ac4e6642bfd8",
    "default.de": "9351b850c3fee58507ab8e867a048ff3",
    "params.dsc": "b216be2bbeb2078e87aa9e8779d8147e",
    "processing.cfg": "4b706130c26b6f96675a663855de5594",
    f"{stem}.acq": "534e2efc9697ee6380bd3ed24799a8d5",
    f"{stem}.hc": "feb3b5e26b404a28f0bf6689612f8d62",
    f"{stem}.hist": "2dcedc7ede6a3bf9c1631163f46f6736",
    f"{stem}.infods": "122d97b73f2c525589739a7d650cd2c4",
    f"{stem}.newds": "6266bee12d66a4743b4947084c25ad26",
    f"{stem}.res4": "e8c25c6ddf1213f5755d0535b871ce88",
    f"{stem}.meg4": "93a05aed0f6bda244131fbec2782fa24",
}
ctf_file = os.path.join(basedir, "data", f"{stem}.ds")
for name, md5 in ctf_checksums.items():
    pooch.retrieve(
        "https://openneuro.org/crn/datasets/ds000247/snapshots/1.0.2/files/"
        + (ds_dir + name).replace("/", ":"),
        known_hash=f"md5:{md5}",
        fname=name,
        path=ctf_file,
    )

#%%
# The differences from the Elekta recording:
#
# - The axial gradiometers have the type ``mag`` in MNE, so the ICA uses
#   ``picks: mag``; the reference channels are left out (``ref_meg: false``
#   for the bad segment and channel steps; the ICA leaves them out by
#   default).
# - Here the ECG and EOG channels are called ``ECG``, ``VEOG`` and ``HEOG``,
#   and stored as EEG channels; the names differ between sites.
# - The mains is at 60 Hz in North America.
# - The data are not MaxFiltered, so the rank is the number of good
#   channels (270 here). We use 40 components: 40-64 is common for MEG
#   without MaxFilter.
# - CTF recordings are usually saved with third-order synthetic gradiometry
#   (compensation grade 3). An ICA must be applied to data with the
#   compensation grade it was fitted on; MNE raises an error otherwise.
# - Sensor jumps (SQUID jumps) are more common in CTF data: the bad segment
#   detection in ``diff`` mode finds them, and they must be marked before
#   the fit.

ctf_config = """
preproc:
  - set_channel_types: {ECG: ecg, VEOG: eog, HEOG: eog}
  - filter: {l_freq: 0.5, h_freq: 125, method: iir, iir_params: {order: 5, ftype: butter}}
  - notch_filter: {freqs: 60 120}
  - resample: {sfreq: 250}
  - bad_segments: {segment_len: 500, picks: mag, ref_meg: false}
  - bad_segments: {segment_len: 500, picks: mag, ref_meg: false, mode: diff}
  - bad_channels: {picks: mag, ref_meg: false, significance_level: 0.1}
  - ica_raw: {picks: mag, n_components: 40, method: picard,
              fit_params: {ortho: false, extended: true}, max_iter: 1000,
              random_state: 42}
  - ica_autoreject: {apply: false}
"""
ctf = run_chain(ctf_config, ctf_file, random_seed=42)
ctf_raw, ctf_ica = ctf["raw"], ctf["ica"]
print("Compensation grade:", ctf_raw.compensation_grade)
print("Labeled components:", sorted(ctf_ica.exclude))
ctf_ica.plot_components(picks=range(20), nrows=4, ncols=5)

#%%
# ``ica_autoreject`` labels four components: two for the eyes, found by their
# correlation with the vertical (ICA000) and horizontal (ICA002) EOG, and two
# for the heartbeat (ICA015 and ICA029).
#
# **Blinks** (ICA000). As in the Elekta recording, the map has opposite
# polarity over the two eyes:
#
# .. image:: ../images/ica_gallery/ctf_blink.png
#    :width: 100%
#
# **Heartbeat** (ICA015). A field across the whole helmet, and a spike at each
# R peak followed by the T wave; ICA029 is a second, weaker one:
#
# .. image:: ../images/ica_gallery/ctf_heartbeat.png
#    :width: 100%
#
# The eye movement component, ICA002, is in the gallery above. In the
# report and the review window, a CTF session looks like an Elekta one, with
# one map (``mag``) for each component.

#%%
# After ICA
# ---------
#
# Each removed component lowers the rank of the data by one. Beamforming needs
# the rank of the data covariance (see "What should I set ``rank`` to?" in the
# :doc:`FAQ <../faq>`): after MaxFilter and ICA, it is the
# number of internal SSS components minus the number of components removed.
# ``rank: info`` reads only MaxFilter's part, so pass the rank yourself; osl-ephys
# raises an error if it is above the rank of the data.

print("Rank for the beamformer:", sss_info["nfree"] - len(ica.exclude))

#%%
# What to report
# --------------
#
# Following Gross et al. (2013) and the COBIDAS-MEEG guidelines (Pernet et al.,
# 2020), report:
#
# - the software and versions, and the ICA algorithm with its settings and
#   seed;
# - the data the ICA was fitted on: filter, sampling rate, channel types, and
#   how bad segments and channels were left out;
# - how the number of components was chosen, and the number fitted;
# - how the artifact components were identified: the automatic measures and
#   thresholds, and whether they were checked by eye;
# - the number of components removed, per artifact type (mean and range over
#   sessions).
#
# Recommended settings
# ^^^^^^^^^^^^^^^^^^^^
#
# ========================  ================================  ================================
# Setting                   Elekta/MEGIN (after MaxFilter)    CTF
# ========================  ================================  ================================
# Before ICA                MaxFilter; bad segments           Compensation grade 3; bad
#                                                             segments, sensor jumps, bad
#                                                             channels
# Fitting copy              1 Hz high-pass, 250 Hz            1 Hz high-pass, 250 Hz
# Channels                  ``meg`` (mag and grad together)   ``mag`` (the axial gradiometers)
# Components                below the MaxFilter rank, e.g.    40-64
#                           60
# Algorithm                 Picard, extended Infomax, fixed   Picard, extended Infomax, fixed
#                           seed                              seed
# Artifact detection        ECG (CTPS), EOG (correlation),    ECG (CTPS), EOG (correlation),
#                           then by eye                       then by eye; MEGnet as a second
#                                                             opinion
# Typical removal           heartbeat 1-3, blinks 1-2, eye    heartbeat 1-3, blinks 1-2, eye
#                           movements 0-2                     movements 0-2
# ========================  ================================  ================================

#%%
# Further reading
# ---------------
#
# Tutorials:
#
# - MNE-Python: `Repairing artifacts with ICA
#   <https://mne.tools/stable/auto_tutorials/preprocessing/40_artifact_correction_ica.html>`_,
#   `Overview of artifact detection
#   <https://mne.tools/stable/auto_tutorials/preprocessing/10_preprocessing_overview.html>`_,
#   `Signal-space separation (SSS) and Maxwell filtering
#   <https://mne.tools/stable/auto_tutorials/preprocessing/60_maxwell_filtering_sss.html>`_,
#   `Repairing artifacts with SSP
#   <https://mne.tools/stable/auto_tutorials/preprocessing/50_artifact_correction_ssp.html>`_
#   and `Removing muscle ICA components
#   <https://mne.tools/stable/auto_examples/preprocessing/muscle_ica.html>`_.
# - FieldTrip: `Cleaning artifacts in MEG data using ICA
#   <https://www.fieldtriptoolbox.org/tutorial/preproc/ica_artifact_cleaning/>`_
#   (CTF data).
# - Brainstorm: `Artifact cleaning with SSP
#   <https://neuroimage.usc.edu/brainstorm/Tutorials/ArtifactsSsp>`_, with clear
#   examples of blink and heartbeat fields.
# - `The ICLabel tutorial <https://labeling.ucsd.edu/tutorial/labels>`_ (EEG,
#   but good practice for telling components apart).
# - `mne-icalabel <https://mne.tools/mne-icalabel/stable/index.html>`_, for MEGnet.
# - Mike X Cohen's lecture `Independent components analysis for removing
#   artifacts <https://www.youtube.com/watch?v=AKCK7DXa0gY>`_.
#
# Papers:
#
# - Gross et al. (2013). Good practice for conducting and reporting MEG
#   research. NeuroImage. https://doi.org/10.1016/j.neuroimage.2012.10.001
# - Pernet et al. (2020). Issues and recommendations from the OHBM COBIDAS
#   MEEG committee. Nature Neuroscience. https://doi.org/10.1038/s41593-020-00709-0
# - Jas et al. (2018). A reproducible MEG/EEG group study with the MNE software.
#   Frontiers in Neuroscience. https://doi.org/10.3389/fnins.2018.00530
# - Winkler et al. (2015). On the influence of high-pass filtering on ICA-based
#   artifact reduction in EEG-ERP. EMBC. https://doi.org/10.1109/EMBC.2015.7319296
# - Ablin et al. (2018). Faster independent component analysis by
#   preconditioning with Hessian approximations (Picard). IEEE TSP.
#   https://arxiv.org/abs/1706.08171
# - Dammers et al. (2008). Integration of amplitude and phase statistics for
#   complete artifact removal in independent components of neuromagnetic
#   recordings. IEEE TBME. https://doi.org/10.1109/TBME.2008.926677
# - Treacher et al. (2021). MEGnet: automatic ICA-based artifact removal for
#   MEG using spatiotemporal convolutional neural networks. NeuroImage.
#   https://doi.org/10.1016/j.neuroimage.2021.118402
# - Muthukumaraswamy (2013). High-frequency brain activity and muscle
#   artifacts in MEG/EEG. Frontiers in Human Neuroscience.
#   https://doi.org/10.3389/fnhum.2013.00138
# - Niso et al. (2016). OMEGA: the Open MEG Archive. NeuroImage.
#   https://doi.org/10.1016/j.neuroimage.2015.04.028
# - Carl et al. (2012). The saccadic spike artifact in MEG. NeuroImage.
#   https://doi.org/10.1016/j.neuroimage.2011.09.020
# - Haumann et al. (2016). Comparing the performance of popular MEG/EEG
#   artifact correction methods in an evoked-response study. Computational
#   Intelligence and Neuroscience. https://doi.org/10.1155/2016/7489108
# - van Es et al. (2025). osl-ephys: a Python toolbox for the analysis of
#   electrophysiology data. Frontiers in Neuroscience.
#   https://doi.org/10.3389/fnins.2025.1522675
