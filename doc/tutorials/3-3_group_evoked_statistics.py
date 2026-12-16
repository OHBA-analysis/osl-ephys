"""
Group statistics of evoked responses
====================================

Do faces evoke a larger response than scrambled faces, where in the brain, and
when? We answer this over the 16 subjects of the `Wakeman & Henson (2015)
<https://www.nature.com/articles/sdata20151>`_ dataset with two levels of
general linear model (GLM):

- a **first-level** GLM for each subject, over their trials, estimates the
  response to each type of picture;
- a **group-level** GLM, over the subjects, tests whether the difference
  between them is consistent from person to person.

The steps are:

1. Downloading the data
2. The first-level GLMs
3. The group GLM
4. A permutation test
5. The response in one parcel
6. The same GLMs in a config

1. Downloading the data
***********************

We start from parcel time courses made as in the :doc:`previous tutorial on
this dataset <2-3_source_reconstruction_batch>`, but for all 16 subjects and
their 6 runs: preprocessed, source reconstructed into 52 parcels, sign
flipped, and epoched from -0.2 to 0.5 s around the trigger of each picture.
:py:func:`osl_ephys.datasets.osf` downloads them the first time (about 450 MB)
and returns the folder they are in, with a file per run.
"""

import matplotlib.pyplot as plt
import mne
import numpy as np

from osl_ephys import datasets

data_dir = datasets.osf("wakeman_henson_group")

subjects = [f"sub-{s:02d}" for s in range(1, 17)]
runs = [f"run-{r:02d}" for r in range(1, 7)]

epochs = mne.read_epochs(data_dir / "sub-01_run-01-epo.fif")
print(epochs)

#%%
# 2. The First-Level GLMs
# ***********************
#
# There are three types of picture: famous faces, unfamiliar faces and
# scrambled faces, each shown for the first time, again immediately, or again
# later. The design has a regressor per type, which is 1 for its trials and 0
# for the others, so its parameter estimate is the mean response to that type.
#
# Two contrasts combine them: ``Mean``, the average response to a picture, and
# ``Faces > Scrambled``, the mean of the two types of face minus the scrambled
# faces.

import glmtools as glm

design_config = glm.design.DesignConfig()
design_config.add_regressor(name="Famous", rtype="Categorical", codes=[5, 6, 7])
design_config.add_regressor(name="Unfamiliar", rtype="Categorical", codes=[13, 14, 15])
design_config.add_regressor(name="Scrambled", rtype="Categorical", codes=[17, 18, 19])
design_config.add_contrast(
    name="Mean", values={"Famous": 1 / 3, "Unfamiliar": 1 / 3, "Scrambled": 1 / 3}
)
design_config.add_contrast(
    name="Faces > Scrambled", values={"Famous": 1 / 2, "Unfamiliar": 1 / 2, "Scrambled": -1}
)

#%%
# Before fitting, the epochs of each subject need three things:
#
# - **The runs joined**, so that there is one GLM per subject, over about 850
#   trials.
# - **The time axis shifted**. In this dataset a picture appears on the screen
#   34 ms after its trigger.
# - **A baseline correction**: subtracting the mean of the 200 ms before the
#   picture. We do it ourselves, because MNE's ``apply_baseline`` leaves
#   ``misc`` channels, which is what parcels are stored as, unchanged and does
#   not say so.
#
# :py:func:`~osl_ephys.glm.glm_epochs.glm_epochs` then fits the GLM separately to each
# parcel and time point.

from osl_ephys.glm import glm_epochs


def load_subject(subject):
    epochs = mne.concatenate_epochs(
        [mne.read_epochs(data_dir / f"{subject}_{run}-epo.fif", verbose=False) for run in runs],
        on_mismatch="ignore",  # the head position differs between runs
        verbose=False,
    )
    epochs.shift_time(-0.034)
    before = (epochs.times >= -0.2) & (epochs.times < 0)
    return epochs.apply_function(
        lambda x: x - x[..., before].mean(axis=-1, keepdims=True),
        picks="misc",
        channel_wise=False,
    )


first_levels = []
for subject in subjects:
    epochs = load_subject(subject)
    first_levels.append(glm_epochs(design_config, epochs))
    print(f"{subject}: {len(epochs)} epochs")

#%%
# The design matrix of the last subject has a row per trial and a column per
# regressor, with the contrasts below:

fig = first_levels[-1].design.plot_summary()

#%%
# 3. The Group GLM
# ****************
#
# The group GLM takes each subject's contrast estimates (COPEs) as its data:
# 16 observations for each parcel and time point. Without a design of our own,
# :py:func:`~osl_ephys.glm.glm_epochs.group_glm_epochs` fits their mean, so the t-statistic
# is that of a one-sample t-test: the mean over subjects divided by its
# standard error, which comes from how much the *subjects* differ.
#
# This is what lets us say something about people in general. With the 96 runs
# as observations instead, the error would come from how much the runs of the
# same person differ. The t-statistics would be much larger, but they would
# only tell us about these 16 people.

from osl_ephys.glm import group_glm_epochs

group = group_glm_epochs(first_levels)

print("copes: (group contrasts, first-level contrasts, parcels, times) =", group.model.copes.shape)
print("first-level contrasts:", group.fl_contrast_names)

#%%
# Averaging over subjects only makes sense if a parcel has the same sign in
# every subject. The sign of a parcel time course is arbitrary after source
# reconstruction, which is why the data were sign flipped. The overall sign of
# each parcel is still arbitrary: whether a response goes up or down, and the
# sign of its t-statistic, has no meaning on its own.
#
# Let's plot the t-statistics of the mean response, a line per parcel:

group.plot_joint_contrast(gcontrast=0, fcontrast=0, metric="tstats")
plt.show()

#%%
# The largest response is about 180 ms after the picture. But look at the
# lines that already move away from zero at or before 0 s, when the picture
# has only just appeared and no response could have reached the brain. There are
# two reasons:
#
# - a small artifact of the trigger itself, 34 ms before the picture;
# - slow drifts, as people anticipate the next picture.
#
# Both are tiny, but so similar from person to person that their t-statistics
# are large. A comparison with the baseline picks up anything that is
# time-locked to the trial, not only the response to the picture. Both are also
# the same whatever the picture, so they cancel in a contrast *between*
# pictures. That is one reason to test a difference between conditions:

group.plot_joint_contrast(gcontrast=0, fcontrast=1, metric="tstats")
plt.show()

#%%
# 4. A Permutation Test
# *********************
#
# We have a t-statistic for each of 52 parcels and 176 time points, so some will
# be large by chance. A max-statistic permutation test corrects for this. If
# faces and scrambled faces evoked the same response, the sign of each subject's
# difference would be arbitrary. So we flip the signs of a random set of
# subjects, refit the group GLM, and keep the largest absolute t-statistic over
# all parcels and times. Repeating this gives the distribution of the largest
# t-statistic when there is no effect, and its 95th percentile is the threshold
# for p < 0.05, corrected for all the parcels and times.
#
# We test the period from 50 to 300 ms, where we expect the response to a face.
# A shorter period has a lower threshold, but it has to be chosen before looking
# at the results.

from osl_ephys.glm import SensorMaxStatPerm

tmin, tmax = 0.05, 0.3
permutation = SensorMaxStatPerm(
    group, gl_con=0, fl_con=1, nperms=1000, tmin=tmin, tmax=tmax
)
threshold = permutation.perms.get_thresh(95)
print(f"Threshold for p < 0.05: |t| > {threshold:.2f}")

permutation.plot_sig_clusters(95)
plt.show()

#%%
# The grey bands mark the significant times. Which parcels are these?
# :py:func:`~osl_ephys.parcellation.parcellation.parcel_centers` gives the MNI coordinates of
# the parcels.

from osl_ephys.parcellation import parcel_centers

centers = parcel_centers("atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz")

times = group.times
tested = (times >= tmin) & (times <= tmax)
tstats = group.model.tstats[0, 1]
for parcel in np.flatnonzero(np.any(np.abs(tstats[:, tested]) > threshold, axis=1)):
    peak = np.flatnonzero(tested)[np.abs(tstats[parcel, tested]).argmax()]
    print(
        f"parcel {parcel} at MNI {np.round(centers[parcel])}: "
        f"t = {tstats[parcel, peak]:.1f} at {1000 * times[peak]:.0f} ms"
    )

#%%
# There are two (your threshold will vary a little, as the permutations are
# random):
#
# - A parcel on the underside of the right occipital and temporal lobes, which
#   includes the fusiform gyrus, at about 165 ms. This is the well-known M170
#   response to faces, and where it is expected.
# - A parcel in the left medial frontal cortex, at about 290 ms.
#
# The test says that there is an effect at these parcels and times. It does not
# say that there is none at the others, nor when the effect starts and ends: the
# threshold is strict, and only the peaks get above it.
#
# 5. The Response in One Parcel
# *****************************
#
# T-statistics hide the size and shape of a response, so always look at the
# responses themselves. On the left is the mean response over subjects to each
# type of picture in the first of these parcels, and on the right the difference
# in each subject.

parcel = 2

betas = np.array([first_level.model.betas[:, parcel] for first_level in first_levels])
difference = np.array([first_level.model.copes[1, parcel] for first_level in first_levels])

fig, axes = plt.subplots(ncols=2, figsize=(11, 4), sharex=True)
for i, name in enumerate(["Famous", "Unfamiliar", "Scrambled"]):
    mean = betas[:, i].mean(axis=0)
    error = betas[:, i].std(axis=0, ddof=1) / np.sqrt(len(subjects))
    axes[0].plot(times, mean, label=name)
    axes[0].fill_between(times, mean - error, mean + error, alpha=0.2)
axes[0].legend()
axes[0].set_title("Response to each type (mean and standard error)")
axes[1].plot(times, difference.T, color="grey", linewidth=0.6)
axes[1].plot(times, difference.mean(axis=0), color="black", linewidth=2)
axes[1].set_title("Faces - scrambled, per subject")
for ax in axes:
    ax.axvline(0, color="black", linestyle="--")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Parcel time course (a.u.)")
fig.tight_layout()
plt.show()

#%%
# 6. The Same GLMs in a Config
# ****************************
#
# Both levels can also be stages of the pipeline, so that ``run_batch`` goes
# from the raw recordings to the group statistics. These are the last stages of
# the `Wakeman-Henson example
# <https://github.com/OHBA-analysis/osl-ephys/tree/main/examples/wakeman_henson>`_:
#
# .. code-block:: yaml
#
#    - preproc:
#        name: stats
#        steps:
#          - find_events: {min_duration: 0.005}
#          - epochs: {tmin: -0.2, tmax: 0.3}
#          - glm_add_regressor: {name: famous, rtype: Categorical, codes: [5 6 7]}
#          - glm_add_regressor: {name: unfamiliar, rtype: Categorical, codes: [13 14 15]}
#          - glm_add_regressor: {name: scrambled, rtype: Categorical, codes: [17 18 19]}
#          - glm_add_contrast: {name: Mean, values: {famous: 1/3, unfamiliar: 1/3, scrambled: 1/3}}
#          - glm_add_contrast: {name: Faces-Scrambled, values: {famous: 1, unfamiliar: 1, scrambled: -2}}
#          - glm_fit: {method: epochs}
#    - group:
#        name: groupstats
#        steps:
#          - glm_add_regressor: {name: Subject, rtype: Categorical, key: subject, codes: unique}
#          - glm_add_contrast: {name: Mean, values: unique, key: subject}
#          - glm_fit: {method: epochs}
#          - glm_permutations: {method: epochs, type: max, contrast: Mean, nperms: 1000, threshold: 99, tmin: 0.05, tmax: 0.3}
#
# The pipeline fits a first-level GLM per *session*, so the group GLM has a row
# per run. The example gives each subject a regressor and tests their mean: the
# model with runs as observations that we compared with in step 3.
#
# **Exercise**: is the response to famous faces different from that to
# unfamiliar faces? Add a contrast to the first-level design and test it,
# deciding first which times to test. This difference is much smaller than that
# between faces and scrambled faces: if nothing gets above the threshold, what
# can you conclude?
