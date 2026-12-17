"""
The GLM-Spectrum on MEG data
============================

We apply the GLM-Spectrum of the :doc:`previous tutorial
<3-1_glm_spectrum_simulations>` to resting-state MEG, at two levels:

1. Downloading the data
2. The spectrum of one recording
3. A **first-level** model: how that spectrum changes over time and with artifacts
4. A **group-level** model: how the spectra of 557 people change with age
5. A permutation test of the age effect

1. Downloading the data
***********************

The data are from the `Cam-CAN <https://camcan-archive.mrc-cbu.cam.ac.uk/dataaccess/>`_
study of healthy ageing (18 to 88 years), on the `OSL workshop project on OSF
<https://osf.io/zxb6c/>`_. :py:func:`osl_ephys.datasets.osf` downloads them the
first time (about 730 MB): a preprocessed recording, and the first-level results of
all the participants.
"""

import os

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from osl_ephys import datasets
from osl_ephys import glm as osl_glm

plt.rcParams["font.size"] = 14

data_dir = os.path.join(datasets.osf("camcan_glm"), "data")

raw = mne.io.read_raw_fif(
    os.path.join(data_dir, "mf2pt2_sub-CC110037_ses-rest_task-rest_megtransdef_preproc-raw.fif"),
    preload=True,
)
eog = raw.copy().pick("eog").filter(l_freq=3, h_freq=20, picks="eog").get_data()
raw.pick("grad")

#%%
# 2. The spectrum of one recording
# ********************************
#
# :func:`~osl_ephys.glm.glm_spectrum` takes an MNE-Python ``Raw`` object and fits a GLM to
# each channel and frequency. Without regressors it gives Welch's spectrum. We use
# windows of 2 s, and ``standardize_data`` scales each recording to a standard
# deviation of 1, so that people can be compared later.

sample_rate = raw.info["sfreq"]
options = dict(
    nperseg=int(2 * sample_rate), fmin=1, fmax=95, mode="magnitude", standardize_data=True
)
welch = osl_glm.glm_spectrum(raw, **options)

fig, ax = plt.subplots(figsize=(9, 6))
welch.plot_joint_spectrum(freqs=[5, 11, 22], base=0.5, ax=ax)
plt.show()

#%%
# Each line is a channel, colored by its position, with a map of the sensors at the
# frequencies we asked for. ``base=0.5`` spaces the frequencies by their square root,
# to make room for the low ones. There is an alpha peak at about 11 Hz.
#
# 3. A first-level model
# **********************
#
# We add three regressors, with a value per sample of the recording:
#
# - **Linear**, a trend over time, standardized (``reg_ztrans``), so it does not
#   change the mean;
# - **EOG**, the size of the vertical EOG, and **BadSegs**, the segments marked bad.
#   These are artifacts, so we scale them between 0 and 1 (``reg_unitmax``): the
#   constant then estimates the spectrum without them.

bad_segments = np.zeros(raw.n_times)
for annotation in raw.annotations:
    if annotation["description"].startswith("bad"):
        start = raw.time_as_index(annotation["onset"])[0] - raw.first_samp
        bad_segments[start : start + int(annotation["duration"] * sample_rate)] = 1

first_level = osl_glm.glm_spectrum(
    raw,
    reg_ztrans={"Linear": np.linspace(0, 1, raw.n_times)},
    reg_unitmax={"EOG": np.abs(eog[1]), "BadSegs": bad_segments},
    **options,
)
fig = first_level.design.plot_summary()

#%%
# The design matrix has a row per window and a column per regressor. Before looking
# at the results, check that the regressors are not too similar, as the model could
# not tell their effects apart:

fig = first_level.design.plot_efficiency()

#%%
# - **Correlations** between the regressors: none should be close to 1 or -1. Here
#   the linear trend and the bad segments are somewhat correlated, as most bad
#   segments are at the end.
# - **Singular values**: one at zero means that a regressor is a combination of the
#   others.
# - **Variance inflation factor**: how well the others predict a regressor. Above
#   about 5, consider removing or merging regressors.
#
# This design is fine. Now the estimates of each regressor (copes), then their
# t-statistics:


def plot_first_level(metric):
    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    for i, ax in enumerate(axes.flat):
        first_level.plot_joint_spectrum(contrast=i, freqs=[3, 11, 22], base=0.5, ax=ax, metric=metric)
        ax.set_title(first_level.design.contrast_names[i])
    plt.show()


plot_first_level("copes")

#%%
plot_first_level("tstats")

#%%
# The copes have the units of the spectrum; the t-statistics compare them with their
# uncertainty.
#
# - **Constant**: the spectrum without the artifacts. Its t-statistics say little, as
#   a magnitude is always above zero.
# - **Linear**: alpha power, at about 11 Hz, decreased during the recording.
# - **EOG**: more power at low frequencies in the frontal sensors, so some of the eye
#   movements are left after ICA.
# - **BadSegs**: the segments marked bad have more power at high frequencies, as
#   expected of muscle activity, but also more alpha. Most of them are at the end of
#   the recording, so this may be a difference between its end and the rest.
#
# Each effect is the part that the other regressors do not explain.
#
# 4. A group-level model
# **********************
#
# The group model is another GLM, with the first-level copes as its data and a row
# per person. We load the copes of 557 people, fitted in the same way but with a
# heart rate regressor too, and averaged over each pair of gradiometers:

fl_data = np.load(os.path.join(data_dir, "camcan_fl_data.npy"))
fl_contrasts = ["Constant", "Linear", "Heart rate", "EOG", "BadSegs"]
print("(people, first-level contrasts, channels, frequencies) =", fl_data.shape)

people = pd.read_csv(os.path.join(data_dir, "camcan_group_covs.csv")).to_dict(orient="list")
print("Ages:", min(people["age"]), "to", max(people["age"]))

# The positions of the 102 sensors, from any recording of the same scanner
group_info = mne.io.read_raw_fif(
    os.path.join(data_dir, "mf2pt2_sub-CC220999_ses-rest_task-rest_megtransdef_preproc-raw.fif")
).pick("mag").info

#%%
# The spectra differ a lot between people, which is why we need a group model:

fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharey=True)
for person, ax in enumerate(axes.flat):
    osl_glm.plot_sensor_spectrum(first_level.f, fl_data[person, 0].T, group_info, ax=ax)
    ax.set_title(f"Age {people['age'][person]}")
fig.tight_layout()
plt.show()

#%%
# The design has a constant, for the group mean, and the age, standardized:

from glmtools.design import DesignConfig

design = DesignConfig()
design.add_regressor(name="Mean", rtype="Constant")
design.add_regressor(name="Age", rtype="Parametric", datainfo="age", preproc="z")
design.add_simple_contrasts()

group = osl_glm.group_glm_spectrum_from_array(
    fl_data,
    design_config=design,
    datainfo=people,
    spectrum_config=first_level.config,
    info=group_info,
    fl_contrast_names=fl_contrasts,
)
print("(group contrasts, first-level contrasts, channels, frequencies) =", group.model.copes.shape)

#%%
# With first-level models of your own, pass a list of them, or of their files, to
# :func:`~osl_ephys.glm.group_glm_spectrum` instead.
#
# Every first-level contrast now has a group mean and an effect of age. First the
# t-statistics of the group means:


def plot_group(gcontrast):
    fig, axes = plt.subplots(2, 3, figsize=(20, 13))
    for i, ax in enumerate(axes.flat[:5]):
        group.plot_joint_spectrum(
            gcontrast=gcontrast, fcontrast=i, freqs=[3, 10, 20], base=0.5, metric="tstats",
            ylabel="t-statistic", ax=ax,
        )
    axes.flat[5].axis("off")
    plt.show()


plot_group(0)

#%%
# These effects are consistent from person to person:
#
# - **Linear**: during a recording, alpha and beta power fall at the back of the head,
#   and power below 5 Hz rises.
# - **EOG**: low-frequency power at the front and sides of the head rises with eye
#   movements, even after ICA.
# - **BadSegs**: there is more power in bad segments, at low and high frequencies.
#
# And the effects of age:

plot_group(1)

#%%
# Age changes the average spectrum (**Constant**) the most, with t-statistics from
# about -13 to 11. Its effects on the other contrasts are smaller.
#
# 5. A permutation test of the age effect
# ***************************************
#
# We have a t-statistic for 102 channels and 189 frequencies, so some will be large
# by chance. A permutation test corrects for that. If age made no difference, we
# could shuffle the ages between people without changing the result. So we shuffle
# them, refit the model, and keep the largest absolute t-statistic over all channels
# and frequencies. Repeating this gives the distribution of the largest t-statistic
# when there is no effect.
#
# We do 100 permutations to save time; use at least 1000 for a publication.
# ``nprocesses`` runs them in parallel.

permutation = osl_glm.MaxStatPermuteGLMSpectrum(
    group, 1, 0, nperms=100, nprocesses=1  # group contrast 1 (Age), first-level contrast 0 (Constant)
)
threshold = permutation.perms.get_thresh(95)
print(f"Threshold for p < 0.05: |t| > {threshold:.1f}")

plt.figure(figsize=(8, 5))
plt.hist(permutation.perms.nulls, 40)
plt.axvline(threshold, color="k", linestyle="--", label="95th percentile")
plt.xlabel("Largest |t|")
plt.ylabel("Permutations")
plt.legend()
plt.show()

#%%
# The one value far to the right is the real data, which always counts as one of the
# permutations. The 95th percentile is the threshold for p < 0.05, corrected for all
# channels and frequencies. We draw it on the t-statistics:

fig, ax = plt.subplots(figsize=(9, 6))
osl_glm.plot_sensor_spectrum(group.f, group.model.tstats[1, 0].T, group.info, base=0.5, ax=ax, sensor_proj=True)
for value in (threshold, -threshold):
    ax.axhline(value, color="k", linestyle="--")
ax.set_ylabel("t-statistic of age")
plt.show()

#%%
# Many effects are above the threshold. Older people have less power below 6 Hz. At the
# back of the head they have less power at 10-11 Hz but more at about 8 Hz: their
# alpha peak is at a lower frequency. They also have more beta power, at about 15 Hz.
#
# **Challenge**: at which frequencies, and where, is the group mean of the EOG effect
# significant?
#
# .. dropdown:: Solution
#
#    Test group contrast 0 (the mean) of first-level contrast 3 (EOG):
#
#    .. code-block:: python
#
#        permutation = osl_glm.MaxStatPermuteGLMSpectrum(group, 0, 3, nperms=100, nprocesses=1)
#        threshold = permutation.perms.get_thresh(95)
#
#        fig, ax = plt.subplots(figsize=(9, 6))
#        osl_glm.plot_sensor_spectrum(
#            group.f, group.model.tstats[0, 3].T, group.info, base=0.5, ax=ax, sensor_proj=True
#        )
#        for value in (threshold, -threshold):
#            ax.axhline(value, color="k", linestyle="--")
#        plt.show()
#
#    The effect is very widespread. It is largest in the frontal sensors, below
#    about 15 Hz.
#
# References
# **********
#
# - Quinn et al. (2024). `The GLM-spectrum: A multilevel framework for spectrum
#   analysis with covariate and confound modeling
#   <https://doi.org/10.1162/imag_a_00082>`_. Imaging Neuroscience.
# - Shafto et al. (2014). `The Cambridge Centre for Ageing and Neuroscience (Cam-CAN)
#   study protocol <https://doi.org/10.1186/s12883-014-0204-1>`_. BMC Neurology.
# - Taylor et al. (2017). `The Cambridge Centre for Ageing and Neuroscience (Cam-CAN)
#   data repository <https://doi.org/10.1016/j.neuroimage.2015.09.018>`_. NeuroImage.
