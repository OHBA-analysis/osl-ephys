"""
The GLM-Spectrum: simulations
=============================

A power spectrum describes how the variance of a signal is spread over
frequencies, and the standard way to estimate it in M/EEG is Welch's method: cut
the recording into short windows, compute the spectrum of each, and average them.

The average hides how the spectrum changes over the recording, and includes every
artifact. The *GLM-Spectrum* (`Quinn et al., 2024
<https://doi.org/10.1162/imag_a_00082>`_) replaces it with a regression over the
windows, which can model both. This tutorial builds it up on simulated signals:

1. Welch's method
2. The GLM-Spectrum
3. Removing an artifact with a confound regressor
4. Statistics
5. Optional: why a confound regressor changes the mean

The :doc:`next tutorial <3-2_glm_spectrum_meg>` applies it to MEG data. If Fourier
transforms are new to you, `this video
<https://www.youtube.com/watch?v=spUNpyF58BY>`_ is a good introduction.

1. Welch's method
*****************

We simulate 10 s of data with two oscillations: one at 10 Hz with a constant
amplitude, and one at 22 Hz whose amplitude falls by half.
"""

import matplotlib.pyplot as plt
import numpy as np
import sails

from osl_ephys.glm import glm_spectrum

plt.rcParams["font.size"] = 14


def simulate(seconds, sample_rate):
    """A constant 10 Hz oscillation plus a 22 Hz one that gets weaker."""
    time = np.arange(seconds * sample_rate) / sample_rate
    constant = np.sin(2 * np.pi * 10 * time)
    decreasing = np.linspace(1, 0.5, len(time)) * np.sin(2 * np.pi * 22 * time)
    return time, constant, decreasing


sample_rate = 128
time, constant, decreasing = simulate(seconds=10, sample_rate=sample_rate)
signal = constant + decreasing

plt.figure(figsize=(12, 5))
plt.plot(time, constant + 7, "g", label="10 Hz, constant")
plt.plot(time, decreasing + 4, "m", label="22 Hz, decreasing")
plt.plot(time, signal, "k", label="sum")
plt.xlabel("Time (s)")
plt.legend(loc="upper right")
plt.show()

#%%
# ``sails.stft.periodogram`` computes the spectrum of each window
# (``average=None``), also known as a short-time Fourier transform (STFT). Their
# average is Welch's spectrum. ``nperseg`` is the length of a window in samples,
# here 1 s:


def plot_stft(signal, nperseg, sample_rate):
    """Plot the spectrum of each window, and their average (Welch's method)."""
    stft = sails.stft.periodogram(signal, nperseg=nperseg, fs=sample_rate, average=None)
    step = stft.config.nperseg - stft.config.noverlap
    times = (np.arange(len(stft.spectrum)) * step + nperseg / 2) / sample_rate
    print(f"{len(times)} windows, {len(stft.f)} frequencies, {stft.f[1]:.2f} Hz apart")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].pcolormesh(stft.f, times, stft.spectrum, cmap="hot_r")
    axes[0].set(title="Spectrum of each window", xlabel="Frequency (Hz)", ylabel="Time (s)")
    axes[1].plot(stft.f, stft.spectrum.mean(axis=0))
    axes[1].set(title="Average (Welch's method)", xlabel="Frequency (Hz)", ylabel="Power")
    fig.tight_layout()
    plt.show()


plot_stft(signal, nperseg=sample_rate, sample_rate=sample_rate)

#%%
# The spectrum has a peak for each oscillation. The one at 22 Hz is smaller
# because its amplitude is lower on average. That it decreased over time shows on
# the left, but is lost in the average.
#
# The length of the windows is the main choice to make. Compare windows of 0.25 s
# and 3 s:

plot_stft(signal, nperseg=sample_rate // 4, sample_rate=sample_rate)
plot_stft(signal, nperseg=sample_rate * 3, sample_rate=sample_rate)

#%%
# Short windows follow changes over time and give many windows to average, which
# helps with noisy data, but their frequency resolution is low: it is one over the
# window length, here 4 Hz. Long windows do the opposite. One or two seconds is a
# common start.
#
# **Challenge**: what changes in the spectrum if you change the sample rate of the
# data to 64 or 256 Hz, and keep the windows 3 s long?
#
# .. dropdown:: Answer
#
#    The sample rate sets the highest frequency in the spectrum, which is half the
#    sample rate (the Nyquist frequency): 32 Hz or 128 Hz. The frequency resolution
#    and the number of windows stay the same, as these depend on the length of the
#    windows in seconds.
#
#    .. code-block:: python
#
#        sample_rate = 256
#        time, constant, decreasing = simulate(seconds=10, sample_rate=sample_rate)
#        plot_stft(constant + decreasing, nperseg=sample_rate * 3, sample_rate=sample_rate)
#
# 2. The GLM-Spectrum
# *******************
#
# The GLM-Spectrum fits a regression at each frequency. The data are the power in
# each window, and the regressors describe how it may vary over the windows. With
# only a constant regressor, the result is the average: Welch's method.
#
# We add a linear trend, to capture a change over the recording. Regressors have a
# value for each sample of the data, and :func:`~osl_ephys.glm.glm_spectrum`
# averages them over each window. ``reg_ztrans`` standardizes them to a mean of 0
# and a standard deviation of 1.

trend = {"Linear": np.linspace(-1, 1, len(signal))}
glmsp = glm_spectrum(signal, nperseg=sample_rate, fs=sample_rate, reg_ztrans=trend)

fig = glmsp.design.plot_summary()

#%%
# This is the design matrix, with a row per window and a column per regressor.
# Below it are the contrasts: combinations of the regressors to test. Here each
# contrast is one regressor.
#
# The estimate of a contrast at each frequency is called a *cope-spectrum* (cope
# stands for contrast of parameter estimates):


def plot_copes(glmsp, titles):
    """Plot the cope-spectrum of each contrast."""
    fig, axes = plt.subplots(1, len(titles), figsize=(5 * len(titles), 4))
    for ax, cope, title in zip(axes, glmsp.copes, titles):
        ax.plot(glmsp.f, cope)
        ax.set(title=title, xlabel="Frequency (Hz)")
    axes[0].set_ylabel("Power")
    fig.tight_layout()
    plt.show()


plot_copes(glmsp, ["Mean", "Linear trend"])

#%%
# The mean is the same as Welch's spectrum. The trend is zero at 10 Hz, where
# nothing changes, and negative at 22 Hz, where the power decreases.
#
# At one frequency, the model is a straight line through the power of the windows:

frequency = 22
index = np.argmin(np.abs(glmsp.f - frequency))
mean, slope = glmsp.model.betas[:, index]
x = glmsp.design.design_matrix[:, 1]

plt.figure(figsize=(7, 5))
plt.plot(x, glmsp.data.data[:, index], ".", label="Windows")
plt.plot(x, mean + slope * x, label="Model")
plt.xlabel("Linear regressor (time, standardized)")
plt.ylabel(f"Power at {frequency} Hz")
plt.legend()
plt.show()

#%%
# 3. Removing an artifact with a confound regressor
# *************************************************
#
# Real recordings have noise. We simulate 100 s of the same signal, and add
# high-frequency noise that comes and goes every 10 s, like an artifact, and some
# white noise.

time, constant, decreasing = simulate(seconds=100, sample_rate=sample_rate)
signal = constant + decreasing

rng = np.random.default_rng(42)
artifact_size = 1 - np.cos(2 * np.pi * 0.1 * time)
artifact = artifact_size * np.gradient(rng.normal(scale=signal.std(), size=len(time)))
noisy = signal + artifact + rng.normal(scale=0.25, size=len(time))

plt.figure(figsize=(12, 5))
plt.plot(time, artifact + 6, label="artifact")
plt.plot(time, noisy, "k", label="signal + artifact + noise")
plt.xlim(0, 25)
plt.xlabel("Time (s)")
plt.legend(loc="upper right")
plt.show()

#%%
# The artifact adds a broad bump to the spectrum. If we know when it is present,
# we can model it: we add its size over time as a second regressor. In real data
# this could be the EOG, the head movement or the bad segments.
#
# We scale this one between 0 and 1 (``reg_unitmax``) instead of standardizing it.
# The constant then estimates the spectrum where the artifact regressor is zero,
# that is, without the artifact (section 5 explains why).

trend = {"Linear": np.linspace(-1, 1, len(noisy))}
confound = {"Artifact": artifact_size}
options = dict(nperseg=sample_rate, fs=sample_rate, mode="magnitude", reg_ztrans=trend)

without_confound = glm_spectrum(noisy, **options)
with_confound = glm_spectrum(noisy, reg_unitmax=confound, **options)

fig = with_confound.design.plot_summary()
plot_copes(with_confound, ["Constant", "Linear trend", "Artifact"])

#%%
# The third spectrum is that of the artifact. Compare the constant with the mean of
# the model without the confound:

plt.figure(figsize=(7, 5))
plt.plot(without_confound.f, without_confound.copes[0], label="Without the confound")
plt.plot(with_confound.f, with_confound.copes[0], label="With the confound")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.legend()
plt.show()

#%%
# The bump has gone, and the two peaks are almost unchanged.
#
# 4. Statistics
# *************
#
# An estimate can be large only because the data are noisy. The t-statistic divides
# it by its standard error (the square root of the *varcope*), so it is large when
# an effect is large compared to its uncertainty. The R-squared is the fraction of
# the variance over windows that the model explains.

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(with_confound.f, np.sqrt(with_confound.model.varcopes[1]))
axes[0].set_title("Linear trend: standard error")
axes[1].plot(with_confound.f, with_confound.model.tstats[1])
axes[1].set_title("Linear trend: t-statistic")
axes[2].plot(with_confound.f, with_confound.model.r_square[0])
axes[2].set_title("R-squared of the model")
for ax in axes:
    ax.set_xlabel("Frequency (Hz)")
fig.tight_layout()
plt.show()

#%%
# The t-statistic of the trend is far from zero only around 22 Hz, the one
# oscillation that changes.
#
# **Challenge**: the model can predict the spectrum at any moment. Plot the
# predicted spectrum, without the artifact, at the start, middle and end of the
# recording. The parameter estimates are in ``with_confound.model.betas``
# (regressors x frequencies) and the regressors in
# ``with_confound.design.design_matrix`` (windows x regressors).
#
# .. dropdown:: Solution
#
#    The prediction is the constant, plus the slope of the trend times the value of
#    the trend regressor at that moment. The regressor is standardized, so it runs
#    from about -1.7 to 1.7 rather than in seconds. Leaving out the artifact term
#    sets it to zero.
#
#    .. code-block:: python
#
#        constant, slope = with_confound.model.betas[:2]
#        trend_values = with_confound.design.design_matrix[:, 1]
#        for name, value in (("Start", trend_values[0]), ("Middle", 0), ("End", trend_values[-1])):
#            plt.plot(with_confound.f, constant + slope * value, label=name)
#        plt.legend()
#        plt.show()
#
# 5. Optional: why a confound regressor changes the mean
# ******************************************************
#
# In section 3 we standardized the trend, but scaled the artifact between 0 and 1.
# To see the difference we fit three models at one frequency, with:
#
# - only a constant;
# - a constant and the artifact, standardized;
# - a constant and the artifact, scaled between 0 and 1.
#
# The last two are straight lines, :math:`y = \beta_0 + \beta_1 x`: :math:`y` is the
# magnitude in a window, :math:`x` the artifact regressor, :math:`\beta_1` the slope
# and :math:`\beta_0` the intercept, which is the value of the line where
# :math:`x = 0`.

options = dict(nperseg=sample_rate, fs=sample_rate, mode="magnitude")
models = {
    "Only a constant": glm_spectrum(noisy, **options),
    "Standardized": glm_spectrum(noisy, reg_ztrans=confound, **options),
    "Scaled to 0-1": glm_spectrum(noisy, reg_unitmax=confound, **options),
}
index = 45  # 45 Hz, where there is only the artifact and noise

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
for ax, (title, model) in zip(axes, models.items()):
    y = model.data.data[:, index]
    betas = model.model.betas[:, index]
    if len(betas) == 1:
        ax.hist(y, 32, orientation="horizontal")
        ax.set_xlabel("Number of windows")
    else:
        x = model.design.design_matrix[:, 1]
        ax.plot(x, y, ".")
        ax.plot(np.sort(x), betas[0] + betas[1] * np.sort(x))
        ax.axvline(0, color="gray", linewidth=0.8)
        ax.set_xlabel("Artifact regressor")
    ax.axhline(betas[0], color="k", linestyle="--", label=f"Constant: {betas[0]:.2e}")
    ax.set_title(title)
    ax.legend()
axes[0].set_ylabel("Magnitude at 45 Hz")
fig.tight_layout()
plt.show()

#%%
# The line fits the same in both models. What changes is where zero is:
#
# - The **standardized** regressor is zero at its mean, so the intercept is the mean
#   of the data, as in the first model. Use ``reg_ztrans`` for effects to measure
#   without changing the mean, like the trend.
# - The regressor **scaled between 0 and 1** is zero where there is no artifact, so
#   the intercept is the magnitude without the artifact. Use ``reg_unitmax`` for
#   artifacts to remove from the mean.
#
# In general, what a regressor means depends on the others in the model, and on how
# they are scaled.
