"""Preprocessing QC: the plots and numbers of a session, saved for the report.

:func:`save_qc_plots` writes ``summary.json`` and the WebP plots to
``qc_dir/preproc/<id>/``, where :func:`osl_ephys.report.generate_report`
looks for them. Each ``plot_*`` function draws one of those plots and can be
used on its own. The other sections save their QC the same way:
:func:`osl_ephys.parcellation.plotting.save_qc_plots` and the surface and
coregistration plots of :mod:`osl_ephys.rhino`.
"""

from __future__ import annotations

import logging
import warnings
from copy import deepcopy
from pathlib import Path

import mne
import numpy as np
import yaml
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mne.channels.channels import channel_type
from scipy.ndimage import uniform_filter1d

from osl_ephys.report import headless, save_figure, save_summary

logger = logging.getLogger("osl_ephys")


def _channel_types(raw, exclude="bads"):
    """The channel groups shown separately, with their picks (empty ones dropped).

    CTF axial gradiometers are typed as magnetometers by MNE-Python and their
    reference gradiometers as gradiometers, so they are named accordingly.
    """
    if raw.info["dev_ctf_t"] is not None:
        groups = {
            "Axial gradiometers": mne.pick_types(
                raw.info, meg="mag", ref_meg=False, exclude=exclude
            ),
            "Reference gradiometers": mne.pick_types(
                raw.info, meg="grad", exclude=exclude
            ),
        }
    else:
        groups = {
            "Magnetometers": mne.pick_types(raw.info, meg="mag", exclude=exclude),
            "Gradiometers": mne.pick_types(raw.info, meg="grad", exclude=exclude),
        }
    groups["EEG"] = mne.pick_types(raw.info, eeg=True, exclude=exclude)
    groups["CSD"] = mne.pick_types(raw.info, csd=True, exclude=exclude)
    return {name: picks for name, picks in groups.items() if len(picks) > 0}


def _bad_segment_spans(raw):
    """The (start, end) times of the bad segment annotations."""
    return [
        (a["onset"] - raw.first_time, a["onset"] + a["duration"] - raw.first_time)
        for a in raw.annotations
        if "bad_segment" in a["description"]
    ]


def plot_flowchart(raw, filename=None):
    """The preprocessing steps recorded in the file, as a flowchart per run."""
    from osl_ephys.preproc.dataset import get_config_from_fif, plot_preproc_flowchart

    if not raw.info.get("description"):
        return None
    configs = get_config_from_fif(raw)
    if len(configs) == 0:
        return None
    fig, axes = plt.subplots(
        nrows=len(configs), ncols=1, figsize=(12, 6 * len(configs))
    )
    axes = np.atleast_1d(axes)
    for i, (config, ax) in enumerate(zip(configs, axes)):
        title = f"Preprocessing run {i + 1}" if len(configs) > 1 else None
        plot_preproc_flowchart(config, fig=fig, ax=ax, title=title)
    if filename is not None:
        save_figure(fig, filename)
    return fig


def plot_raw_data(raw, filename=None):
    """Every M/EEG channel over the whole recording, as in MNE-Python's browser."""
    mne.viz.set_browser_backend("matplotlib")
    fig = (
        raw.copy()
        .pick(["meg", "eeg"])
        .plot(n_channels=np.inf, duration=raw.times[-1], use_opengl=False, show=False)
    )
    if filename is not None:
        save_figure(fig, filename)
    return fig


def plot_sum_square(raw, filename=None, exclude_bads=False):
    """The sum of squares across channels over time, per channel type.

    Bad segments are shaded red. With ``exclude_bads`` the bad channels are
    left out, and the signal in the bad segments is replaced by the mean of
    the rest, so that the scale shows the good data.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    groups = _channel_types(raw, exclude="bads" if exclude_bads else [])
    if not groups:
        return None
    t = raw.times
    x = raw.get_data()
    spans = _bad_segment_spans(raw)

    fig, axes = plt.subplots(
        nrows=len(groups),
        ncols=1,
        figsize=(16, 1.6 * len(groups) + 1),
        sharex=True,
        layout="constrained",
    )
    axes = np.atleast_1d(axes)
    for ax, (name, picks) in zip(axes, groups.items()):
        ss = np.sum(x[picks] ** 2, axis=0)
        if exclude_bads:
            # The samples in a bad segment, with a sample's tolerance: a
            # segment that runs to the end of the recording otherwise misses
            # its last sample, which after filtering can be huge
            tol = 1 / raw.info["sfreq"]
            in_bad = np.zeros(len(t), dtype=bool)
            for start, end in spans:
                in_bad |= (t >= start - tol) & (t <= end + tol)
            ss[in_bad] = np.mean(ss[~in_bad])
        ss = uniform_filter1d(ss, int(raw.info["sfreq"]))
        ax.plot(t, ss, color="tab:blue", lw=1)
        ax.set_xlim(t[0], t[-1])
        for start, end in spans:
            ax.axvspan(start, end, color="red", alpha=0.6, lw=0)
        # The channel type above its panel, on the left, clear of the data
        ax.set_title(f"{name} ({len(picks)} channels)", loc="left", fontsize=10)
    title = "Sum of squares across channels (1 s moving average)"
    if exclude_bads:
        title += ", without the bad channels; bad segments set to the mean"
    handles = [
        Line2D([], [], color="tab:blue", lw=1, label="Sum of squares"),
        Patch(color="red", alpha=0.6, label="Bad segments"),
    ]
    # The title and the legend above the plot, so they never cover the data
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.legend(
        handles=handles,
        loc="outside upper right",
        ncols=2,
        frameon=False,
        fontsize=9,
    )
    axes[-1].set_xlabel("Time (seconds)")
    if filename is not None:
        save_figure(fig, filename)
    return fig


def plot_channel_stds(raw, filename=None, exclude_bad_segments=True):
    """The distribution of the channels' standard deviations, per channel type.

    The bad channels are marked with dashed lines, and the number of them is
    in each panel's title: a channel type with none marked may not have been
    checked (the ``bad_channels`` step only checks the types it is given).
    """
    from matplotlib.lines import Line2D

    groups = _channel_types(raw, exclude=[])
    if not groups:
        return None
    x = raw.get_data(reject_by_annotation="omit" if exclude_bad_segments else None)
    bad = [raw.ch_names.index(ch) for ch in raw.info["bads"]]

    fig, axes = plt.subplots(
        nrows=1,
        ncols=len(groups),
        figsize=(3.2 * len(groups), 3.6),
        layout="constrained",
    )
    axes = np.atleast_1d(axes)
    for ax, (name, picks) in zip(axes, groups.items()):
        stds = x[picks].std(axis=1)
        ax.hist(stds, bins=24, histtype="step", color="tab:blue")
        marked = np.intersect1d(picks, bad)
        for i in marked:
            ax.axvline(x[i].std(), linestyle="--", color="tab:red")
        ax.set_xlabel("Standard deviation")
        ax.set_ylabel("Channel count")
        ax.set_title(f"{name}: {len(marked)} of {len(picks)} bad", fontsize=10)
    handles = [
        Line2D([], [], color="tab:blue", label="All channels"),
        Line2D([], [], color="tab:red", ls="--", label="A channel marked bad"),
    ]
    fig.legend(
        handles=handles, loc="outside upper right", ncols=2, frameon=False, fontsize=9
    )
    if filename is not None:
        save_figure(fig, filename)
    return fig


def plot_channel_dists(raw, filename=None, exclude_bads=True):
    """The distribution of the channels' standard deviations (see plot_channel_stds)."""
    return plot_channel_stds(raw, filename, exclude_bad_segments=exclude_bads)


def plot_sensors(raw, filename=None):
    """The sensor positions with the bad channels highlighted.

    Neuromag 306 systems have three sensors at each position, so each coil
    type is drawn separately.
    """
    if raw.get_montage() is None:
        return None
    coil_types = {c["coil_type"] for c in raw.info["chs"]}
    if 3012 in coil_types:
        with open(Path(__file__).parents[1] / "files" / "neuromag306_info.yml") as f:
            channels = yaml.safe_load(f)
        names = ["grad_longitude", "grad_lattitude"]
        if 3024 in coil_types:
            names = ["mag"] + names
        fig, axes = plt.subplots(1, len(names), figsize=(16, 4))
        for ax, name in zip(axes, names):
            raw.copy().pick(channels[name]).plot_sensors(
                axes=ax, show=False, verbose="ERROR"
            )
            ax.set_title(name.replace("_", " "))
        fig.tight_layout()
    else:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        axes[0].axis("off")
        axes[2].axis("off")
        raw.plot_sensors(show=False, axes=axes[1])
    if filename is not None:
        save_figure(fig, filename)
    return fig


def plot_spectra(raw, filename=None, fmin=None, fmax=None):
    """The power spectrum of each channel, per channel type."""
    groups = _channel_types(raw)
    groups.pop("CSD", None)
    groups.pop("Reference gradiometers", None)
    if not groups:
        return None
    fig, axes = plt.subplots(nrows=len(groups), ncols=1, figsize=(8, 7))
    axes = np.atleast_1d(axes)
    kwargs = {}
    if fmin is not None:
        kwargs["fmin"] = fmin
    if fmax is not None:
        kwargs["fmax"] = min(fmax, raw.info["sfreq"] / 2)
    for ax, (name, picks) in zip(axes, sorted(groups.items())):
        raw.compute_psd(
            picks=picks, n_fft=int(raw.info["sfreq"] * 2), verbose=0, **kwargs
        ).plot(axes=ax, show=False)
        ax.set_title(name, fontsize=12)
    if filename is not None:
        save_figure(fig, filename)
    return fig


def plot_frequency_bands(raw, filename=None):
    """Topographies of the power in the standard frequency bands, per channel type."""
    from osl_ephys.parcellation.plotting import plot_source_topo

    from osl_ephys.parcellation.parcellation import get_parcellation

    parc = get_parcellation(raw.info)
    is_parc = parc is not None
    if is_parc:
        # Parcels are drawn on the brain from their atlas, which must be a
        # volumetric one that is known; they have no sensor positions
        if parc["parcellation_file"] is None or parc["freesurfer"]:
            return None
        from osl_ephys.utils.picks import data_picks

        groups = {
            "Parcels": mne.pick_channels(
                raw.ch_names,
                data_picks(raw.info),
                exclude=raw.info["bads"],
                ordered=True,
            )
        }
    else:
        groups = _channel_types(raw)
        groups.pop("CSD", None)
        # The CTF reference sensors share positions, so cannot be a topography
        groups.pop("Reference gradiometers", None)
        # Only the channel types with positions can be drawn as topographies
        for name, picks in list(groups.items()):
            try:
                if raw.copy().pick(picks).get_montage() is None:
                    del groups[name]
            except Exception:
                del groups[name]
    if not groups:
        return None

    bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 80), (80, 150)]
    names = ["Delta", "Theta", "Alpha", "Beta", "Gamma", "High gamma"]
    keep = [
        i
        for i, (f1, f2) in enumerate(bands)
        if f2 > raw.info["highpass"] and f1 < raw.info["lowpass"]
    ]
    bands = [bands[i] for i in keep]
    names = [names[i] for i in keep]

    fig, axes = plt.subplots(
        nrows=len(groups), ncols=len(bands), figsize=(8, 0.5 + 1.5 * len(groups))
    )
    axes = np.array(axes).reshape(len(groups), len(bands))
    for row, (name, picks) in enumerate(sorted(groups.items())):
        zscored = deepcopy(raw).apply_function(
            lambda x: (x - np.mean(x)) / np.std(x), picks=picks
        )
        psd = zscored.compute_psd(
            picks=picks, n_fft=int(raw.info["sfreq"] * 2), verbose=0
        )
        for col, (f1, f2) in enumerate(bands):
            ax = axes[row, col]
            inds = (psd.freqs > f1) & (psd.freqs <= f2)
            p = psd.get_data(picks="all")[:, inds].mean(axis=1)
            if is_parc:
                plot_source_topo(
                    p / p.std(), parc["parcellation_file"], axis=ax, cmap="hot"
                )
            else:
                mne.viz.plot_topomap(p, psd.info, axes=ax, cmap="hot")
            if row == 0:
                ax.set_title(f"{names[col]}\n({f1}-{f2} Hz)")
            if col == 0:
                ax.text(
                    -0.1,
                    0.5,
                    name,
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=10,
                )
    if filename is not None:
        save_figure(fig, filename)
    return fig


def plot_digitization(raw, filename=None):
    """The digitized fiducials, HPI coils, EEG electrodes and headshape points."""
    if not raw.info["dig"]:
        return None
    styles = {1: "r^", 2: "mo", 3: "g+", 4: "b."}
    views = [("Top view", 0, 1), ("Front view", 0, 2), ("Side view", 1, 2)]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (title, i, j) in zip(axes, views):
        ax.set_aspect("equal")
        for point in raw.info["dig"]:
            if point["kind"] in styles:
                ax.plot(point["r"][i], point["r"][j], styles[point["kind"]])
        ax.set_title(title)
    axes[3].axis("off")
    legend = [
        Line2D(
            [0],
            [0],
            marker="^",
            color="w",
            label="Fiducial",
            markerfacecolor="r",
            markersize=14,
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label="HPI",
            markerfacecolor="m",
            markersize=14,
        ),
        Line2D(
            [0],
            [0],
            marker="+",
            color="w",
            label="EEG",
            markeredgecolor="g",
            markersize=14,
        ),
        Line2D(
            [0],
            [0],
            marker=".",
            color="w",
            label="Headshape",
            markerfacecolor="b",
            markersize=14,
        ),
    ]
    axes[3].legend(handles=legend, loc="center", frameon=False)
    fig.tight_layout()
    if filename is not None:
        save_figure(fig, filename)
    return fig


def head_movement(raw):
    """The head position over the recording from the continuous HPI, if recorded.

    Returns
    -------
    head_pos : np.ndarray or None
        MNE-Python's head position array, or None if the file has no cHPI.
    """
    try:
        _, hpi_pick, _ = mne.chpi.get_chpi_info(raw.info, on_missing="ignore")
    except Exception:
        return None
    if hpi_pick is None:
        return None
    try:
        amplitudes = mne.chpi.compute_chpi_amplitudes(
            raw, t_step_min=1.0, verbose=False
        )
        locs = mne.chpi.compute_chpi_locs(raw.info, amplitudes, verbose=False)
        return mne.chpi.compute_head_pos(raw.info, locs, verbose=False)
    except Exception as e:
        logger.warning(f"Head movement not computed: {e}")
        return None


def plot_head_movement(raw, filename=None, head_pos=None):
    """The head position traces from the continuous HPI, if recorded."""
    if head_pos is None:
        head_pos = head_movement(raw)
    if head_pos is None or len(head_pos) == 0:
        return None
    fig = mne.viz.plot_head_positions(head_pos, mode="traces", show=False)
    if filename is not None:
        save_figure(fig, filename)
    return fig


def _plot_detections(raw, picks, events, kind, what, filename):
    """ECG or EOG channels, one row each: the whole recording with the
    detected events marked, and a 10-second close-up.

    Parameters
    ----------
    raw : mne.io.Raw
        The data.
    picks : array of int
        The channels.
    events : array, shape (n, 3) or None
        The detected events (heartbeats, blinks), in samples.
    kind : str
        ECG or EOG.
    what : str
        What the events are, plural (heartbeats, blinks).
    filename : str, optional
        Where to save the plot.
    """
    sfreq = raw.info["sfreq"]
    times = raw.times
    at = (
        (events[:, 0] - raw.first_samp) / sfreq
        if events is not None and len(events)
        else np.array([])
    )
    minutes = times[-1] / 60
    rate = f", {len(at) / minutes:.0f} per minute" if minutes > 0 else ""
    fig, axes = plt.subplots(
        len(picks),
        2,
        figsize=(16, 2.4 * len(picks)),
        width_ratios=[3, 1],
        squeeze=False,
        layout="constrained",
    )
    # The close-up: 10 s around the middle detection, or the middle of the recording
    center = at[len(at) // 2] if len(at) else times[-1] / 2
    lo, hi = max(0, center - 5), min(times[-1], center + 5)
    window = (times >= lo) & (times <= hi)
    for (whole, close), pick in zip(axes, picks):
        data = raw.get_data(picks=[pick])[0] * 1e6
        # The whole recording as the range per half second, so that every
        # peak shows however long the recording
        step = max(1, int(sfreq / 2))
        n = len(data) // step
        blocks = data[: n * step].reshape(n, step)
        whole.fill_between(
            np.arange(n) * step / sfreq,
            blocks.min(axis=1),
            blocks.max(axis=1),
            color="0.35",
            lw=0,
        )
        top = np.nanmax(blocks)
        whole.plot(at, np.full(len(at), top), "|", color="#c62828", ms=8, mew=1)
        whole.set_xlim(0, times[-1])
        whole.set_title(
            f"{raw.ch_names[pick]} ({kind}): {len(at)} {what} detected{rate} (red ticks)",
            loc="left",
            fontsize=10,
            fontweight="bold",
        )
        whole.set_ylabel("µV", fontsize=9)
        whole.set_xlabel("Time (s)", fontsize=9)
        close.plot(times[window], data[window], color="k", lw=0.7)
        shown = at[(at >= lo) & (at <= hi)]
        close.plot(
            shown, np.full(len(shown), data[window].max()), "v", color="#c62828", ms=5
        )
        close.set_title("10 s close-up", fontsize=9)
        close.set_xlabel("Time (s)", fontsize=9)
        for ax in (whole, close):
            ax.tick_params(labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
    if filename is not None:
        save_figure(fig, filename)
    return fig


def plot_eog(raw, filename=None):
    """The EOG channels over the recording, with the detected blinks."""
    picks = mne.pick_types(raw.info, eog=True)
    if len(picks) == 0:
        return None
    try:
        events = mne.preprocessing.find_eog_events(raw, verbose=False)
    except Exception as e:
        logger.warning(f"Blinks not detected for the QC: {e}")
        events = None
    return _plot_detections(raw, picks, events, "EOG", "blinks", filename)


def plot_ecg(raw, filename=None):
    """The ECG channels over the recording, with the detected heartbeats."""
    picks = mne.pick_types(raw.info, ecg=True)
    if len(picks) == 0:
        return None
    try:
        events, _, _ = mne.preprocessing.find_ecg_events(raw, verbose=False)
    except Exception as e:
        logger.warning(f"Heartbeats not detected for the QC: {e}")
        events = None
    return _plot_detections(raw, picks, events, "ECG", "heartbeats", filename)


def _ica_types(ica):
    """The sensor types the ICA was fitted on that a topography can show."""
    types = ica.get_channel_types()
    return [t for t in ("mag", "grad", "eeg") if t in types]


def _score_of(scores, component):
    """The strongest score of a component over the ICA's scores, with its
    name: e.g. ("ECG (EEG063)", 0.62)."""
    best = None
    for name, s in (scores or {}).items():
        value = s["scores"][component]
        if best is None or abs(value) > abs(best[1]):
            best = (name, value)
    return best


def plot_bad_ica(raw, ica, filename=None, sources=None, scores=None):
    """The rejected ICA components, one row each.

    Each row has the component's name and why it was rejected (with its
    correlation with the ECG or EOG, when it was found that way), its
    topography per sensor type, its power spectrum, its time course over
    the whole recording, and a 10-second close-up of it.

    Parameters
    ----------
    raw : mne.io.Raw
        The data the ICA was applied to.
    ica : mne.preprocessing.ICA
        The ICA, with the rejected components in ``exclude``.
    filename : str, optional
        Where to save the plot.
    sources : mne.io.Raw, optional
        The time courses of the rejected components from before they were
        removed from the data (see :func:`ica_sources`). Without them, they
        are computed from ``raw``, which only shows them if they have not
        been removed from it yet.
    scores : dict, optional
        The scores the components were rejected by, by name (see
        :func:`plot_ica_scores`).
    """
    from scipy.signal import welch

    excluded = sorted(int(c) for c in ica.exclude)
    if not excluded:
        fig, ax = plt.subplots(figsize=(8, 1))
        ax.axis("off")
        ax.text(0.5, 0.5, "No components were rejected", ha="center", va="center")
        if filename is not None:
            save_figure(fig, filename)
        return fig
    names = [ica._ica_names[c] for c in excluded]
    if sources is None:
        sources = ica.get_sources(raw)
    data = sources.copy().pick(names).get_data()
    sfreq = sources.info["sfreq"]
    times = np.arange(data.shape[1]) / sfreq
    types = _ica_types(ica)
    widths = [1] * len(types) + [1.6, 3, 1.6]
    # Where a close-up can be: not in a bad segment, nor near the edges
    usable = np.ones(data.shape[1])
    edge = int(2 * sfreq)
    usable[:edge] = usable[-edge:] = 0
    for a in sources.annotations:
        if a["description"].lower().startswith("bad"):
            start = int((a["onset"] - sources.first_time) * sfreq)
            usable[max(0, start) : start + int(a["duration"] * sfreq) + 1] = 0
    if not usable.any():
        usable[:] = 1
    # A row per component, with its heading above it
    fig = plt.figure(figsize=(16, 2.9 * len(excluded)), layout="constrained")
    rows = fig.subfigures(len(excluded), 1, squeeze=False)[:, 0]
    for sub, component, name, course in zip(rows, excluded, names, data):
        reasons = ica_reasons(ica, component)
        best = _score_of(scores, component)
        score = f", r = {best[1]:.2f} with {best[0]}" if best else ""
        sub.suptitle(
            f"{name}: {'; '.join(reasons)}{score}",
            x=0.01,
            ha="left",
            fontsize=11,
            fontweight="bold",
        )
        axes = sub.subplots(1, len(widths), width_ratios=widths)
        for ax, kind in zip(axes, types):
            ica.plot_components(
                picks=[component], ch_type=kind, axes=ax, show=False, colorbar=False
            )
            ax.set_title(kind, fontsize=9)
        # The power spectrum
        ax = axes[len(types)]
        freqs, power = welch(course, fs=sfreq, nperseg=min(len(course), int(4 * sfreq)))
        keep = (freqs >= 1) & (freqs <= min(sfreq / 2, 100))
        ax.semilogy(freqs[keep], power[keep], color="k", lw=1)
        ax.set_xlabel("Frequency (Hz)", fontsize=9)
        ax.set_title("Spectrum", fontsize=9)
        ax.set_yticks([])
        ax.minorticks_off()
        # The whole recording: the range of the time course per second
        ax = axes[len(types) + 1]
        step = max(1, int(sfreq))
        n = len(course) // step
        blocks = course[: n * step].reshape(n, step)
        ax.fill_between(
            np.arange(n), blocks.min(axis=1), blocks.max(axis=1), color="0.3", lw=0
        )
        ax.set_xlim(0, max(n, 1))
        ax.set_xlabel("Time (s)", fontsize=9)
        ax.set_title("Whole recording", fontsize=9)
        ax.set_yticks([])
        # A close-up of 10 s around the largest deflection outside the bad
        # segments and the edges of the recording
        ax = axes[len(types) + 2]
        center = int(np.argmax(np.abs(course) * usable))
        half = int(5 * sfreq)
        lo, hi = max(0, center - half), min(len(course), center + half)
        ax.plot(times[lo:hi], course[lo:hi], color="k", lw=0.7)
        ax.set_xlabel("Time (s)", fontsize=9)
        ax.set_title(
            "10 s around its largest deflection (outside bad segments)", fontsize=9
        )
        ax.set_yticks([])
        for a in axes[len(types) :]:
            a.tick_params(labelsize=8)
            a.spines[["top", "right", "left"]].set_visible(False)
    if filename is not None:
        save_figure(fig, filename)
    return fig


def plot_ica_scores(ica, scores, filename=None):
    """Every component's score with each ECG and EOG channel (the measure
    the components were rejected by, e.g. the correlation), with the
    threshold, and the rejected components in red.

    Parameters
    ----------
    ica : mne.preprocessing.ICA
        The ICA.
    scores : dict
        For each score, e.g. ``"EOG (EEG061)"``: ``scores`` (one per
        component), ``threshold`` and ``measure``.
    filename : str, optional
        Where to save the plot.
    """
    if not scores:
        return None
    excluded = set(int(c) for c in ica.exclude)
    fig, axes = plt.subplots(
        len(scores), 1, figsize=(14, 2.2 * len(scores)), squeeze=False
    )
    for ax, (name, s) in zip(axes[:, 0], scores.items()):
        values = np.abs(np.asarray(s["scores"], dtype=float))
        x = np.arange(len(values))
        colors = ["#c62828" if c in excluded else "0.6" for c in x]
        ax.bar(x, values, color=colors, width=0.8)
        threshold = s.get("threshold")
        if isinstance(threshold, (int, float)):
            ax.axhline(abs(threshold), color="#c62828", ls="--", lw=1)
            ax.text(
                -0.5,
                abs(threshold),
                "threshold ",
                va="bottom",
                ha="left",
                fontsize=8,
                color="#c62828",
            )
            note = ""
        else:
            note = " (threshold set by MNE from the scores)"
        ax.set_ylabel(f"|{s.get('measure', 'score')}|", fontsize=9)
        ax.set_title(name + note, loc="left", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [ica._ica_names[c].replace("ICA", "") for c in x], fontsize=7
        )
        ax.set_xlim(-0.6, len(values) - 0.4)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xlabel("Component (red: rejected)", fontsize=9)
    fig.tight_layout()
    if filename is not None:
        save_figure(fig, filename)
    return fig


def _kept_sources(ica):
    """The time courses kept from before the rejected components were
    removed (see :func:`osl_ephys.preproc.functions.keep_ica_qc`), if they
    cover every rejected component; else None, to compute them from the
    data."""
    sources = getattr(ica, "osl_sources", None)
    names = {ica._ica_names[int(c)] for c in ica.exclude}
    if sources is not None and names <= set(sources.ch_names):
        return sources
    return None


def ica_sources(ica, raw):
    """The time courses of an ICA's rejected components, kept before they
    are removed from the data so that the QC can show them (in the cleaned
    data they are zero)."""
    names = [ica._ica_names[int(c)] for c in sorted(set(ica.exclude))]
    if not names:
        return None
    return ica.get_sources(raw).pick(names)


def plot_data_overview(raw, filename=None):
    """Every channel over the whole recording, per sensor type: an image of
    the channels (rows) over time (columns), colored by the standard
    deviation of the signal in each second (log scale).

    Blank stretches are data that is zero (e.g. nulled by MaxFilter); bad
    channels are labeled in red, and a strip on top marks the bad
    segments. For parcel or state time courses the rows are the parcels or
    states.
    """
    from osl_ephys.utils.picks import data_picks

    kinds = [t for t in ("mag", "grad", "eeg") if t in raw.get_channel_types()]
    groups = [
        (
            k,
            mne.pick_types(
                raw.info, meg=k if k != "eeg" else False, eeg=k == "eeg", exclude=[]
            ),
        )
        for k in kinds
    ]
    if not groups and data_picks(raw.info):
        groups = [
            (
                "parcels",
                mne.pick_channels(raw.ch_names, data_picks(raw.info), ordered=True),
            )
        ]
    if not groups:
        return None
    sfreq = raw.info["sfreq"]
    step = max(1, int(round(sfreq)))
    n_seconds = raw.n_times // step
    if n_seconds < 2:
        return None
    heights = [0.25] + [max(1.2, min(4.0, len(picks) / 40)) for _, picks in groups]
    fig, axes = plt.subplots(
        len(groups) + 1,
        1,
        figsize=(14, sum(heights) + 1),
        sharex=True,
        height_ratios=heights,
        layout="constrained",
    )
    # The bad segments, as a strip on top
    strip = axes[0]
    for a in raw.annotations:
        if a["description"].lower().startswith("bad"):
            start = a["onset"] - raw.first_time
            strip.axvspan(start, start + a["duration"], color="#c62828", lw=0)
    strip.set_yticks([])
    strip.set_ylabel("Bad", rotation=0, ha="right", va="center", fontsize=9)
    strip.set_title(
        "Size of the signal per second (standard deviation, log scale); blank: zero; "
        "red ticks: bad channels",
        loc="left",
        fontsize=10,
    )
    for ax, (kind, picks) in zip(axes[1:], groups):
        data = raw.get_data(picks=picks)[:, : n_seconds * step].reshape(
            len(picks), n_seconds, step
        )
        spread = data.std(axis=2)
        with np.errstate(divide="ignore"):
            image = np.log10(spread)
        image[spread == 0] = np.nan
        finite = image[np.isfinite(image)]
        if finite.size == 0:
            continue
        vmin, vmax = np.percentile(finite, [1, 99])
        shown = ax.imshow(
            image,
            aspect="auto",
            interpolation="nearest",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            extent=[0, n_seconds, len(picks), 0],
        )
        # The bad channels, as red ticks (their names are in the report)
        bads = [i for i, c in enumerate(picks) if raw.ch_names[c] in raw.info["bads"]]
        ax.set_yticks([i + 0.5 for i in bads])
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=6, width=1.5, color="#c62828")
        ax.set_ylabel(
            f"{kind}\n({len(picks)})", rotation=0, ha="right", va="center", fontsize=9
        )
        fig.colorbar(shown, ax=ax, pad=0.01, aspect=10).ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("Time (s)", fontsize=9)
    if filename is not None:
        save_figure(fig, filename)
    return fig


def plot_evoked(epochs, filename=None):
    """The evoked response of each condition, as the global field power per
    channel type.

    Up to eight conditions are drawn as separate lines; with more, every
    epoch is averaged together.
    """
    if epochs is None or len(epochs) == 0:
        return None
    types = [t for t in ("mag", "grad", "eeg") if t in epochs.get_channel_types()]
    if not types:
        return None
    conditions = list(epochs.event_id)
    if 1 < len(conditions) <= 8:
        evokeds = {c: epochs[c].average() for c in conditions if len(epochs[c]) > 0}
    else:
        evokeds = {"all": epochs.average()}
    fig, axes = plt.subplots(1, len(types), figsize=(6 * len(types), 4))
    for ax, ch_type in zip(np.atleast_1d(axes), types):
        mne.viz.plot_compare_evokeds(
            evokeds,
            picks=ch_type,
            combine="gfp",
            axes=ax,
            show=False,
            show_sensors=False,
            legend="upper right" if len(evokeds) > 1 else False,
        )
        ax.set_title(ch_type)
    fig.tight_layout()
    if filename is not None:
        save_figure(fig, filename)
    return fig


def plot_events(events, event_id, filename=None):
    """The events over the recording, by event code."""
    if events is None or len(events) == 0:
        return None
    fig = mne.viz.plot_events(events, event_id=event_id, show=False)
    if filename is not None:
        save_figure(fig, filename)
    return fig


def ica_reasons(ica, component):
    """Why an ICA component was rejected, from the ICA's labels: e.g.
    ``labeled by hand``, ``ECG (correlates with EEG063)``, ``EOG``, or
    ``eye blink (icalabel)``."""
    reasons = []
    name = ica._ica_names[component]
    for key, components in ica.labels_.items():
        # icalabel keeps a label per component, by its name
        if isinstance(components, str):
            if key == name and components not in ("brain", "other", "brain/other"):
                reasons.append(f"{components} (icalabel)")
            continue
        if component not in [int(c) for c in components]:
            continue
        parts = key.split("/")
        if parts[0] == "manual":
            reasons.insert(0, "labeled by hand")
        elif len(parts) == 3:
            reasons.append(f"{parts[0].upper()} (correlates with {parts[2]})")
        elif parts[0] in ("ecg", "eog"):
            if not any(r.startswith(parts[0].upper()) for r in reasons):
                reasons.append(parts[0].upper())
        else:
            reasons.append(f"{key} (icalabel)")
    # A reason per channel makes the kind-only one redundant
    reasons = [
        r
        for r in reasons
        if not (r in ("ECG", "EOG") and any(x.startswith(r + " (") for x in reasons))
    ]
    return reasons or ["unknown"]


def ica_kind(reasons):
    """The kind of artifact a rejected component was: ``ECG`` or ``EOG``
    when it matched one, else its icalabel class, else ``hand`` (labeled by
    hand only) or ``unknown``."""
    for kind in ("ECG", "EOG"):
        if any(r.startswith(kind) for r in reasons):
            return kind
    for r in reasons:
        if r.endswith("(icalabel)"):
            return r[: -len(" (icalabel)")]
    return "hand" if "labeled by hand" in reasons else "unknown"


def _count_events(raw):
    """The number of EOG and ECG events, when the channels to find them exist."""
    counts = {}
    if len(mne.pick_types(raw.info, eog=True)) > 0:
        try:
            counts["n_eog_events"] = len(
                mne.preprocessing.find_eog_events(raw, verbose=False)
            )
        except Exception as e:
            logger.warning(f"EOG events not counted: {e}")
    if len(mne.pick_types(raw.info, ecg=True)) > 0:
        try:
            events, _, _ = mne.preprocessing.find_ecg_events(raw, verbose=False)
            counts["n_ecg_events"] = len(events)
        except Exception as e:
            logger.warning(f"ECG events not counted: {e}")
    return counts


def scan_summary(raw):
    """The numbers describing a recording, for ``summary.json``."""
    summary = {
        "n_samples": int(raw.n_times),
        "sfreq": float(raw.info["sfreq"]),
        "total_duration_s": round(float(raw.times[-1]), 1),
        "n_channels": int(raw.info["nchan"]),
    }
    types, counts = np.unique(
        [channel_type(raw.info, c) for c in range(raw.info["nchan"])],
        return_counts=True,
    )
    summary["channel_types"] = {t: int(c) for t, c in zip(types, counts)}
    if raw.info["dig"]:
        names = {1: "fiducials", 2: "hpi", 3: "eeg", 4: "headshape"}
        kinds = [d["kind"] for d in raw.info["dig"]]
        summary["digitization"] = {
            name: int(sum(k == kind for k in kinds)) for kind, name in names.items()
        }
    try:
        summary["n_hpi_coils"] = len(raw.info["hpi_meas"][0]["hpi_coils"])
    except (KeyError, IndexError, TypeError):
        pass
    if len(mne.pick_types(raw.info, meg=False, ref_meg=False, stim=True)) > 0:
        events = mne.find_events(raw, min_duration=5 / raw.info["sfreq"], verbose=False)
        codes, counts = np.unique(events[:, 2], return_counts=True)
        summary["events"] = {str(c): int(n) for c, n in zip(codes, counts)}

    # Bad segments, overall and per channel type (the annotations name it)
    bad = np.zeros(raw.n_times, dtype=bool)
    per_type = {}
    for a in raw.annotations:
        if not a["description"].startswith("bad"):
            continue
        start = a["onset"] - raw.first_time
        inds = (raw.times >= start) & (raw.times <= start + a["duration"])
        bad |= inds
        for modality in ("mag", "grad", "eeg"):
            if modality in a["description"]:
                per_type.setdefault(modality, np.zeros(raw.n_times, dtype=bool))
                per_type[modality] |= inds
    summary["bad_duration_s"] = round(float(bad.sum() / raw.info["sfreq"]), 1)
    summary["bad_percent"] = round(float(100 * bad.mean()), 1)
    for modality, inds in per_type.items():
        summary[f"bad_percent_{modality}"] = round(float(100 * inds.mean()), 1)
    # Interpolated channels are kept in info["temp"] by the interpolate_bads step
    bads = raw.info["bads"] or (raw.info.get("temp") or {}).get("bads", [])
    summary["bad_channels"] = list(bads)
    summary["n_bad_channels"] = len(bads)
    return summary


def print_scan_summary(raw):
    """Print a text summary of a recording."""
    print(f"Datafile: {raw.filenames}")
    print(f"Project name: {raw.info['proj_name']}")
    print(f"Experimenter: {raw.info['experimenter']}")
    print(f"Data acquired: {raw.info['meas_date']}")
    summary = scan_summary(raw)
    print(
        f"{summary['n_samples']} samples at {summary['sfreq']} Hz - "
        f"{summary['total_duration_s']} seconds"
    )
    if "n_hpi_coils" in summary:
        print(f"{summary['n_hpi_coils']} HPI coils acquired")
    print(f"{summary['n_channels']} channels acquired")
    for name, count in summary["channel_types"].items():
        print(f"\t{name}: {count}")
    if "digitization" in summary:
        print("Digitization points")
        for name, count in summary["digitization"].items():
            print(f"\t{name}: {count}")
    if "events" in summary:
        print("Events")
        for code, count in summary["events"].items():
            print(f"\t{code}: {count}")
    print(
        f"Bad segments: {summary['bad_duration_s']}/{summary['total_duration_s']} "
        f"seconds ({summary['bad_percent']}%)"
    )
    print(f"Bad channels: {summary['bad_channels'] or 'none'}")


def save_qc_plots(
    qc_dir,
    id,
    raw,
    ica=None,
    events=None,
    event_id=None,
    epochs=None,
    custom_figures=None,
    plots="all",
    folder="preproc",
):
    """Save the preprocessing QC of a session for the report.

    Writes to ``qc_dir/<folder>/<id>/``: ``summary.json`` (the numbers of
    :func:`scan_summary`, the EOG/ECG event counts, the head movement and the
    ICA rejections) and the plots of every ``plot_*`` function in this module
    as WebP files, plus ``custom_<name>.webp`` for each custom figure.

    Parameters
    ----------
    qc_dir : str or Path
        The QC directory.
    id : str
        The session id.
    raw : mne.io.Raw
        The preprocessed data.
    ica : mne.preprocessing.ICA or list of them, optional
        The fitted ICA, for the rejected components plot. A session that ran
        ICA several times (e.g. on the MEG and then the EEG channels) passes
        them all: the plots are ``ica.webp``, ``ica_2.webp``, ...
    events, event_id : optional
        The events and their ids, for the events plot.
    epochs : mne.Epochs, optional
        The epoched data, for the evoked responses plot and the epoch counts.
    custom_figures : dict, optional
        Matplotlib figures by name, saved as ``custom_<name>.webp``.
    plots : "all" or list of str, optional
        The plots to save, by file name without the extension (``"psd"``,
        ``"sum_square"``, ...). ``"all"`` saves every plot; a short list is
        worth it for large datasets, where few plots are looked at.
    folder : str, optional
        The folder under ``qc_dir``: ``preproc``, or the name of a later
        preproc stage (see :mod:`osl_ephys.pipeline.layout`).

    Returns
    -------
    summary : dict
        What was written to ``summary.json``.
    """
    output_dir = Path(qc_dir) / folder / id
    output_dir.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", message="nperseg.*is greater than input length.*")
    warnings.filterwarnings(
        "ignore", message=".*more than 20 mm from head frame origin.*"
    )
    with headless():
        return _save_qc_plots(
            output_dir, raw, ica, events, event_id, epochs, custom_figures, plots
        )


def _save_qc_plots(
    output_dir, raw, ica, events, event_id, epochs, custom_figures, plots
):
    def wanted(name):
        return plots == "all" or name in plots

    summary = scan_summary(raw)
    summary.update(_count_events(raw))
    if event_id:
        # The names of the trigger codes, for the report's events
        summary["event_names"] = {
            str(code): str(name) for name, code in event_id.items()
        }
    icas = (
        [] if ica is None else (list(ica) if isinstance(ica, (list, tuple)) else [ica])
    )
    if icas:
        summary["ica_n_components"] = [int(i.n_components_) for i in icas]
        summary["ica_n_excluded"] = sum(len(set(i.exclude)) for i in icas)
        summary["ica_rejected"] = [
            {
                "component": str(i._ica_names[c]),
                "reasons": ica_reasons(i, c),
                **(
                    {"score": list(_score_of(getattr(i, "osl_scores", None), int(c)))}
                    if _score_of(getattr(i, "osl_scores", None), int(c))
                    else {}
                ),
            }
            for i in icas
            for c in sorted(set(int(x) for x in i.exclude))
        ]
        # A component's kind: that of its strongest score, else of its reasons
        kinds = [
            r["score"][0].split(" ")[0] if r.get("score") else ica_kind(r["reasons"])
            for r in summary["ica_rejected"]
        ]
        summary["ica_n_excluded_by_kind"] = {
            k: kinds.count(k) for k in sorted(set(kinds))
        }
    if epochs is not None:
        summary["n_epochs"] = len(epochs)
        # Epochs MNE dropped, not the events that were never epoched
        summary["n_epochs_dropped"] = int(
            sum(len(log) > 0 and tuple(log) != ("IGNORED",) for log in epochs.drop_log)
        )
        summary["epochs_per_condition"] = {
            name: int((epochs.events[:, 2] == code).sum())
            for name, code in epochs.event_id.items()
        }
    head_pos = head_movement(raw) if wanted("head_movement") else None
    if head_pos is not None and len(head_pos) > 0:
        # Largest distance from the initial position, in mm
        translation = head_pos[:, 4:7] - head_pos[0, 4:7]
        summary["head_movement_mm"] = round(
            float(np.max(np.linalg.norm(translation, axis=1)) * 1000), 1
        )
    save_summary(output_dir, summary)

    plotters = {
        "flowchart": lambda f: plot_flowchart(raw, f),
        "sum_square": lambda f: plot_sum_square(raw, f),
        "sum_square_exclude_bads": lambda f: plot_sum_square(raw, f, exclude_bads=True),
        "channel_stds": lambda f: plot_channel_stds(raw, f),
        "sensors": lambda f: plot_sensors(raw, f),
        "psd": lambda f: plot_spectra(raw, f, fmin=1, fmax=48),
        "psd_full": lambda f: plot_spectra(raw, f),
        "frequency_bands": lambda f: plot_frequency_bands(raw, f),
        "digitization": lambda f: plot_digitization(raw, f),
        "eog": lambda f: plot_eog(raw, f),
        "ecg": lambda f: plot_ecg(raw, f),
        "head_movement": lambda f: plot_head_movement(raw, f, head_pos=head_pos),
        "events": lambda f: plot_events(events, event_id, f),
        "evoked": lambda f: plot_evoked(epochs, f),
        "data_overview": lambda f: plot_data_overview(raw, f),
    }
    for n, this_ica in enumerate(icas, start=1):
        name = "ica" if n == 1 else f"ica_{n}"
        plotters[name] = lambda f, i=this_ica: plot_bad_ica(
            raw, i, f, _kept_sources(i), getattr(i, "osl_scores", None)
        )
        scores_name = "ica_scores" if n == 1 else f"ica_scores_{n}"
        if getattr(this_ica, "osl_scores", None):
            plotters[scores_name] = lambda f, i=this_ica: plot_ica_scores(
                i, i.osl_scores, f
            )
    for name, plotter in plotters.items():
        if not wanted(name):
            continue
        try:
            plotter(output_dir / f"{name}.webp")
        except Exception as e:
            logger.warning(f"QC plot {name} failed: {e}")
        plt.close("all")

    for name, fig in (custom_figures or {}).items():
        if isinstance(fig, plt.Figure):
            save_figure(fig, output_dir / f"custom_{name}.webp")
        else:
            logger.warning(f"Custom figure {name} is not a matplotlib figure; skipped.")
    return summary


def gen_report_from_fif(infiles, qc_dir, outdir=None, ftype=None, plots="all"):
    """Regenerate the QC of saved preprocessed files and the report.

    Parameters
    ----------
    infiles : str or list of str
        The preprocessed fif files (their ICA and events files are read from
        alongside them).
    qc_dir : str or Path
        The QC directory to write to.
    outdir : str or Path, optional
        The output directory, for the surfaces and coregistration QC.
    ftype : str, optional
        The fif files' suffix (``preproc-raw`` by default).
    plots : "all" or list of str, optional
        Passed to :func:`save_qc_plots`.

    Returns
    -------
    path : Path
        The report.
    """
    from osl_ephys.preproc.dataset import read_dataset
    from osl_ephys.report import generate_report

    if isinstance(infiles, (str, Path)):
        infiles = [infiles]
    suffix = f"_{ftype or 'preproc-raw'}"
    sessions = []
    for infile in infiles:
        dataset = read_dataset(str(infile), preload=True, ftype=ftype)
        # The session id is the file name without the preprocessing suffix
        id_ = Path(infile).stem
        if id_.endswith(suffix):
            id_ = id_[: -len(suffix)]
        logger.info(f"QC plots for {id_}")
        save_qc_plots(
            qc_dir,
            id_,
            dataset["raw"],
            ica=dataset.get("ica"),
            events=dataset.get("events"),
            event_id=dataset.get("event_id"),
            epochs=dataset.get("epochs"),
            plots=plots,
        )
        sessions.append({"id": id_})
    return generate_report(qc_dir, sessions, outdir)


def plot_artifact_scan(raw, output_dir):
    """The evoked responses of OHBA's artifact scan, one plot per artifact.

    The scan's events are eye movements (code 1), blinks (5), swallows (6),
    breaths (7), shrugs (8), clenches (9) and button presses (257). The EOG
    traces and the joint plots of each MEG channel type are saved as
    ``<artifact>_<type>.webp`` in ``output_dir``.
    """
    output_dir = Path(output_dir)
    events = mne.find_events(raw, min_duration=2 / raw.info["sfreq"])
    modalities = ["mag", "grad"]

    def joint_plots(name, epochs):
        evoked = epochs.average()
        for m in modalities:
            fig = evoked.plot_joint(show=False, picks=m)
            save_figure(fig, output_dir / f"{name}_{m}.webp")

    # Eye movements, with the fixation and movement periods marked
    epochs = mne.Epochs(
        raw, events, event_id={"moves": 1}, tmin=-1, tmax=16.5, preload=True
    )
    x = epochs.get_data()
    yl = np.abs(x[:, :2, :]).max() * 1.1
    fig = plt.figure(figsize=(16, 5))
    for i in range(2):
        ax = plt.subplot(1, 2, i + 1)
        for start in range(-1, 15, 1):
            color = "r" if start in (0, 4, 8, 12) else "gray"
            width = 1 if start == -1 else 2
            if start in (-1, 0, 2, 4, 6, 8, 10, 12, 14):
                ax.add_artist(
                    Rectangle((start, -yl), width, yl * 2, alpha=0.2, facecolor=color)
                )
        for t, label in [
            (-0.5, "fix"),
            (1, "Up"),
            (5, "Right"),
            (9, "Down"),
            (13, "Left"),
        ]:
            ax.text(t, yl, label, ha="center")
        ax.plot(epochs.times, x[:, i, :].T)
        ax.set_ylim(-yl, yl * 1.1)
    save_figure(fig, output_dir / "eyemove_eog.webp")
    joint_plots("eyemove", epochs)

    # Blinks
    epochs = mne.Epochs(
        raw, events, event_id={"blinks": 5}, tmin=-0.2, tmax=2, preload=True
    )
    x = epochs.get_data()
    fig = plt.figure(figsize=(16, 4))
    for i in range(2):
        ax = plt.subplot(1, 2, i + 1)
        ax.plot(epochs.times, x[:, i, :].T)
        ax.set_title(raw.ch_names[i])
    save_figure(fig, output_dir / "blink_eog.webp")
    joint_plots("blink", epochs)

    for name, code, tmin, tmax in [
        ("swallow", 6, -0.2, 2),
        ("breathe", 7, -0.5, 5),
        ("shrug", 8, -0.5, 3),
        ("clench", 9, -0.5, 3),
        ("buttonpress", 257, -0.5, 2),
    ]:
        if not np.any(events[:, 2] == code):
            continue
        epochs = mne.Epochs(
            raw, events, event_id={name: code}, tmin=tmin, tmax=tmax, preload=True
        )
        joint_plots(name, epochs)
    plt.close("all")


# The names of versions before 3
from osl_ephys.utils.misc import renamed as _renamed  # noqa: E402

plot_digitisation = _renamed(plot_digitization, "plot_digitisation")
plot_artefact_scan = _renamed(plot_artifact_scan, "plot_artefact_scan")
