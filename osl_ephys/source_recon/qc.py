"""The QC of the beamformer: the rank of the data it was made from, the
data and noise covariances, the dipole grid in the head, and the
beamformed power."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np

from osl_ephys.report import headless, save_figure, save_summary

logger = logging.getLogger("osl_ephys")

# The scale of each channel type, so that they can share one covariance
_SCALINGS = {"mag": 1e15, "grad": 1e13, "eeg": 1e6}


def _data(session, chantypes, frequency_range):
    """The sensor data the beamformer was made from."""
    raw = mne.io.read_raw_fif(session.preproc_file, preload=True, verbose=False)
    raw.pick(chantypes, exclude="bads")
    if frequency_range is not None:
        raw.filter(
            frequency_range[0],
            frequency_range[1],
            method="iir",
            iir_params={"order": 5, "ftype": "butter"},
            verbose=False,
        )
    return raw


def rank_numbers(raw):
    """The eigenvalues of the data's covariance (each channel type scaled to
    a common size, largest first, relative to the largest) and the rank MNE-Python
    estimates for the data."""
    data = raw.get_data(reject_by_annotation="omit")
    types = raw.get_channel_types()
    data = data * np.array([_SCALINGS.get(t, 1.0) for t in types])[:, None]
    eigenvalues = np.linalg.eigvalsh(np.cov(data))[::-1]
    eigenvalues = np.clip(eigenvalues / eigenvalues[0], 1e-20, None)
    estimated = int(sum(mne.compute_rank(raw, rank=None, verbose=False).values()))
    return eigenvalues, estimated


def plot_rank(eigenvalues, used, estimated, filename=None):
    """The eigenvalues of the data covariance, with the rank the beamformer
    used and the rank estimated for the data."""
    fig, ax = plt.subplots(figsize=(10, 3.2), layout="constrained")
    ax.semilogy(np.arange(1, len(eigenvalues) + 1), eigenvalues, color="k", lw=1)
    if used is not None:
        ax.axvline(used, color="#c62828", ls="--", lw=1.2, label=f"rank used: {used}")
    ax.axvline(
        estimated,
        color="#4e79a7",
        ls=":",
        lw=1.5,
        label=f"rank of the data (estimated): {estimated}",
    )
    ax.set_xlabel("Eigenvalue (largest first)", fontsize=9)
    ax.set_ylabel("Relative to the largest", fontsize=9)
    ax.set_title("Eigenvalues of the data covariance", loc="left", fontsize=10)
    # Above the plot, so it never covers the eigenvalues
    fig.legend(loc="outside upper right", ncols=2, frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    if filename is not None:
        save_figure(fig, filename)
    return fig


def plot_covariances(data_cov, noise_cov, info, filename=None):
    """The data and noise covariances the beamformer used, per channel type.

    The data covariance is drawn as an image (symmetric color scale). The
    noise covariance is drawn as an image too, unless it is diagonal (the
    default: each channel type's mean variance), when its diagonal is drawn
    with the data's variances for comparison.
    """
    names = [c for c in data_cov.ch_names if c in info.ch_names]
    types = {}
    for name in names:
        types.setdefault(info.get_channel_types([name])[0], []).append(name)
    if not types:
        return None
    noise_index = {c: i for i, c in enumerate(noise_cov.ch_names)}
    fig, axes = plt.subplots(
        len(types), 2, figsize=(10, 4 * len(types)), squeeze=False, layout="constrained"
    )
    for row, (kind, chans) in zip(axes, types.items()):
        scale = _SCALINGS.get(kind, 1.0) ** 2
        unit = {"mag": "fT²", "grad": "(fT/cm)²", "eeg": "µV²"}.get(kind, "")
        idx = [data_cov.ch_names.index(c) for c in chans]
        data = data_cov.data[np.ix_(idx, idx)] * scale
        limit = np.percentile(np.abs(data), 99)
        shown = row[0].imshow(data, cmap="RdBu_r", vmin=-limit, vmax=limit)
        fig.colorbar(shown, ax=row[0], shrink=0.8).ax.set_title(unit, fontsize=8)
        row[0].set_title(
            f"Data covariance, {kind} ({len(chans)} channels)", loc="left", fontsize=10
        )
        row[0].set_xlabel("Channel")
        row[0].set_ylabel("Channel")
        nidx = [noise_index[c] for c in chans if c in noise_index]
        if noise_cov["diag"]:
            noise = noise_cov.data[nidx] * scale
            row[1].plot(np.diag(data), color="0.6", lw=1, label="Data variance")
            row[1].plot(
                noise, color="tab:red", lw=1.5, label="Noise covariance (diagonal)"
            )
            row[1].set_xlabel("Channel")
            row[1].set_ylabel(unit)
            row[1].set_title(
                f"Noise covariance, {kind}: diagonal"
                + (
                    " (the mean variance)"
                    if np.ptp(noise) <= 1e-6 * np.max(noise)
                    else ""
                ),
                loc="left",
                fontsize=10,
            )
            row[1].spines[["top", "right"]].set_visible(False)
        else:
            noise = noise_cov.data[np.ix_(nidx, nidx)] * scale
            limit = np.percentile(np.abs(noise), 99)
            shown = row[1].imshow(noise, cmap="RdBu_r", vmin=-limit, vmax=limit)
            fig.colorbar(shown, ax=row[1], shrink=0.8).ax.set_title(unit, fontsize=8)
            row[1].set_title(f"Noise covariance, {kind}", loc="left", fontsize=10)
            row[1].set_xlabel("Channel")
    if noise_cov["diag"]:
        # One legend, above the plots
        fig.legend(
            *axes[0][1].get_legend_handles_labels(),
            loc="outside upper right",
            ncols=2,
            frameon=False,
            fontsize=9,
        )
    if filename is not None:
        save_figure(fig, filename)
    return fig


def save_covariance_qc(session, qc_dir, folder):
    """Save the covariance plot of a session's beamformer (from its filters
    file, which keeps the covariances it was made with)."""
    out = Path(qc_dir) / folder / session.id
    filters = mne.beamformer.read_beamformer(session.filters_file)
    info = mne.io.read_info(session.preproc_file, verbose=False)
    with headless():
        plot_covariances(
            filters["data_cov"], filters["noise_cov"], info, out / "covariance.webp"
        )


def plot_sources(grid, skull, power=None, filename=None):
    """The dipole grid inside the inner skull from three sides, and the
    beamformed power on the grid.

    Parameters
    ----------
    grid : array, shape (n_dipoles, 3)
        The dipoles, in mm, in the frame of ``skull``.
    skull : array, shape (n_points, 3)
        The inner skull surface's points, in mm.
    power : array, shape (n_dipoles,), optional
        The beamformed power of each dipole.
    filename : str, optional
        Where to save the plot.
    """
    views = [
        ("From the side", 1, 2, "back - front (mm)", "bottom - top (mm)"),
        ("From the front", 0, 2, "left - right (mm)", "bottom - top (mm)"),
        ("From above", 0, 1, "left - right (mm)", "back - front (mm)"),
    ]
    rows = 2 if power is not None else 1
    fig, axes = plt.subplots(
        rows, 3, figsize=(14, 4.4 * rows), squeeze=False, layout="constrained"
    )
    for col, (title, a, b, xlabel, ylabel) in enumerate(views):
        ax = axes[0, col]
        ax.scatter(skull[:, a], skull[:, b], s=1, color="#bbbbbb", rasterized=True)
        ax.scatter(grid[:, a], grid[:, b], s=2, color="k", rasterized=True)
        ax.set_title(
            (
                f"{title}: dipoles (black) in the inner skull (gray)"
                if col == 0
                else title
            ),
            fontsize=9,
            loc="left",
        )
        if power is not None:
            ax = axes[1, col]
            ax.scatter(skull[:, a], skull[:, b], s=1, color="#dddddd", rasterized=True)
            order = np.argsort(power)
            shown = ax.scatter(
                grid[order, a],
                grid[order, b],
                c=np.log10(power[order]),
                s=6,
                cmap="viridis",
                rasterized=True,
            )
            ax.set_title(
                "Beamformed power (log)" if col == 0 else "", fontsize=9, loc="left"
            )
            if col == 2:
                fig.colorbar(shown, ax=axes[1, :], shrink=0.8, label="log10 power")
        for ax in axes[:, col]:
            ax.set_aspect("equal")
            ax.set_xlabel(xlabel, fontsize=8)
            ax.set_ylabel(ylabel, fontsize=8)
            ax.tick_params(labelsize=7)
    if filename is not None:
        save_figure(fig, filename)
    return fig


def save_qc(session, qc_dir, folder, chantypes, frequency_range=None, rank=None):
    """Save the beamformer's QC for the report, in ``qc_dir/<folder>/<id>``:
    the rank plot, the dipole grid and power, and their numbers
    (``summary.json``).

    Parameters
    ----------
    session : osl_ephys.session.Session
        The session, after its beamformer filters were made.
    qc_dir : str or Path
        The QC directory.
    folder : str
        The stage's QC folder.
    chantypes : list of str
        The channel types the beamformer used.
    frequency_range : list of float, optional
        The band the beamformer was made in.
    rank : dict, optional
        The rank the beamformer was given.
    """
    from osl_ephys.source_recon.beamforming.lcmv import _data_and_noise_covariance

    out = Path(qc_dir) / folder / session.id
    chantypes = [chantypes] if isinstance(chantypes, str) else list(chantypes)
    summary = {}
    with headless():
        raw = _data(session, chantypes, frequency_range)
        eigenvalues, estimated = rank_numbers(raw)
        filters = mne.beamformer.read_beamformer(session.filters_file)
        used = filters.get("rank")
        used = int(used) if isinstance(used, (int, np.integer)) else None
        summary.update(
            {
                "rank_used": used,
                "rank_estimated": estimated,
                "n_dipoles": int(filters["n_sources"]),
            }
        )
        plot_rank(eigenvalues, used, estimated, out / "rank.webp")
        if filters.get("data_cov") is not None and filters.get("noise_cov") is not None:
            plot_covariances(
                filters["data_cov"],
                filters["noise_cov"],
                raw.info,
                out / "covariance.webp",
            )

        fwd = mne.read_forward_solution(session.fwd_model_file, verbose=False)
        src = fwd["src"][0]
        grid = src["rr"][src["inuse"].astype(bool)]
        # The grid in the frame of the surfaces (the scaled MRI), in mm; RHINO's
        # transforms work in mm
        grid = grid * 1000
        if src["coord_frame"] == mne.io.constants.FIFF.FIFFV_COORD_HEAD:
            trans = mne.read_trans(session.coreg.head_scaledmri_t_file)
            grid = mne.transforms.apply_trans(trans["trans"], grid)
        skull, _ = mne.read_surface(session.coreg.bet_inskull_surf_file)
        power = None
        try:
            data_cov, _ = _data_and_noise_covariance(raw, chantypes, rank or "info")
            power = mne.beamformer.apply_lcmv_cov(data_cov, filters).data[:, 0]
        except Exception as e:
            logger.warning(f"The beamformed power was not computed for the QC: {e}")
        plot_sources(grid, skull, power, out / "sources.webp")
    save_summary(out, summary)
    return summary
