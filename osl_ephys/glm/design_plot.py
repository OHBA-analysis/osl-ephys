"""A readable picture of a GLM's design: the design matrix, and the
contrasts with their weights."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def _groups(names, groups):
    """The regressors as (label, first column, number of columns): those of
    a group (e.g. the 19 regressors of codes: unique) as one."""
    member = {}
    for label, members in (groups or {}).items():
        for name in members:
            member[name] = label
    out, i = [], 0
    while i < len(names):
        label = member.get(names[i])
        if label is None:
            out.append((names[i], i, 1))
            i += 1
            continue
        n = 1
        while i + n < len(names) and member.get(names[i + n]) == label:
            n += 1
        out.append((f"{label} ({n})", i, n))
        i += n
    return out


def plot_design(design, groups=None, filename=None):
    """The design matrix and the contrasts of a GLM.

    Parameters
    ----------
    design : glmtools.design.GLMDesign
        The design (``design_matrix``, ``regressor_names``, ``contrasts``,
        ``contrast_names``).
    groups : dict, optional
        Regressors shown as one group, by label: e.g. ``{"Subject":
        ["Subject_sub-01", ...]}``.
    filename : str, optional
        Where to save the plot.
    """
    from osl_ephys.report import save_figure

    matrix = np.asarray(design.design_matrix, dtype=float)
    names = list(design.regressor_names)
    contrasts = np.atleast_2d(np.asarray(design.contrasts, dtype=float))
    contrast_names = list(design.contrast_names)
    columns = _groups(names, groups)
    n_obs, n_reg = matrix.shape
    fig, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(max(6, min(16, 1.2 + 0.5 * n_reg)), 4 + 0.35 * len(contrast_names)),
        height_ratios=[3, 0.6 + 0.3 * len(contrast_names)],
        layout="constrained",
    )
    # The design matrix: observations (rows) by regressors (columns)
    lim = np.abs(matrix).max() or 1
    top.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        vmin=-lim,
        vmax=lim,
    )
    top.set_title(
        f"Design matrix: {n_obs} observations, {n_reg} regressors",
        loc="left",
        fontsize=10,
    )
    top.set_ylabel("Observation", fontsize=9)
    # The contrasts: their weights on the regressors, written in when they fit
    lim = np.abs(contrasts).max() or 1
    bottom.imshow(
        contrasts,
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        vmin=-lim,
        vmax=lim,
    )
    bottom.set_title("Contrasts", loc="left", fontsize=10)
    bottom.set_yticks(range(len(contrast_names)))
    bottom.set_yticklabels(contrast_names, fontsize=9)
    if n_reg <= 20:
        for (r, c), w in np.ndenumerate(contrasts):
            if w:
                bottom.text(
                    c,
                    r,
                    f"{w:.3g}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if abs(w) > 0.6 * lim else "black",
                )
    for ax in (top, bottom):
        ticks = [first + (n - 1) / 2 for _, first, n in columns]
        ax.set_xticks(ticks)
        ax.set_xticklabels(
            [label for label, _, _ in columns],
            fontsize=9,
            rotation=30 if len(columns) > 4 else 0,
            ha="right" if len(columns) > 4 else "center",
        )
        # Lines between the groups of regressors
        for _, first, n in columns[1:]:
            ax.axvline(first - 0.5, color="0.5", lw=0.8)
        ax.tick_params(axis="y", labelsize=8)
    if filename is not None:
        save_figure(fig, filename)
    return fig
