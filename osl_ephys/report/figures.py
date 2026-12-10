"""Saving QC plots and numbers where the report finds them."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt


@contextmanager
def headless():
    """Draw with the Agg backend, so saving QC plots never opens a window."""
    backend = plt.get_backend()
    plt.switch_backend("Agg")
    try:
        yield
    finally:
        plt.close("all")
        plt.switch_backend(backend)


def save_figure(fig, filename: str | Path, close: bool = True) -> None:
    """Save a QC plot the way the report expects it.

    WebP files are several times smaller than PNG and look the same. The plots
    are about 1000 pixels wide, the width the report shows them at. Any other
    extension is saved with the same settings minus the WebP quality.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure.
    filename : str or Path
        Where to save it; the extension picks the format.
    close : bool, optional
        Close the figure after saving.
    """
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"dpi": 100, "bbox_inches": "tight"}
    if filename.suffix.lower() in (".webp", ".jpg", ".jpeg"):
        kwargs["pil_kwargs"] = {"quality": 80}
    fig.savefig(filename, **kwargs)
    if close:
        plt.close(fig)


def save_summary(directory: str | Path, summary: dict) -> None:
    """Write a step's numbers to ``directory/summary.json`` for the report."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / "summary.json", "w") as file:
        json.dump(summary, file, indent=2)


def read_json(path) -> dict | None:
    """Read a JSON file, or None if it has not been saved."""
    try:
        with open(path) as file:
            return json.load(file)
    except (OSError, ValueError):
        return None
