"""Downloads the datasets of the tutorials and keeps them in one directory.

The files, their checksums and their URLs are listed in ``registry.txt``
beside this module, written by ``tools/make_datasets_registry.py``. A file is
downloaded the first time it is asked for, checked against its checksum and
kept under :py:func:`data_directory`, so later calls use the local copy.
"""

from __future__ import annotations

import os
from pathlib import Path

import pooch

from osl_ephys.files._fetch import DownloadError

REGISTRY = Path(__file__).with_name("registry.txt")

_POOCH = None


def data_directory() -> Path:
    """Directory the datasets are downloaded to.

    Returns
    -------
    directory : pathlib.Path
        :code:`OSL_EPHYS_DATA` if it is set, otherwise
        :code:`~/osl_ephys_data`. The datasets are large (about 900 MB per
        Wakeman-Henson recording), so they are not kept in the cache
        directory of the parcellations and surfaces, which the operating
        system may clear.
    """
    directory = os.environ.get("OSL_EPHYS_DATA")
    if directory:
        return Path(directory).expanduser()
    return Path.home() / "osl_ephys_data"


def _pooch():
    """The pooch instance for the registry, in the current data directory."""
    global _POOCH
    if _POOCH is None or Path(_POOCH.abspath) != data_directory():
        _POOCH = pooch.create(
            path=data_directory(), base_url="", registry=None, retry_if_failed=3
        )
        _POOCH.load_registry(REGISTRY)
    return _POOCH


def names() -> list[str]:
    """Every file in the registry."""
    return sorted(_pooch().registry)


def fetch(name: str, processor=None) -> Path:
    """Local path to one file of the registry, downloading it if needed.

    Parameters
    ----------
    name : str
        Its name in the registry, e.g.
        :code:`"ds000117/sub-01/ses-mri/anat/sub-01_ses-mri_acq-mprage_T1w.nii.gz"`.
    processor : callable, optional
        A pooch processor, e.g. :py:class:`pooch.Unzip`.

    Returns
    -------
    path : pathlib.Path
        The local file, or what the processor returns.

    Raises
    ------
    FileNotFoundError
        If the registry has no file with that name.
    DownloadError
        If the file could not be downloaded or does not match its checksum.
    """
    pup = _pooch()
    if name not in pup.registry:
        raise FileNotFoundError(f"'{name}' is not a file of osl_ephys.datasets.")
    # pooch creates the directory without exist_ok, which fails when several
    # processes fetch into it at once
    (data_directory() / name).parent.mkdir(parents=True, exist_ok=True)
    try:
        result = pup.fetch(name, processor=processor, progressbar=True)
    except Exception as error:
        raise DownloadError(
            f"Could not download '{name}' from {pup.get_url(name)}: {error}\n"
            "The datasets are downloaded the first time they are used, so this "
            "needs network access. On a machine without it, run 'osl-ephys "
            "download-data' somewhere that does and copy the data directory "
            f"across, then point OSL_EPHYS_DATA at it. The data directory is "
            f"currently {data_directory()}."
        ) from error
    return result if processor is not None else Path(result)
