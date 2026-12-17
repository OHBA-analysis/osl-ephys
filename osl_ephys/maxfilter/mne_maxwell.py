"""Signal space separation with MNE-Python (no MaxFilter license needed).

:func:`maxwell_filter` does what the ``maxfilter`` step does with Elekta's
MaxFilter, on data in memory: it finds the bad channels (like MaxFilter's
``-autobad``), applies SSS or temporal SSS (``-st``), and optionally
compensates head movements (``-movecomp``) and moves the data to another
head position (``-trans``), with MNE-Python's
:func:`mne.preprocessing.maxwell_filter`. The results are close to
MaxFilter's but not identical.

As with MaxFilter, it should run on the recording as it is, before any
filtering or other preprocessing.
"""

from __future__ import annotations

import logging
from pathlib import Path

import mne

from osl_ephys.maxfilter.maxfilter import _SCANNER_FILES

logger = logging.getLogger("osl_ephys")


def calibration_files(scanner=None, cal=None, ctc=None) -> tuple[str, str]:
    """The fine-calibration and cross-talk files: those given, else those of
    an OHBA ``scanner`` (``"VectorView2"`` or ``"Neo"``, the same as the
    ``maxfilter`` step uses), else None (MNE-Python then works without them).

    Raises an error if a file does not exist (the OHBA files are only on
    the OHBA computers).
    """
    if scanner is not None:
        if scanner not in _SCANNER_FILES:
            raise ValueError(
                f"Unknown scanner {scanner!r}: use one of {sorted(_SCANNER_FILES)}, "
                "or give cal and ctc."
            )
        preset = _SCANNER_FILES[scanner]
        cal = cal or preset.get("cal")
        ctc = ctc or preset.get("ctc")
    for name, path in (("cal", cal), ("ctc", ctc)):
        if path is not None and not Path(path).exists():
            raise FileNotFoundError(
                f"The {name} file {path} does not exist"
                + (f" (the preset of scanner {scanner!r})" if scanner else "")
                + "."
            )
    return cal, ctc


def head_positions(raw):
    """The head position over the recording from its continuous HPI (MNE-Python's
    head position array), for movement compensation."""
    amplitudes = mne.chpi.compute_chpi_amplitudes(raw, verbose=False)
    locs = mne.chpi.compute_chpi_locs(raw.info, amplitudes, verbose=False)
    return mne.chpi.compute_head_pos(raw.info, locs, verbose=False)


def maxwell_filter(
    raw,
    scanner=None,
    cal=None,
    ctc=None,
    autobad=False,
    bads=None,
    tsss=False,
    st=10.0,
    corr=0.98,
    movecomp=False,
    trans=None,
    origin="auto",
    int_order=8,
    ext_order=3,
    head_pos_file=None,
    **kwargs,
):
    """SSS or tSSS of a recording with MNE-Python.

    Parameters
    ----------
    raw : mne.io.Raw
        The recording, unfiltered.
    scanner : str, optional
        An OHBA scanner (``"VectorView"``, ``"VectorView2"`` or ``"Neo"``),
        for its fine-calibration and cross-talk files.
    cal, ctc : str, optional
        The fine-calibration (``sss_cal.dat``) and cross-talk
        (``ct_sparse.fif``) files, in place of the scanner's.
    autobad : bool, optional
        Find the noisy and flat channels first
        (:func:`mne.preprocessing.find_bad_channels_maxwell`) and mark them
        bad, as MaxFilter's ``-autobad`` (and its ``mode: multistage``).
    bads : list of str, optional
        Channels to mark bad first, as MaxFilter's ``-bad``.
    tsss : bool, optional
        Temporal SSS, with a buffer of ``st`` seconds and a subspace
        correlation limit of ``corr`` (MaxFilter's ``-st`` and ``-corr``).
    movecomp : bool, optional
        Compensate the head movements, estimated from the continuous HPI.
    trans : str, optional
        Move the data to the head position of this recording (a fif file),
        as MaxFilter's ``-trans``; ``"default"`` moves it to MaxFilter's
        default head position (the origin 40 mm above the device origin).
    origin : "auto" or array_like, optional
        The origin of the expansion, in meters in the head frame; ``auto``
        fits a sphere to the head shape points.
    int_order, ext_order : int, optional
        The orders of the internal and external expansions.
    head_pos_file : str, optional
        Save the head positions from the continuous HPI here (MNE-Python's ``.pos``
        format), as MaxFilter's ``-hp``.
    **kwargs
        Other options of :func:`mne.preprocessing.maxwell_filter`.

    Returns
    -------
    raw : mne.io.Raw
        The data after SSS.
    """
    cal, ctc = calibration_files(scanner, cal, ctc)
    raw = raw.copy().load_data()
    if bads:
        raw.info["bads"] = sorted(set(raw.info["bads"]) | set(bads))
    if autobad:
        noisy, flat = mne.preprocessing.find_bad_channels_maxwell(
            raw,
            cross_talk=ctc,
            calibration=cal,
            origin=origin,
            int_order=int_order,
            ext_order=ext_order,
            verbose=False,
        )
        found = sorted(set(noisy + flat) - set(raw.info["bads"]))
        logger.info(
            f"Bad channels found: {', '.join(found) if found else 'none'} "
            f"(noisy: {len(noisy)}, flat: {len(flat)})"
        )
        raw.info["bads"] = list(raw.info["bads"]) + found
    head_pos = None
    if movecomp or head_pos_file:
        head_pos = head_positions(raw)
        if head_pos is None or len(head_pos) == 0:
            raise ValueError(
                "movecomp and headpos need continuous HPI, which this recording "
                "does not have."
            )
        if head_pos_file:
            mne.chpi.write_head_pos(head_pos_file, head_pos)
        if not movecomp:
            head_pos = None
    if isinstance(trans, str) and trans == "default":
        trans = (0.0, 0.0, 0.04)
    raw = mne.preprocessing.maxwell_filter(
        raw,
        origin=origin,
        int_order=int_order,
        ext_order=ext_order,
        calibration=cal,
        cross_talk=ctc,
        st_duration=st if tsss else None,
        st_correlation=corr,
        head_pos=head_pos,
        destination=trans,
        verbose=False,
        **kwargs,
    )
    logger.info(
        f"{'tSSS' if tsss else 'SSS'} applied"
        + (" with movement compensation" if movecomp else "")
        + (f", data moved to the head position of {trans}" if trans else "")
    )
    return raw
