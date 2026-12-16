"""Removing the reviewed components from a session's preprocessed data."""

from __future__ import annotations

import json
import logging
from copy import deepcopy

import mne

from osl_ephys.pipeline.layout import make_layout
from osl_ephys.preproc.ica.files import ica_files, review_files, session_files

logger = logging.getLogger("osl_ephys")


def apply_review(outdir, id, exclude=None, run=1, purge=False):
    """Remove a session's labeled components from its preprocessed data.

    The components come from the browser review (the labels it saved next
    to the session's ICA, e.g. ``outdir/preproc/<id>/<id>_ica-labels.txt``,
    with its bad segments annotated ``BAD_manual``) when it exists, else
    from the ICA file's
    ``exclude`` as saved by the GUI. The preprocessed file is overwritten,
    the ICA file saved with the removed components
    (marked as removed by hand), the removal recorded in the data, and the
    session's QC ICA plot and numbers updated.

    Parameters
    ----------
    outdir : str or Path
        The output directory of the run.
    id : str
        The session id.
    exclude : list of int, optional
        The components to remove instead of the labeled ones.
    run : int, optional
        Which ICA of the session, for a session with several.
    purge : bool, optional
        Delete the browser review's plots afterwards (the labels are kept).

    Returns
    -------
    message : str
        What was done.
    """
    from osl_ephys.preproc.functions import keep_ica_qc
    from osl_ephys.preproc.ica.manual.apply import apply_one, record_review
    from osl_ephys.preproc.qc import save_qc_plots
    from osl_ephys.report import save_summary

    preproc_file, qc_dir = session_files(outdir, id)
    ica_file = ica_files(outdir, id)[run - 1]
    review = review_files(outdir, id)
    if review is not None and exclude is None:
        # Every component's time course before the cleaning, for the QC plot
        # (in the cleaned data the removed components are zero)
        before = mne.preprocessing.read_ica(ica_file, verbose=False).get_sources(
            mne.io.read_raw_fif(preproc_file, preload=True, verbose=False)
        )
        message = apply_one(
            make_layout(outdir).review_dir(),
            None,
            id,
            label_path=review[0],
            bads_path=review[1],
            overwrite=True,
            purge_svgs=purge,
            raw_path=preproc_file,
            ica_path=ica_file,
            out_path=preproc_file,
        )
        if not message.startswith("ok"):
            logger.warning(f"{id}: {message}")
            return message
        ica = mne.preprocessing.read_ica(ica_file, verbose=False)
        ica.osl_sources = (
            before.pick([ica._ica_names[int(c)] for c in sorted(set(ica.exclude))])
            if ica.exclude
            else None
        )
        raw = mne.io.read_raw_fif(preproc_file, preload=True, verbose=False)
    else:
        ica = mne.preprocessing.read_ica(ica_file, verbose=False)
        if exclude is not None:
            ica.exclude = sorted(exclude)
        raw = mne.io.read_raw_fif(preproc_file, preload=True, verbose=False)
        ica.labels_["manual"] = [int(c) for c in ica.exclude]
        keep_ica_qc(ica, raw)
        ica.apply(raw, verbose=False)
        record_review(raw.info, ica.exclude)
        raw.save(preproc_file, overwrite=True, verbose=False)
        ica.save(ica_file, overwrite=True, verbose=False)
        message = f"ok: removed {len(ica.exclude)} components {sorted(int(c) for c in ica.exclude)}"
    logger.info(f"{id}: {message}")
    session_qc = qc_dir / "preproc" / id
    if session_qc.is_dir():
        # The ICA plot and numbers again; the numbers this does not work out
        # (e.g. the epochs) are kept from the preprocessing
        summary_file = session_qc / "summary.json"
        earlier = json.loads(summary_file.read_text()) if summary_file.exists() else {}
        summary = save_qc_plots(qc_dir, id, raw, ica=deepcopy(ica), plots=["ica"])
        save_summary(session_qc, {**earlier, **summary})
    return message
