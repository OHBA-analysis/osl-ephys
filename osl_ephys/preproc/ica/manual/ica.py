"""Orchestration: fit ICA, score it, render diagnostics, write the HTML
review pages. The actual signal helpers / matplotlib rendering /
HTML-template substitution live in sibling modules; this file is
deliberately *just* the ``manual_ica`` step (registered in
``osl_ephys.preproc.steps``).
"""

import math
from pathlib import Path

import numpy as np
import mne
from mne.preprocessing import ICA
from osl_ephys.utils.logger import log_or_print

from osl_ephys.utils import ensure_dir, proc_userargs
from .config import DEFAULT_USERARGS
from .helpers import (
    _good_mask,
    _pick_supp_channels,
    _compute_slice_ga_scores,
    _build_scores_list,
    _resolve_subject_and_outdir,
)
from .vis import (
    _plot_ic_summary,
    _render_ic_topo,
    _render_ic_zoom,
    _render_zoom_clean,
)
from .html import _write_review_html
from .io import write_label_txt


def manual_ica(dataset, userargs):
    """Fit ICA on raw EEG/MEG data and save per-IC diagnostic SVGs for
    manual review.

    ``dataset`` keys
    ----------------------------------------------------------
    Required:
      ``raw``     : ``mne.io.Raw``  --- the data to decompose.
      ``subject`` : str             --- subject ID. Must be set by an
                                        upstream extra_func; see the README
                                        for the rationale (NB: passing
                                        ``subject`` via userargs is
                                        explicitly rejected).

    Optional:
      ``target_pth`` : str | Path
          Used as a fallback when ``userargs['outdir']`` is not given;
          IC review pages land at ``target_pth / 'ica' / subject /``.
      ``slice_interval`` : float (seconds, EEG-fMRI only)
      ``tr_interval``    : float (seconds, EEG-fMRI only)
          Together these enable an *additional* per-IC residual gradient-
          artifact (GA) score: a PSD peak at a slice harmonic
          (1/slice_interval and multiples) relative to its local median and
          the strongest non-harmonic peak. One harmonic must pass both
          thresholds to trigger the GA review flag.
          Only useful for EEG-fMRI data --- if either key is absent the GA
          score is silently skipped (no ``GA L/G`` in the scores
          bar; the GA threshold userargs have no effect).

    Outputs written into ``dataset``:
      ``ica`` : ``mne.preprocessing.ICA``  --- the fitted decomposition.
                the pipeline saves it with the session's data
                (``preproc/<id>/<id>_ica.fif``).

    ``userargs`` schema
    -------------------
    The full schema lives in ``osl_ephys.preproc.ica.manual.config.DEFAULT_USERARGS``;
    it is enforced strict --- any unknown key raises a clear KeyError.
    Highlights:

      n_components, method, max_iter, seed, l_freq, picks  --- ICA fit.
      ecg_ch, eog_ch                                       --- channel selectors
                                                               (auto-pick from
                                                               ``raw.info`` if
                                                               not given).
      ecg_threshold, eog_threshold                         --- physiological thresholds.
          ECG uses a fixed CTPS threshold of 0.3, matching current MNE.
          EEG-fMRI examples explicitly use 0.1.
          EOG uses absolute Pearson correlation (default 0.35), not a z-score.
      ga_local_threshold, ga_dominance_threshold           --- two-gate GA thresholds.
      seg_len, spec_type, spec_freq_max,
        psd_resolution, zoom_window, latex_mode            --- plotting knobs.
      outdir                                               --- IC review root
                                                               (per-subject
                                                               subdirs created
                                                               underneath).

    Output layout
    -------------
    Per-IC SVG (3 rows in the main 12x5 figure):
      Row 1: topomap | segment image + ERP/ERF
      Row 2: spectrum | variance scatter + KDE histogram
      Row 3: full IC timecourse

    Plus a 12x1 zoom-window SVG per IC per ``zoom_window``-s chunk, an
    axisless "clean" strip used by the between-IC compare view, a square
    topomap SVG (also for the compare view), and clean strips per
    supplementary channel (ECG / EOG / EMG). ECG / EOG / GA scores are
    embedded in the review HTML's color-coded scores bar (the GA part
    is omitted entirely if ``slice_interval`` / ``tr_interval`` were not
    in ``dataset``).
    """
    userargs = proc_userargs(userargs, DEFAULT_USERARGS)
    ecg_threshold = userargs["ecg_threshold"]
    if (
        not isinstance(ecg_threshold, (int, float, np.number))
        or not 0 <= ecg_threshold <= 1
    ):
        raise ValueError(
            "ecg_threshold must be a numeric CTPS threshold between 0 and 1."
        )
    if not 0 <= userargs["eog_threshold"] <= 1:
        raise ValueError(
            "eog_threshold must be an absolute correlation threshold between 0 and 1."
        )

    if userargs["latex_mode"]:
        raise NotImplementedError(
            "[manual_ica] latex_mode is temporarily disabled while the zoom "
            "panel is split out of the main SVG. Re-enable later by also "
            "rendering the per-window zooms as PDFs."
        )

    # Resolve seg_len. Default 2.0 s --- matches osl-ephys bad_segments
    # window length so a 2 s bad annotation drops at most one 2 s segment
    # instead of two adjacent half-overlapping ones (which a 2.28 s = 2*TR
    # segmentation would cause). TR-multiple alignment is available by
    # passing seg_len explicitly (e.g. seg_len=2.28).
    seg_len = userargs["seg_len"]
    if seg_len is None:
        seg_len = 2.0
        log_or_print("[manual_ica] seg_len = 2.0 s (matches bad_segments window)")

    subject, ica_fdr = _resolve_subject_and_outdir(dataset, userargs)
    ensure_dir(ica_fdr)

    if userargs["fit"]:
        ica = ICA(
            n_components=userargs["n_components"],
            method=userargs["method"],
            max_iter=userargs["max_iter"],
            random_state=userargs["seed"],
        )
        raw_for_fit = (
            dataset["raw"].copy().filter(l_freq=userargs["l_freq"], h_freq=None)
        )
        ica.fit(raw_for_fit, picks=userargs["picks"])
        del raw_for_fit
        dataset["ica"] = ica
        log_or_print(f"[manual_ica] Fitted {ica.n_components_} components")
    else:
        ica = dataset.get("ica")
        if ica is None or getattr(ica, "n_components_", None) is None:
            raise ValueError(
                "[manual_ica] fit: false reviews the ICA in dataset['ica'], "
                "but there is no fitted ICA (run ica_raw or read_dataset first)."
            )
        log_or_print(
            f"[manual_ica] Reviewing the existing ICA ({ica.n_components_} components)"
        )

    if userargs["prefill_labels"]:
        # In a pipeline run the labels are kept with the session's ICA
        label_file = Path(
            (dataset.get("paths") or {}).get("ica_label_file") or ica_fdr / "label.txt"
        )
        if label_file.exists():
            log_or_print(f"[manual_ica] Keeping the labels of {label_file}")
        else:
            label_file.parent.mkdir(parents=True, exist_ok=True)
            write_label_txt(label_file, subject, ica.n_components_, ica.exclude)
            log_or_print(
                f"[manual_ica] Labels prefilled from ica.exclude: bad {sorted(ica.exclude)}"
            )

    # ECG CTPS
    ecg_scores = None
    ecg_idx_auto = []
    ecg_picks = mne.pick_types(dataset["raw"].info, ecg=True)
    ecg_ch = userargs["ecg_ch"]
    if ecg_ch is None and len(ecg_picks) > 0:
        ecg_ch = dataset["raw"].ch_names[ecg_picks[0]]
    ecg_event_times = None  # 1-D times of detected R-peaks, for zoom-row marks
    if ecg_ch is not None:
        try:
            ecg_idx_auto, ecg_scores = ica.find_bads_ecg(
                dataset["raw"],
                ch_name=ecg_ch,
                method="ctps",
                threshold=ecg_threshold,
            )
            log_or_print(f"[manual_ica] ECG CTPS auto-suggested ICs: {ecg_idx_auto}")
        except Exception as e:
            log_or_print(f"[manual_ica] ECG CTPS failed: {e}")
        try:
            from mne.preprocessing import find_ecg_events

            ecg_events, _, avg_pulse = find_ecg_events(
                dataset["raw"],
                ch_name=ecg_ch,
                verbose=False,
            )
            sample_rel = ecg_events[:, 0] - dataset["raw"].first_samp
            ecg_event_times = sample_rel / dataset["raw"].info["sfreq"]
            log_or_print(
                f"[manual_ica] {len(ecg_event_times)} R-peaks detected "
                f"(avg {avg_pulse:.1f} bpm)"
            )
        except Exception as e:
            log_or_print(f"[manual_ica] ECG event detection failed: {e}")

    # EOG correlation
    eog_scores_list = None
    eog_idx_auto = []
    eog_picks = mne.pick_types(dataset["raw"].info, eog=True)
    eog_ch = userargs["eog_ch"]
    if eog_ch is None and len(eog_picks) > 0:
        eog_ch = [dataset["raw"].ch_names[i] for i in eog_picks]
    if eog_ch is not None:
        try:
            eog_idx_auto, raw_eog_scores = ica.find_bads_eog(
                dataset["raw"],
                ch_name=eog_ch,
                measure="correlation",
                threshold=userargs["eog_threshold"],
            )
            if isinstance(raw_eog_scores, list):
                ch_names = eog_ch if isinstance(eog_ch, list) else [eog_ch]
                eog_scores_list = list(zip(ch_names, raw_eog_scores))
            else:
                ch_name = eog_ch if isinstance(eog_ch, str) else eog_ch[0]
                eog_scores_list = [(ch_name, raw_eog_scores)]
            log_or_print(f"[manual_ica] EOG corr auto-suggested ICs: {eog_idx_auto}")
        except Exception as e:
            log_or_print(f"[manual_ica] EOG correlation failed: {e}")

    # IC timecourses + good-sample bookkeeping
    sources = ica.get_sources(dataset["raw"])
    src_data = sources.get_data()
    sfreq = dataset["raw"].info["sfreq"]

    good_mask = _good_mask(dataset["raw"])
    n_bad = int((~good_mask).sum())
    if n_bad > 0:
        log_or_print(
            f"[manual_ica] {n_bad}/{len(good_mask)} samples "
            f"({n_bad/len(good_mask)*100:.2f}%) inside BAD annotations - excluded"
        )
    from mne.epochs import make_fixed_length_epochs

    epochs_src = make_fixed_length_epochs(
        sources,
        duration=seg_len,
        preload=True,
        reject_by_annotation=True,
        proj=False,
        verbose=False,
    )

    # Drop ECG R-peak events landing in bad samples
    if ecg_event_times is not None and len(ecg_event_times) > 0:
        idx = np.clip((ecg_event_times * sfreq).astype(int), 0, len(good_mask) - 1)
        keep = good_mask[idx]
        n_dropped = int((~keep).sum())
        if n_dropped > 0:
            log_or_print(
                f"[manual_ica] dropped {n_dropped} R-peaks inside BAD segments"
            )
        ecg_event_times = ecg_event_times[keep]

    eog_threshold = userargs["eog_threshold"]
    ga_local_threshold = userargs["ga_local_threshold"]
    ga_dominance_threshold = userargs["ga_dominance_threshold"]

    # residual gradient-artifact (GA) peak/base ratio --- EEG-fMRI only
    # Only computed when the caller has placed slice + TR timing into
    # `dataset` (typically by an upstream extra_func that knows the
    # acquisition is EEG-fMRI). Without these the GA score is silently
    # omitted from the per-IC scores bar in the HTML --- intentional, so
    # non-EEG-fMRI users don't see a bogus GA score. The info
    # log below tells EEG-fMRI users that they're missing the feature so
    # they can wire `dataset['slice_interval']` / `dataset['tr_interval']`
    # in their pipeline.
    slice_scores = None
    if "slice_interval" in dataset and "tr_interval" in dataset:
        try:
            slice_scores = _compute_slice_ga_scores(
                src_data,
                sfreq,
                dataset["slice_interval"],
                dataset["tr_interval"],
                good_mask=good_mask,
                fmin=userargs["ga_fmin"],
                fmax=userargs["ga_fmax"],
                dominance_fmin=userargs["ga_dominance_fmin"],
                peak_window=userargs["ga_peak_window"],
                base_window=userargs["ga_base_window"],
                local_threshold=ga_local_threshold,
                dominance_threshold=ga_dominance_threshold,
            )
            log_or_print(
                "[manual_ica] residual GA scores computed "
                f"(max local={slice_scores['peak_to_local'].max():.2f}, "
                "max dominance="
                f"{slice_scores['peak_to_elsewhere'].max():.2f})"
            )
        except Exception as e:
            log_or_print(f"[manual_ica] residual GA ratios failed: {e}")
            slice_scores = None
    else:
        log_or_print(
            "[manual_ica] residual GA scoring skipped --- not in dataset. "
            "If this is EEG-fMRI data, set dataset['slice_interval'] and "
            "dataset['tr_interval'] (seconds) in an upstream extra_func to "
            "enable per-IC GA scoring."
        )

    # Auto-flag based on USER thresholds (not MNE's defaults) so the SVG
    # title color stays in sync with the HTML scores bar.
    flagged_ics = set()
    if ecg_scores is not None:
        flagged_ics |= {
            i
            for i in range(ica.n_components_)
            if abs(float(ecg_scores[i])) >= ecg_threshold
        }
    for _ch, _sc in eog_scores_list or []:
        flagged_ics |= {
            i for i in range(ica.n_components_) if abs(float(_sc[i])) > eog_threshold
        }
    if slice_scores is not None:
        flagged_ics |= {
            i
            for i in range(ica.n_components_)
            if slice_scores["peak_to_local"][i] > ga_local_threshold
            and slice_scores["peak_to_elsewhere"][i] > ga_dominance_threshold
        }

    zoom_window = userargs["zoom_window"]
    n_zoom = max(1, math.ceil((src_data.shape[1] / sfreq) / zoom_window))

    supp_chs = _pick_supp_channels(dataset["raw"])
    n_supp = len(supp_chs)
    log_or_print(
        f"[manual_ica] {ica.n_components_} ICs x ({1} main + {n_zoom} zoom + "
        f"1 topo + {n_zoom} clean) SVGs + {n_supp} supp x {n_zoom} clean"
    )

    # Per-stage failure counters --- a *systematic* render bug surfaces as
    # one summary line at the end ("47/N zoom failed") rather than 47
    # near-identical tracebacks.
    fail_counts = {"main": 0, "topo": 0, "zoom": 0, "clean": 0, "supp": 0}
    n_zoom_attempts = ica.n_components_ * n_zoom
    n_supp_attempts = n_supp * n_zoom

    if n_supp:
        supp_data = dataset["raw"].get_data(picks=[d for d, _ in supp_chs])
        for i_ch, (disp, safe) in enumerate(supp_chs):
            for w in range(n_zoom):
                try:
                    _render_zoom_clean(
                        supp_data[i_ch],
                        sfreq,
                        ica_fdr / "zoomed_clean" / f"supp_{safe}_w{w:02d}.svg",
                        w,
                        zoom_window,
                        good_mask=good_mask,
                    )
                except Exception as e:
                    fail_counts["supp"] += 1
                    log_or_print(f"[manual_ica] supp zoom {disp} w{w} failed: {e}")

    for ic_idx in range(ica.n_components_):
        try:
            _plot_ic_summary(
                ica,
                dataset["raw"],
                ic_idx,
                src_data,
                ica_fdr,
                epochs_src=epochs_src,
                good_mask=good_mask,
                is_flagged=ic_idx in flagged_ics,
                latex_mode=False,
                seg_len=seg_len,
                spec_type=userargs["spec_type"],
                spec_freq_max=userargs["spec_freq_max"],
                psd_resolution=userargs["psd_resolution"],
                zoom_window=zoom_window,
                ecg_event_times=ecg_event_times,
            )
        except Exception as e:
            fail_counts["main"] += 1
            log_or_print(f"[manual_ica] main plot failed for IC {ic_idx}: {e}")
        try:
            _render_ic_topo(ica, ic_idx, ica_fdr)
        except Exception as e:
            fail_counts["topo"] += 1
            log_or_print(f"[manual_ica] topo IC {ic_idx} failed: {e}")
        for w in range(n_zoom):
            try:
                _render_ic_zoom(
                    ic_idx,
                    w,
                    src_data,
                    sfreq,
                    good_mask,
                    ica_fdr,
                    zoom_window=zoom_window,
                    ecg_event_times=ecg_event_times,
                )
            except Exception as e:
                fail_counts["zoom"] += 1
                log_or_print(f"[manual_ica] zoom IC {ic_idx} w{w} failed: {e}")
            try:
                _render_zoom_clean(
                    src_data[ic_idx],
                    sfreq,
                    ica_fdr / "zoomed_clean" / f"ic_{ic_idx:03d}_w{w:02d}.svg",
                    w,
                    zoom_window,
                    good_mask=good_mask,
                )
            except Exception as e:
                fail_counts["clean"] += 1
                log_or_print(f"[manual_ica] clean zoom IC {ic_idx} w{w} failed: {e}")

    log_or_print(f"[manual_ica] Plots saved to {ica_fdr}")
    summary = (
        f"[manual_ica] render summary: "
        f"main {fail_counts['main']}/{ica.n_components_}, "
        f"topo {fail_counts['topo']}/{ica.n_components_}, "
        f"zoom {fail_counts['zoom']}/{n_zoom_attempts}, "
        f"clean {fail_counts['clean']}/{n_zoom_attempts}, "
        f"supp {fail_counts['supp']}/{n_supp_attempts} failed"
    )
    if any(fail_counts.values()):
        log_or_print("WARNING: " + summary)
    else:
        log_or_print(summary)

    scores_list = _build_scores_list(
        ica.n_components_,
        ecg_scores,
        ecg_idx_auto,
        ecg_threshold,
        eog_scores_list,
        eog_idx_auto,
        eog_threshold,
        slice_scores=slice_scores,
        ga_local_threshold=ga_local_threshold,
        ga_dominance_threshold=ga_dominance_threshold,
    )
    html_path = _write_review_html(
        ica.n_components_,
        subject,
        ica_fdr,
        flagged_ics=flagged_ics,
        scores_list=scores_list,
        n_zoom=n_zoom,
        total_dur=src_data.shape[1] / sfreq,
        zoom_window=zoom_window,
        supp_chs=supp_chs,
    )
    log_or_print(f"[manual_ica] Review page -> {html_path}")
    return dataset


def _review_files(dataset, ica_path):
    """The browser review's labels and bad segments of the ICA a pipeline
    stage applies: next to that ICA, in the folder of the stage that fitted
    it (found from the session's records), or this stage's if it was fitted
    in this stage."""
    from osl_ephys.pipeline import provenance
    from osl_ephys.pipeline.layout import make_layout

    paths = dataset["paths"]
    if ica_path is None:
        return Path(paths["ica_label_file"]), Path(paths["bad_segments_file"])
    layout = make_layout(paths["outdir"])
    session = dataset["session"]
    for entry in reversed(provenance.read_records(paths["record_file"])):
        if str((entry.get("outputs") or {}).get("ica")) == str(ica_path):
            stage = provenance.stage_of(entry)
            labels, bads = layout.ica_label_files(session, stage)
            return Path(labels), Path(bads)
    labels, bads = layout.ica_label_files(session, "preproc")
    return Path(labels), Path(bads)


def _reviewed_components(dataset, ica, ica_path):
    """The components the browser review labeled bad, and its bad segments
    (seconds from the start of the recording, with durations)."""
    from .io import parse_bads_txt, parse_label_txt

    label_path, bads_path = _review_files(dataset, ica_path)
    if not label_path.exists():
        raise FileNotFoundError(
            f"[apply_ica] The ICA of session '{dataset['session']['id']}' has not "
            f"been reviewed: there is no {label_path}. Review it in the browser "
            "(osl-ephys ica review <outdir> --browser), or give bad_ics."
        )
    bad_ics, _, n_unlabeled, problems = parse_label_txt(
        label_path, expected_components=ica.n_components_
    )
    if problems:
        raise ValueError(
            f"[apply_ica] {label_path} has {len(problems)} lines that cannot be "
            "read: " + " | ".join(problems[:3])
        )
    if n_unlabeled:
        raise ValueError(
            f"[apply_ica] The review of session '{dataset['session']['id']}' is "
            f"not finished: {n_unlabeled} components have no label ({label_path})."
        )
    bad_segments = parse_bads_txt(bads_path) if bads_path.exists() else []
    log_or_print(f"[apply_ica] The review's labels: {label_path}")
    return list(bad_ics), bad_segments


def apply_ica(dataset, userargs):
    """Apply a saved ICA, removing the components labeled bad.

    The in-pipeline counterpart to ``osl-ephys ica apply``. In a pipeline
    run, the components are those the browser review (``manual_ica`` and
    ``osl-ephys ica review <outdir> --browser``) labeled bad for each
    session, and its bad segments are annotated ``BAD_manual``; a session
    whose review is missing or unfinished fails with a message saying so.
    ``bad_ics`` gives the components instead (the same for every session,
    so mostly for one session).

    The ICA is the one in ``dataset['ica']`` (fitted earlier in the stage),
    else the one the stages before it wrote for the session (found from its
    records), and the stage saves the applied ICA with its other files.
    Outside a pipeline run the ICA is loaded from, and saved back to,
    ``dataset['target_pth']/<subject>/<subject>_ica.fif``, so ``dataset``
    must carry ``subject`` and ``target_pth`` (set by the project's
    ``initialize``), and ``bad_ics`` is needed.

    Userargs:
      - bad_ics (list[int]): the components to remove, instead of the
        review's labels.
      - load_from_disk (bool): force a reload of the saved ICA even if one is
        already on ``dataset['ica']`` (default False).
    """
    from osl_ephys.preproc.ica.manual.apply import record_review

    userargs = proc_userargs(
        userargs,
        {
            "bad_ics": None,
            "load_from_disk": False,
        },
    )

    in_pipeline = bool(dataset.get("paths"))
    if in_pipeline:
        # The session's ICA from the stages before (None: fitted in this stage)
        ica_path = (dataset.get("inputs") or {}).get("ica")
    else:
        missing = [k for k in ("subject", "target_pth") if dataset.get(k) is None]
        if missing:
            raise KeyError(
                f"apply_ica needs dataset{missing} -- set them in your project "
                f"'initialize' extra_func (subject names the ICA folder, "
                f"target_pth is its root)."
            )
        subject = dataset["subject"]
        ica_path = Path(dataset["target_pth"]) / subject / f"{subject}_ica.fif"

    if userargs["load_from_disk"] or dataset.get("ica") is None:
        if ica_path is None:
            raise ValueError(
                "[apply_ica] There is no ICA to apply: fit one earlier in the "
                "stage (ica_raw or manual_ica), or in a stage before it."
            )
        log_or_print(f"[apply_ica] Loading ICA from {ica_path}")
        ica = mne.preprocessing.read_ica(str(ica_path))
        dataset["ica"] = ica
    else:
        ica = dataset["ica"]

    bad_segments = []
    if userargs["bad_ics"] is not None:
        bad_ics = list(userargs["bad_ics"])
    elif in_pipeline:
        bad_ics, bad_segments = _reviewed_components(dataset, ica, ica_path)
    else:
        bad_ics = []
    ica.exclude = bad_ics
    log_or_print(f"[apply_ica] Excluding ICs {bad_ics} and applying to raw.")

    ica.labels_["manual"] = [int(c) for c in bad_ics]
    from osl_ephys.preproc.functions import keep_ica_qc

    raw = dataset["raw"]
    if bad_segments:
        # The review's times are from the start of the recording; MNE's
        # annotations from its time origin (with first_samp)
        raw.annotations.append(
            [start + raw.first_time for start, _ in bad_segments],
            [duration for _, duration in bad_segments],
            ["BAD_manual"] * len(bad_segments),
        )
    keep_ica_qc(ica, raw)
    dataset["raw"] = ica.apply(raw.copy())
    if in_pipeline:
        record_review(dataset["raw"].info, bad_ics, len(bad_segments))
    else:
        # (In a pipeline run the stage saves it with the session's files)
        ica.save(str(ica_path), overwrite=True)
    return dataset
