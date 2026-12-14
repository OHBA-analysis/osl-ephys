"""Collecting what the report shows: the stages, their lanes, and for each
stage its table, tabs and panels, from the QC directory, the output
directory and the record of the stages (``pipeline.json``)."""

from __future__ import annotations

import re
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from osl_ephys.pipeline import manifest
from osl_ephys.pipeline.layout import make_layout
from osl_ephys.report import content
from osl_ephys.report.figures import read_json

LOG_LINES = 40


# ---- The stages and their lanes -------------------------------------------------


def recorded_stages(
    qc_dir: Path, outdir: Path | None = None, sessions=None
) -> list[dict]:
    """The stages whose QC is in the QC directory, in the order they ran.

    Runs record their stages in ``qc_dir/pipeline.json`` (see
    :mod:`osl_ephys.pipeline.record`). For a QC directory without it (from
    an earlier version, or QC saved outside ``run_batch``), the sections
    whose QC is there, one stage each, with the steps (and custom code)
    recorded in a session's data, when the output directory is known.
    """
    from osl_ephys.pipeline import record

    stages = record.load(qc_dir / "pipeline.json")
    if stages:
        return stages
    recorded = _recorded_in_data(outdir, sessions)
    found = []
    for section, folders in [
        ("preproc", ["preproc"]),
        ("coreg", ["surfaces", "coreg"]),
        ("source_recon", ["src"]),
        ("parcellation", ["parc"]),
        ("group", ["group", "sign_flip"]),
    ]:
        if any((qc_dir / f).is_dir() for f in folders):
            level = "group" if section == "group" else "session"
            stage = {
                "name": section,
                "section": section,
                "level": level,
                "by": None,
                "steps": [],
            }
            stage.update(recorded.get(section, {}))
            found.append(stage)
    return found


def _recorded_in_data(outdir, sessions) -> dict:
    """The steps (as a stage's ``config`` and ``steps``) and custom code of
    each section, as a session's data records them (see
    :func:`osl_ephys.pipeline.provenance.get_pipeline`): of the first session
    whose most processed file is found."""
    import mne

    from osl_ephys.pipeline import provenance

    if outdir is None or not sessions:
        return {}
    # The data files the session's stages wrote, the last first
    written = [
        path
        for entry in reversed(
            provenance.read_records(make_layout(outdir).record_file(sessions[0]))
        )
        for kind, path in (entry.get("outputs") or {}).items()
        if kind == "raw" and str(path).endswith(".fif")
    ]
    for path in written + [make_layout(outdir).preproc_file(sessions[0], "preproc")]:
        if Path(path).exists():
            info = mne.io.read_info(path, verbose=False)
            break
    else:
        return {}
    code = provenance.read_code(info)
    found = {}
    for item in provenance.get_pipeline(info):
        ((section, value),) = item.items()
        if section == "meta" or section in found:
            continue
        steps = value.get("steps", []) if isinstance(value, dict) else value or []
        names = [next(iter(s)) if isinstance(s, dict) else s for s in steps]
        found[section] = {
            "config": {section: steps},
            "steps": names,
            "code": {k: v for k, v in code.items() if k in names},
        }
    return found


def _steps(stage: dict) -> list[dict]:
    """A stage's steps with their options, and whether each is a custom
    step (one osl-ephys does not provide)."""
    from osl_ephys.pipeline import config as cfg
    from osl_ephys.pipeline import registry

    if stage.get("config"):
        ((section, value),) = stage["config"].items()
        raw = value.get("steps") or [] if isinstance(value, dict) else value or []
        steps = [cfg._normalize_step(section, s) for s in raw]
    else:
        steps = [(name, {}) for name in stage.get("steps", [])]
    out = []
    for name, options in steps:
        try:
            per = registry.find_function(name, stage["section"]).per
            custom = False
        except LookupError:
            per, custom = "session", True
        code = (stage.get("code") or {}).get(name)
        out.append(
            {
                "name": name,
                "options": options,
                "custom": custom or code is not None,
                "per": per,
                "code": code,
            }
        )
    return out


def _lane(stage: dict) -> str:
    """The lane of a stage: session, all (group stages on all sessions), or
    the column a group stage groups the sessions by."""
    if stage["level"] == "session":
        return "session"
    by = stage.get("by")
    return "_".join(by) if by else "all"


def lanes(keys) -> list[dict]:
    """The lanes in the order of the pipeline's levels, with their colors."""
    order = ["session", "subject", "visit"]
    keys = sorted(
        set(keys),
        key=lambda k: (order.index(k) if k in order else len(order), k == "all"),
    )
    out, others = [], iter(content.OTHER_COLORS * 4)
    for key in keys:
        color = content.LANE_COLORS.get(key) or next(others)
        if key == "session":
            label, sub = "Per session", "each recording"
        elif key == "all":
            label, sub = "All sessions", "together"
        elif key == "subject":
            label, sub = "Per subject", "shared by its sessions"
        else:
            label, sub = f"Per {key.replace('_', ' and ')}", "its sessions together"
        out.append(
            {
                "key": key,
                "label": label,
                "sub": sub,
                "color": color,
                "light": _light(color),
            }
        )
    return out


def _light(color: str, amount: float = 0.84) -> str:
    """A color mixed with white, for backgrounds."""
    rgb = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(c + (255 - c) * amount):02x}" for c in rgb)


# ---- Sessions ---------------------------------------------------------------------


def complete_sessions(sessions: list[dict], outdir: Path | None) -> list[dict]:
    """The sessions with their subject and head model, also when the run was
    given only their ids: then they are read from the session's record."""
    out = []
    for session in sessions:
        session = dict(session)
        if outdir is not None and not {"subject", "head_model_id", "mri_id"} <= set(
            session
        ):
            from osl_ephys.pipeline.chain import recorded_session

            for key, value in recorded_session(
                make_layout(outdir), session["id"]
            ).items():
                session.setdefault(key, value)
        session.setdefault("subject", session["id"])
        session.setdefault("head_model_id", session["id"])
        out.append(session)
    return out


def copy_plots(sessions: list[dict], qc_dir: Path, outdir: Path) -> None:
    """Copy the surface and coregistration plots into the QC directory, once
    per subject and head model, as WebP. Surface extraction and
    coregistration save their plots with their outputs; the report reads
    every plot from the QC directory. Plots that have not changed since they
    were last copied are skipped."""
    layout = make_layout(outdir)
    copies = []
    # Once per MRI (a subject's, or each of a subject's several)
    for mri, members in manifest.by_mri(sessions).items():
        surfaces_dir = layout.surfaces_dir(members[0])
        for name in ("surfaces", "mni_registration"):
            copies.append(
                (
                    surfaces_dir / f"{name}.png",
                    qc_dir / "surfaces" / mri / f"{name}.webp",
                )
            )
    for head_model in sorted({s["head_model_id"] for s in sessions}):
        # The folder of a head model, found through one of its sessions
        member = next(s for s in sessions if s["head_model_id"] == head_model)
        coreg_dir = layout.coreg_dir(member)
        copies.append(
            (coreg_dir / "coreg.png", qc_dir / "coreg" / head_model / "coreg.webp")
        )

    def copy(files):
        source, destination = files
        if not source.exists():
            return
        if (
            destination.exists()
            and destination.stat().st_mtime >= source.stat().st_mtime
        ):
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Moved into place when complete, so an interrupted copy is redone
        temporary = destination.with_suffix(".tmp")
        Image.open(source).save(temporary, "WEBP", quality=80)
        temporary.replace(destination)

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(copy, copies))


# ---- Plots and tabs ------------------------------------------------------------------


def _plot_key(path: str) -> str:
    """The key of a plot's caption in content.PLOTS, from its file name."""
    stem = Path(path).stem
    if stem in content.PLOTS:
        return stem
    stem = re.sub(r"_\d+$", "", stem)  # ica_2: the second ICA
    if stem in content.PLOTS:
        return stem
    return next((key for key in content.PLOTS if stem.endswith(key)), stem)


def _any_saved(qc_dir: Path, pattern: str) -> bool:
    """Whether any session (subject, head model, unit) saved a plot."""
    wildcard = re.sub(r"\{(id|subject|head_model|unit)\}", "*", pattern)
    return next(qc_dir.glob(wildcard), None) is not None


def _discovered(qc_dir: Path, folder: str, pattern: str) -> list[str]:
    """Plots whose names are not fixed (custom figures, a session's further
    ICA runs) that any session saved in a stage's QC folder."""
    base = qc_dir / folder
    names = sorted({p.name for p in base.glob(f"*/{pattern}")}) if base.is_dir() else []
    return [f"{folder}/{{id}}/{name}" for name in names]


def _tabs(
    qc_dir: Path, templates, folder: str, extra: dict | None = None
) -> list[dict]:
    """A stage's tabs with the plots any session saved: those of the
    templates, and extra plots by tab. A tab without plots is left out,
    unless it has a panel."""
    tabs = []
    for name, card, plots in templates:
        plots = [p.replace("{folder}", folder) for p in plots] + (extra or {}).get(
            name, []
        )
        plots = [p for p in plots if _any_saved(qc_dir, p)]
        if plots or card:
            tabs.append({"name": name, "card": card, "plots": plots})
    for name, plots in (extra or {}).items():
        if name not in [t["name"] for t in tabs]:
            plots = [p for p in plots if _any_saved(qc_dir, p)]
            if plots:
                tabs.insert(
                    len(tabs) - 1 if tabs and tabs[-1]["name"] == "Log" else len(tabs),
                    {"name": name, "card": None, "plots": plots},
                )
    return tabs


def _custom_plots(qc_dir: Path, stage_name: str, folder: str | None) -> list[str]:
    """The figures of a stage's custom and GLM steps: in its preproc QC
    folder (custom_<name>.webp) or, for the other sections, in
    qc_dir/custom/<id>/<stage>_<name>.webp."""
    plots = _discovered(qc_dir, folder, "custom_*.webp") if folder else []
    if (qc_dir / "custom").is_dir():
        names = sorted(
            {p.name for p in (qc_dir / "custom").glob(f"*/{stage_name}_*.webp")}
        )
        plots += [f"custom/{{id}}/{name}" for name in names]
    return plots


def _split_design(plots: list[str]) -> dict:
    """A preproc stage's custom figures by tab: the GLM's design in its own
    tabs, any other figure under Custom."""
    # The design before its checks
    out = {"Design": [], "Design checks": [], "Custom": []}
    for p in plots:
        name = Path(p).stem
        if name.endswith("glmdesign_summary"):
            out.setdefault("Design", []).append(p)
        elif "glmdesign_" in name:
            out.setdefault("Design checks", []).append(p)
        else:
            out.setdefault("Custom", []).append(p)
    return {k: v for k, v in out.items() if v}


# ---- The views of the stages -----------------------------------------------------------


def _log_tail(outdir: Path | None, stage: dict, id_: str) -> dict | None:
    """The end of a session's log of a stage, and where the whole log is."""
    if outdir is None:
        return None
    candidates = []
    if stage.get("logs"):
        logs = Path(stage["logs"])
        candidates.append(logs if logs.is_absolute() else outdir / logs)
    candidates.append(outdir / "logs")
    for folder in candidates:
        for name in (f"{id_}.log", f"{id_}.log.err"):
            path = folder / name
            if path.exists():
                lines = path.read_text(errors="replace").splitlines()
                return {"lines": lines[-LOG_LINES:], "path": str(path)}
    return None


def _number(value):
    return (
        value
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else None
    )


def _preproc_values(summary: dict) -> dict:
    """The numbers of a preproc stage's table, from a session's summary."""
    s = summary
    duration = _number(s.get("total_duration_s"))
    minutes = duration / 60 if duration else None
    kinds = s.get("ica_n_excluded_by_kind") or {}
    epochs = s.get("epochs_per_condition") or {}
    n_epochs, dropped = s.get("n_epochs"), s.get("n_epochs_dropped")
    values = {
        "duration": duration,
        "bad_percent": s.get("bad_percent"),
        "bad_mag": s.get("bad_percent_mag"),
        "bad_grad": s.get("bad_percent_grad"),
        "bad_eeg": s.get("bad_percent_eeg"),
        "n_bad_channels": s.get("n_bad_channels"),
        "ica_total": s.get("ica_n_excluded"),
        "ica_ecg": kinds.get("ECG", 0) if "ica_n_excluded_by_kind" in s else None,
        "ica_eog": kinds.get("EOG", 0) if "ica_n_excluded_by_kind" in s else None,
        "heart_rate": (
            round(s["n_ecg_events"] / minutes, 1)
            if minutes and s.get("n_ecg_events") is not None
            else None
        ),
        "blink_rate": (
            round(s["n_eog_events"] / minutes, 1)
            if minutes and s.get("n_eog_events") is not None
            else None
        ),
        "head_movement": s.get("head_movement_mm"),
        "n_epochs": n_epochs,
        "min_condition": min(epochs.values()) if epochs else None,
        "dropped_pct": (
            round(100 * dropped / (n_epochs + dropped), 1)
            if n_epochs is not None and dropped is not None and n_epochs + dropped
            else None
        ),
    }
    return {k: v for k, v in values.items() if v is not None}


def _preproc_details(summary: dict) -> dict:
    """The facts of a session's Summary and Artifacts panels."""
    if "digitisation" in summary:
        # (its name in the QC of a run before version 3)
        summary = {**summary, "digitization": summary["digitisation"]}
    keys = (
        "sfreq",
        "total_duration_s",
        "channel_types",
        "n_hpi_coils",
        "digitization",
        "events",
        "event_names",
        "bad_percent",
        "bad_percent_mag",
        "bad_percent_grad",
        "bad_percent_eeg",
        "bad_channels",
        "ica_n_components",
        "ica_rejected",
        "ica_n_excluded",
        "n_ecg_events",
        "n_eog_events",
        "epochs_per_condition",
        "n_epochs_dropped",
        "meas_month",
    )
    return {k: summary[k] for k in keys if k in summary}


def _columns(keys: list[str]) -> list[dict]:
    """The columns of a table, with how each is flagged."""
    return [{"key": k, **content.METRICS.get(k, content.metric(k))} for k in keys]


def _keep_present(columns: list[dict], rows: list[dict]) -> list[dict]:
    """The columns any row has a value for."""
    return [
        c for c in columns if any(r["values"].get(c["key"]) is not None for r in rows)
    ]


def preproc_view(stage, sessions, qc_dir, outdir, first, metrics=None):
    """A preproc (or maxfilter) stage: a table of sessions and their plots."""
    from osl_ephys.pipeline.layout import qc_folder, review_folder

    class _S:
        name, section = stage["name"], stage["section"]

    folder = qc_folder(_S, "preproc")
    # The numbers of the steps the stage ran; all of them when its steps
    # are not known (a QC directory from an earlier version)
    steps = [s["name"] for s in stage["steps"]] or list(content.STEP_METRICS)
    keys = list(content.FIRST_PREPROC_METRICS) if first else []
    for name in steps:
        keys += content.STEP_METRICS.get(name, [])
    keys = list(OrderedDict.fromkeys(keys))
    rows = []
    for session in sessions:
        summary = read_json(qc_dir / folder / session["id"] / "summary.json") or {}
        values = _preproc_values(summary)
        if first:
            # The manifest's own columns (e.g. notes taken at the scanner)
            for key, value in session.items():
                if key not in content.MANIFEST_COLUMNS and isinstance(
                    value, (str, int, float, bool)
                ):
                    values[key] = value
        if metrics is not None and session["id"] in metrics.index:
            values.update(
                {
                    k: _number(v) if _number(v) is not None else v
                    for k, v in metrics.loc[session["id"]].items()
                }
            )
        rows.append(
            _row(
                session,
                values,
                _preproc_details(summary),
                _log_tail(outdir, stage, session["id"]),
            )
        )
    # The ICA review pages of each session (made by manual_ica), to open from
    # the Artifacts tab
    review = qc_dir / review_folder(stage["name"])
    for row in rows:
        page = review / row["id"] / "single_ic.html"
        if page.exists():
            row["details"]["ica_review"] = page.relative_to(qc_dir).as_posix()
    # The manifest's and the caller's own columns, after the stage's
    extra = list(
        OrderedDict.fromkeys(
            k
            for r in rows
            for k in r["values"]
            if k not in keys and k not in content.METRICS
        )
    )
    columns = _keep_present(_columns(keys) + _columns(extra), rows)
    tabs = _tabs(
        qc_dir,
        content.PREPROC_TABS,
        folder,
        {
            "Artifacts": _discovered(qc_dir, folder, "ica_[0-9]*.webp"),
            **_split_design(_custom_plots(qc_dir, stage["name"], folder)),
        },
    )
    # The ICA panel only for a stage that has an ICA (e.g. not for a stage
    # that fits first-level GLMs)
    has_ica = not stage["steps"] or any(
        "ica" in s["name"] or s["name"] == "slice_reject" for s in stage["steps"]
    )
    tabs = [t for t in tabs if t["name"] != "Artifacts" or t["plots"] or has_ica]
    return {"table": "sessions", "columns": columns, "rows": rows, "tabs": tabs}


def _row(session, values, details=None, log=None):
    return {
        "id": session["id"],
        "subject": session["subject"],
        "head_model": session["head_model_id"],
        "values": values,
        "details": details or {},
        "log": log,
    }


def coreg_view(stage, sessions, qc_dir, outdir):
    """The per-session part of a coreg stage: the coregistration."""
    rows = []
    for session in sessions:
        coreg = {}
        if outdir is not None:
            coreg = read_json(
                make_layout(outdir).coreg_dir(session, stage["name"]) / "coreg.json"
            )
        values = {
            "coreg_rms": (coreg or {}).get("rms"),
            "coreg_max": (coreg or {}).get("max"),
        }
        rows.append(
            _row(
                session,
                {k: v for k, v in values.items() if v is not None},
                log=_log_tail(outdir, stage, session["id"]),
            )
        )
    tabs = _tabs(
        qc_dir,
        content.COREG_TABS,
        "coreg",
        {"Custom": _custom_plots(qc_dir, stage["name"], None)},
    )
    return {
        "table": "sessions",
        "columns": _keep_present(_columns(["coreg_rms", "coreg_max"]), rows),
        "rows": rows,
        "tabs": tabs,
        "head_model_tabs": ["Coregistration"],
    }


def surfaces_view(stage, sessions, qc_dir, outdir):
    """The per-subject part of a coreg stage: the surfaces of each subject's
    MRI and their registration to MNI space."""
    rows = []
    for subject, members in manifest.by_mri(sessions).items():
        surfaces_dir = make_layout(outdir).surfaces_dir(members[0]) if outdir else None
        reg = (
            read_json(surfaces_dir / "mni_registration.json") if surfaces_dir else None
        ) or {}
        used = reg.get("used")
        values = {
            "sessions": len(members),
            "registration": used,
            "mni_overlap": (reg.get(used) or {}).get("dice"),
            "mni_mi": (reg.get(used) or {}).get("mutual_information"),
        }
        rows.append(
            {
                "id": subject,
                "subject": subject,
                "head_model": subject,
                "values": {k: v for k, v in values.items() if v is not None},
                "details": {},
                "log": None,
            }
        )
    tabs = _tabs(qc_dir, content.SURFACES_TABS, "surfaces")
    return {
        "table": "subjects",
        "columns": _keep_present(
            _columns(["sessions", "registration", "mni_overlap", "mni_mi"]), rows
        ),
        "rows": rows,
        "tabs": tabs,
    }


def _source_values(summary: dict) -> dict:
    """The beamformer's numbers, from its QC summary."""
    used, estimated = summary.get("rank_used"), summary.get("rank_estimated")
    values = {
        "rank_used": used,
        "rank_estimated": estimated,
        "n_dipoles": summary.get("n_dipoles"),
    }
    if used is not None and estimated is not None:
        values["rank_excess"] = max(0, used - estimated)
    return {k: v for k, v in values.items() if v is not None}


def source_recon_view(stage, sessions, qc_dir, outdir):
    """A source_recon stage: the beamformer's rank, dipoles and power."""
    from osl_ephys.pipeline.layout import qc_folder, review_folder

    class _S:
        name, section = stage["name"], stage["section"]

    folder = qc_folder(_S, "src")
    rows = []
    for session in sessions:
        summary = read_json(qc_dir / folder / session["id"] / "summary.json") or {}
        rows.append(
            _row(
                session,
                _source_values(summary),
                log=_log_tail(outdir, stage, session["id"]),
            )
        )
    tabs = _tabs(
        qc_dir,
        content.SOURCE_RECON_TABS,
        folder,
        {"Custom": _custom_plots(qc_dir, stage["name"], None)},
    )
    keys = ["rank_used", "rank_estimated", "rank_excess", "n_dipoles"]
    return {
        "table": "sessions",
        "columns": _keep_present(_columns(keys), rows),
        "rows": rows,
        "tabs": tabs,
    }


def parcellation_view(stage, sessions, qc_dir, outdir):
    """A parcellation stage: the parcels of each session."""
    from osl_ephys.pipeline import provenance
    from osl_ephys.pipeline.layout import qc_folder, review_folder

    class _S:
        name, section = stage["name"], stage["section"]

    folder = qc_folder(_S, "parc")
    rows = []
    for session in sessions:
        summary = read_json(qc_dir / folder / session["id"] / "summary.json") or {}
        values = {
            "min_dipoles": summary.get("min_dipoles_per_parcel"),
            "empty_parcels": summary.get("n_empty_parcels"),
        }
        details = {}
        if outdir is not None:
            for entry in provenance.read_records(
                make_layout(outdir).record_file(session)
            ):
                if provenance.stage_of(entry) == stage["name"] and (
                    entry.get("outputs") or {}
                ).get("raw"):
                    details["file"] = Path(entry["outputs"]["raw"]).name
        rows.append(
            _row(
                session,
                {k: v for k, v in values.items() if v is not None},
                details,
                _log_tail(outdir, stage, session["id"]),
            )
        )
    extra = {"Custom": _custom_plots(qc_dir, stage["name"], None)}
    keys = ["min_dipoles", "empty_parcels"]
    # A stage that beamforms too (beamform_and_parcellate) shows the
    # beamformer's QC
    if any(step["name"] == "beamform_and_parcellate" for step in stage["steps"]):
        source_folder = qc_folder(_S, "src")
        extra = {
            "Rank": [f"{source_folder}/{{id}}/rank.webp"],
            "Sources": [f"{source_folder}/{{id}}/sources.webp"],
            **extra,
        }
        for row in rows:
            row["values"].update(
                _source_values(
                    read_json(qc_dir / source_folder / row["id"] / "summary.json") or {}
                )
            )
        keys = ["rank_used", "rank_estimated", "rank_excess"] + keys
    tabs = _tabs(qc_dir, content.PARCELLATION_TABS, folder, extra)
    return {
        "table": "sessions",
        "columns": _keep_present(_columns(keys), rows),
        "rows": rows,
        "tabs": tabs,
        "parcellation": _parcellation_settings(stage),
    }


def _parcellation_settings(stage) -> dict:
    """The atlas and method of a parcellation stage, from its steps."""
    for step in stage["steps"]:
        options = step["options"]
        if "parcellation_file" in options:
            method = {
                "beamform_and_parcellate": "LCMV beamformer",
                "minimum_norm_and_parcellate": "minimum norm",
            }.get(step["name"])
            method = method or (
                "minimum norm"
                if str(options.get("source_method", "lcmv")).lower()
                in ("mne", "minimum_norm")
                else "LCMV beamformer"
            )
            # (or its old name, in a run before version 3)
            orth = options.get("orthogonalization", options.get("orthogonalisation"))
            return {
                "atlas": options["parcellation_file"],
                "method": method,
                "orthogonalization": (
                    orth if orth not in (None, "none", "None") else "none"
                ),
            }
    return {}


def _group(sessions, columns) -> OrderedDict:
    from osl_ephys.pipeline.layout import unit_label

    units = OrderedDict()
    for s in sessions:
        units.setdefault(unit_label([s.get(c, s["id"]) for c in columns]), []).append(s)
    return units


def _group_tab(step: str) -> str:
    for prefix, tab in content.GROUP_TABS.items():
        if step.startswith(prefix):
            return tab
    return step


def _group_plots(qc_dir: Path, stage: dict, units: list[str]) -> dict:
    """A group stage's plots by tab, with {unit} for a stage with units."""
    stage_dir = qc_dir / stage["name"]
    tabs = OrderedDict()
    for unit_dir in ([stage_dir / u for u in units] if units else [stage_dir]):
        if not unit_dir.is_dir():
            continue
        for path in sorted(unit_dir.rglob("*.webp")):
            prefix = f"{stage['name']}/{{unit}}" if units else stage["name"]
            pattern = f"{prefix}/{path.relative_to(unit_dir).as_posix()}"
            tab = tabs.setdefault(_group_tab(path.parent.name), [])
            if pattern not in tab:
                tab.append(pattern)
    # The sign flipping of a QC directory from an earlier version
    if stage["name"] == "group" and (qc_dir / "sign_flip" / "sign_flip.webp").exists():
        tabs.setdefault("Sign flipping", []).insert(0, "sign_flip/sign_flip.webp")
    # The sign flipping first: it comes before any statistics on its data
    if "Sign flipping" in tabs:
        tabs.move_to_end("Sign flipping", last=False)
    return tabs


def group_view(stage, sessions, qc_dir, outdir):
    """A group stage on all sessions: a table of the sessions when it flipped
    their signs, else its results, with the GLM's design checks below."""
    tabs = _group_plots(qc_dir, stage, [])
    summary = read_json(qc_dir / stage["name"] / "sign_flip" / "summary.json")
    if summary is None and stage["name"] == "group":
        summary = read_json(qc_dir / "sign_flip" / "summary.json")
    if summary:
        rows = []
        for session in sessions:
            flip = summary.get(session["id"]) or {}
            values = {
                "flip_before": flip.get("before"),
                "flip_after": flip.get("after"),
            }
            rows.append(
                _row(session, {k: v for k, v in values.items() if v is not None})
            )
        return {
            "table": "sessions",
            "columns": _keep_present(_columns(["flip_before", "flip_after"]), rows),
            "rows": rows,
            "tabs": [
                {
                    "name": n,
                    "card": "flip" if n == "Sign flipping" else None,
                    "plots": p,
                }
                for n, p in tabs.items()
            ],
            "template": summary.get("template"),
            "left_out": summary.get("missing", []),
        }
    checks = tabs.pop("Design checks", [])
    results = [p for plots in tabs.values() for p in plots]
    return {"table": None, "results": results, "checks": checks}


def unit_view(stage, sessions, qc_dir, outdir):
    """A group stage by units (e.g. by subject): a table of the units and
    each unit's plots."""
    by = stage["by"]
    stage_dir = qc_dir / stage["name"]
    saved = (
        sorted(d.name for d in stage_dir.iterdir() if d.is_dir())
        if stage_dir.is_dir()
        else []
    )
    units = _group(sessions, by)
    rows = []
    for unit, members in units.items():
        values = {"sessions": len(members)}
        summary = read_json(stage_dir / unit / "sign_flip" / "summary.json") or {}
        flips = [
            v["after"]
            for k, v in summary.items()
            if isinstance(v, dict) and "after" in v
        ]
        if flips:
            values["flip_after"] = round(min(flips), 3)
        rows.append(
            {
                "id": unit,
                "subject": unit,
                "head_model": unit,
                "values": values,
                "details": {"ran": unit in saved},
                "log": None,
            }
        )
    tabs = _group_plots(qc_dir, stage, saved)
    return {
        "table": "units",
        "unit_label": " and ".join(by).capitalize(),
        "columns": _keep_present(_columns(["sessions", "flip_after"]), rows),
        "rows": rows,
        "tabs": [{"name": n, "card": None, "plots": p} for n, p in tabs.items()],
    }


# ---- Putting it together ------------------------------------------------------------------


def views(
    qc_dir: Path, sessions: list[dict], outdir: Path | None, metrics=None
) -> tuple[list, list, list]:
    """The stages as the report shows them, their lanes, and the arrows
    between them (in the order the stages ran)."""
    stages = recorded_stages(qc_dir, outdir, sessions)
    out, flow, previous, first_preproc = [], [], None, True
    for column, stage in enumerate(stages, start=1):
        stage = {**stage, "steps": _steps(stage)}
        section = stage["section"]
        # The steps of a coreg stage that run once per subject (the surfaces
        # of its MRI) have a box of their own, in the subject's lane
        subject_steps = [s for s in stage["steps"] if s["per"] == "subject"]
        if section == "coreg" and (
            subject_steps or (not stage["steps"] and (qc_dir / "surfaces").is_dir())
        ):
            surfaces = {
                "id": f"{stage['name']}-surfaces",
                "name": f"{stage['name']}: surfaces",
                "section": section,
                "col": column,
                "lane": "subject",
                "steps": subject_steps,
                "what": content.STAGE_TEXT["surfaces"],
                **surfaces_view(stage, sessions, qc_dir, outdir),
            }
            out.append(surfaces)
            flow.append((surfaces["id"], stage["name"]))
            stage["steps"] = [s for s in stage["steps"] if s["per"] != "subject"]
        if previous is not None:
            flow.append((previous, stage["name"]))
        previous = stage["name"]
        view = {
            "id": stage["name"],
            "name": stage["name"],
            "section": section,
            "col": column,
            "steps": stage["steps"],
            "lane": _lane(stage),
        }
        if section in ("preproc", "maxfilter"):
            view.update(
                preproc_view(
                    stage,
                    sessions,
                    qc_dir,
                    outdir,
                    first_preproc,
                    metrics if first_preproc else None,
                )
            )
            first_preproc = first_preproc and section != "preproc"
        elif section == "coreg":
            view.update(coreg_view(stage, sessions, qc_dir, outdir))
        elif section == "source_recon":
            view.update(source_recon_view(stage, sessions, qc_dir, outdir))
        elif section == "parcellation":
            view.update(parcellation_view(stage, sessions, qc_dir, outdir))
        elif stage.get("by"):
            view.update(unit_view(stage, sessions, qc_dir, outdir))
        else:
            view.update(group_view(stage, sessions, qc_dir, outdir))
        by = " and ".join(stage.get("by") or [])
        view["what"] = (
            content.STAGE_TEXT["unit"].format(by=by)
            if by
            else content.STAGE_TEXT.get(section, "")
        )
        out.append(view)
    # Plot captions, by path
    for view in out:
        for tab in view.get("tabs", []):
            tab["plots"] = [_plot(p) for p in tab["plots"]]
        for key in ("results", "checks"):
            if key in view:
                view[key] = [_plot(p) for p in view[key]]
    return out, lanes(v["lane"] for v in out), flow


def _plot(path: str) -> dict:
    """A plot with its title, what it shows and what to look for."""
    key = _plot_key(path)
    title, shows, look = content.PLOTS.get(
        key, (Path(path).stem.replace("_", " "), "", "")
    )
    return {"path": path, "title": title, "shows": shows, "look": look}
