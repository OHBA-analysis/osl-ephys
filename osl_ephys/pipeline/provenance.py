"""What produced a file: the config sections, recorded with the data.

A file the pipeline writes records each config section that produced it as a
block in ``info["description"]``, after a line people can read::

    OSL-EPHYS PREPROC APPLIED ON 01/12/2026 16:54:25
    VERSION: 3.0.0
    %% preproc start %% {"section": "preproc", "date": ..., "version": ...,
                         "config": {"preproc": [...], "meta": {...}}} %% preproc end %%

The block is JSON and is tagged with its section; its ``config`` is the
section as it was given, so the blocks of a file can be put back together
into configs (:func:`get_pipeline`). A block can hold more than the config,
e.g. the atlas of a parcellation or the template of a sign flip.

Every stage also records what it did for a session, and which files it
wrote, in the session's record file (``<outdir>/provenance/<id>.json``).
For the coregistration and source reconstruction, which write no MNE-Python file,
that is the only record; steps that run once per subject (the surfaces) are
recorded in ``provenance.json`` in the subject's surfaces folder. The
parcellation copies these records into the parcel file it writes.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np

# The sections in the order a pipeline runs them
SECTIONS = ("maxfilter", "preproc", "coreg", "source_recon", "parcellation", "group")

_BLOCK = re.compile(r"%% (\w+) start %%(.*?)%% \1 end %%", flags=re.DOTALL)

# Tags of blocks written before the records were JSON: the preprocessing
# config (Python's dict text) and the custom functions' source
_LEGACY = {"config": "preproc"}
_NOT_RECORDS = ("extra_funcs",)

RECORD_FILE = "provenance.json"


def _plain(value):
    """A value JSON can hold: NumPy values as numbers or lists, paths as
    text, anything else as its text."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    return str(value)


def record(section, steps=None, meta=None, stage=None, **extra) -> dict:
    """A record of a stage that has just run.

    Parameters
    ----------
    section : str
        The config section.
    steps : list of dict, optional
        The stage's steps as the config gives them (``{name: options}``).
    meta : dict, optional
        The config's ``meta`` section.
    stage : str, optional
        The stage's name; recorded when it is not the section's.
    **extra
        Anything else to record with it, e.g. ``outputs``: the files the
        stage wrote for the session, by kind (``raw``, ``glm``, ...).
    """
    from osl_ephys import __version__

    config = {}
    if steps is not None:
        config[section] = list(steps)
    if meta:
        config["meta"] = {k: v for k, v in meta.items() if v is not None}
    return {
        "section": section,
        **({"stage": stage} if stage not in (None, section) else {}),
        "date": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
        "version": __version__,
        **({"config": config} if config else {}),
        **extra,
    }


def add_block(info, entry):
    """Append a record to ``info["description"]``, after a readable line."""
    section = entry["section"]
    text = json.dumps(entry, default=_plain, ensure_ascii=True)
    block = (
        f"OSL-EPHYS {section.upper()} APPLIED ON {entry.get('date')}\n"
        f"VERSION: {entry.get('version')}\n"
        f"%% {section} start %% {text} %% {section} end %%"
    )
    description = info["description"]
    info["description"] = f"{description}\n\n{block}" if description else block


def add_text_block(info, tag, text):
    """Append a block of plain text, e.g. the source of custom functions."""
    block = f"%% {tag} start %% \n{text}\n%% {tag} end %%"
    description = info["description"]
    info["description"] = f"{description}\n\n{block}" if description else block


def _parse(tag, text):
    """A block as a record; older blocks are read as they were written."""
    try:
        entry = json.loads(text)
    except ValueError:
        import yaml

        entry = yaml.load(text, Loader=yaml.FullLoader)
    section = _LEGACY.get(tag, tag)
    if not isinstance(entry, dict):
        return None
    if tag in _LEGACY:
        # The whole config of a preprocessing run, as Python's dict text
        return {"section": section, "config": entry}
    entry.setdefault("section", section)
    return entry


def read_blocks(info, section=None) -> list[dict]:
    """The records in ``info["description"]``, oldest first.

    Parameters
    ----------
    info : mne.Info
        Info of the data.
    section : str, optional
        Only the records of this section.
    """
    entries = []
    for match in _BLOCK.finditer(info["description"] or ""):
        tag, text = match.group(1), match.group(2)
        if tag in _NOT_RECORDS:
            continue
        entry = _parse(tag, text)
        if entry is not None and (section is None or entry["section"] == section):
            entries.append(entry)
    return entries


def read_code(info) -> dict:
    """The source code of the custom functions recorded in
    ``info["description"]`` (the ``extra_funcs`` blocks), by function name."""
    code = {}
    for match in _BLOCK.finditer(info["description"] or ""):
        if match.group(1) != "extra_funcs":
            continue
        text = match.group(2).strip()
        found = re.search(r"def\s+(\w+)\s*\(", text)
        if found:
            code[found.group(1)] = text
    return code


def get_pipeline(info) -> list:
    """The config that produced the data, from its records.

    The records are put together in the order they ran, as a config in the
    list form (see :func:`osl_ephys.pipeline.config.load_config`): each run
    of consecutive records of the same stage is one stage (so that, e.g.,
    the per-subject and per-session coregistration records join up), and a
    section that comes back, e.g. preprocessing the parcel time courses
    after the sign flip, is a new stage. It can be given to ``run_batch``.

    Parameters
    ----------
    info : mne.Info
        Info of the data.

    Returns
    -------
    config : list
        ``meta`` (if any was recorded) and the stages, oldest first.
    """
    stages, meta, last = [], {}, None
    for entry in read_blocks(info):
        config = entry.get("config") or {}
        for section in (s for s in SECTIONS if s in config):
            stage = entry.get("stage", section)
            steps = list(config[section] or [])
            if (section, stage) == last:
                stages[-1][1].extend(steps)
            else:
                stages.append(((section, stage), steps))
                last = (section, stage)
        for key, value in (config.get("meta") or {}).items():
            if value not in (None, "None") and meta.get(key) is None:
                meta[key] = value
    items = [
        {section: steps if stage == section else {"name": stage, "steps": steps}}
        for (section, stage), steps in stages
    ]
    return ([{"meta": meta}] if meta else []) + items


def stage_of(entry) -> str:
    """The name of the stage a record is of: its section's unless recorded."""
    return entry.get("stage", entry["section"])


def write_record(path, entry):
    """Keep a record in a record file (a ``.json`` file), replacing the
    last record of the same stage."""
    path = Path(path)
    entries = read_records(path)
    entries = [e for e in entries if stage_of(e) != stage_of(entry)] + [entry]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, default=_plain, ensure_ascii=True, indent=1))


def read_records(path) -> list[dict]:
    """The records in a record file; none if there is no file."""
    path = Path(path)
    if not path.exists():
        return []
    return json.loads(path.read_text())
