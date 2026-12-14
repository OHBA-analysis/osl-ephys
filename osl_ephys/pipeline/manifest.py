"""The session manifest: which files each session has.

A manifest is a list of dicts, one per session, with these columns:

- ``id`` (required): the session name, used for output files and logs.
- ``subject``: the subject a session belongs to, for steps that run once per
  subject (surface extraction) and for the head model shared by a subject's
  sessions.
- ``raw_file``: the raw recording, for ``preproc``.
- ``smri_file``: the structural MRI, for surface extraction.
- ``mri_id``: which of a subject's MRIs a session uses, for the surfaces
  (one folder per MRI); set by :func:`assign_mri_ids` (the subject, or for
  a subject with several MRIs the subject and the MRI's visit or file name).
- ``preproc_file``: the preprocessed file, when it is not at the standard
  location under ``outdir``.
- ``epoch_file``, ``pos_file``, ``elc_file``, ``localizer_file``: optional
  inputs of the source-reconstruction steps.

The sessions of a BIDS dataset (:func:`~osl_ephys.pipeline.bids.load_bids`)
also have ``visit`` (the BIDS session, ``ses-``), ``task``, ``acquisition``
and ``run`` when their file names have them, and ``bids_root``: the
dataset, so that the recording is read with its sidecar files.

Any other column is passed through to the steps in the dataset, and is a
covariate for the GLM steps: a session's own values for its steps, and one
value per session for the group steps. :func:`add_covariates` adds the
columns of a covariate table (one row per subject, or per session) to the
sessions.
"""

from __future__ import annotations

import csv
import os
import re
from collections import OrderedDict
from pathlib import Path

from osl_ephys.io.file_handling import find_run_id

COLUMNS = (
    "id",
    "subject",
    "raw_file",
    "smri_file",
    "preproc_file",
    "epoch_file",
    "pos_file",
    "elc_file",
    "localizer_file",
)


def load_manifest(sessions) -> list[dict]:
    """A manifest from a list of dicts, a CSV file, a BIDS dataset, or a list
    of raw files.

    Parameters
    ----------
    sessions : list of dict, str, or list of str
        The sessions. A string is the path of a CSV file with a header row,
        or of a BIDS dataset (all its MEG recordings; see
        :func:`~osl_ephys.pipeline.bids.load_bids` to choose some); a list of
        strings is a list of raw files whose ids are derived from the file
        names.

    Returns
    -------
    sessions : list of dict
        One dict per session with at least ``id``.
    """
    from osl_ephys.pipeline import bids

    if isinstance(sessions, (str, Path)) and bids.is_bids(sessions):
        rows = bids.load_bids(sessions)
    elif isinstance(sessions, (str, Path)):
        with open(sessions, newline="") as f:
            rows = [dict(r) for r in csv.DictReader(f)]
    elif all(isinstance(s, (str, Path)) for s in sessions):
        rows = [{"id": find_run_id(str(s)), "raw_file": str(s)} for s in sessions]
    else:
        rows = [dict(s) for s in sessions]

    for row in rows:
        for key, value in list(row.items()):
            if value in ("", None):
                row.pop(key)
        if "id" not in row:
            if "raw_file" in row:
                row["id"] = find_run_id(str(row["raw_file"]))
            else:
                raise ValueError(
                    f"A session has no 'id' and no 'raw_file' to derive it from: {row}"
                )
    ids = [row["id"] for row in rows]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"Session ids must be unique; duplicated: {duplicates}.")
    return rows


# The columns that are files rather than covariates
FILE_COLUMNS = tuple(c for c in COLUMNS if c.endswith("_file"))


def _as_number(value):
    """A number written as text (as in a CSV manifest) as a number."""
    if not isinstance(value, str):
        return value
    try:
        number = float(value)
    except ValueError:
        return value
    return int(number) if number.is_integer() and "." not in value else number


def covariates(sessions: list[dict]) -> dict:
    """The covariates of the sessions: every column that is not a file.

    Parameters
    ----------
    sessions : list of dict
        The sessions.

    Returns
    -------
    covs : dict
        One list per column with a value for each session, in the order of
        the sessions; numbers written as text are numbers, and a session
        without the column has NaN.
    """
    names = [c for c in dict.fromkeys(k for row in sessions for k in row)]
    return {
        name: [_as_number(row.get(name, float("nan"))) for row in sessions]
        for name in names
        if name not in FILE_COLUMNS
    }


def add_covariates(
    sessions,
    table,
    on="subject",
    table_on=None,
    match=None,
    columns=None,
    allow_missing=False,
) -> list[dict]:
    """Add the columns of a covariate table to the sessions.

    Each session is matched to the row of the table whose key equals the
    session's ``on`` value, and gets that row's values as columns. The
    table can have one row per subject (``on="subject"``) or per session
    (``on="id"``); rows that match no session are ignored.

    Parameters
    ----------
    sessions : list of dict, str or list of str
        The sessions (anything :func:`load_manifest` accepts).
    table : str, pathlib.Path, pandas.DataFrame or dict
        The covariates: a CSV, TSV or Excel file, a DataFrame, or a dict of
        columns. Empty cells and ``n/a`` are missing values.
    on : str, optional
        The session column to match on. A session without ``subject`` is
        its own subject (its id).
    table_on : str, optional
        The table column with the keys; the same name as ``on`` by default.
    match : callable or dict, optional
        Turns a session's ``on`` value into the table's key, when they are
        written differently (e.g. ``lambda s: s.replace("sub", "sub-")``).
        Keys are compared as text.
    columns : list of str, optional
        The table columns to add; all of them (but the key) by default.
    allow_missing : bool, optional
        Give a session without a row in the table missing values (NaN)
        instead of raising an error.

    Returns
    -------
    sessions : list of dict
        New sessions with the covariates as columns.

    Raises
    ------
    ValueError
        If a session has no row in the table, a key is in the table twice,
        or a covariate has the name of a column the sessions already have.
    """
    import pandas as pd

    sessions = load_manifest(sessions)
    table_on = table_on or on
    if isinstance(table, (str, Path)):
        path = Path(table)
        if path.suffix.lower() in (".xlsx", ".xls"):
            table = pd.read_excel(path)
        else:
            sep = "\t" if path.suffix.lower() == ".tsv" else ","
            table = pd.read_csv(path, sep=sep)
    else:
        table = pd.DataFrame(table)
    if table_on not in table.columns:
        raise ValueError(
            f"The table has no column '{table_on}'; its columns are {list(table.columns)}."
        )
    columns = [c for c in (columns or table.columns) if c != table_on]
    unknown = [c for c in columns if c not in table.columns]
    if unknown:
        raise ValueError(f"The table has no column(s) {unknown}.")
    taken = set(COLUMNS) | {on} | {k for row in sessions for k in row}
    clashes = [c for c in columns if c in taken]
    if clashes:
        raise ValueError(
            f"The covariate(s) {clashes} have the name of a column the sessions "
            "already have; rename them in the table or leave them out with columns=."
        )

    keys = table[table_on].astype(str)
    duplicated = sorted(set(keys[keys.duplicated()]))
    if duplicated:
        raise ValueError(
            f"Keys in the table's '{table_on}' column more than once: {duplicated}."
        )
    rows = {key: row for key, row in zip(keys, table[columns].to_dict("records"))}

    def key_of(session):
        value = session.get(on, session["id"]) if on == "subject" else session.get(on)
        if value is None:
            raise ValueError(f"Session '{session['id']}' has no '{on}' to match on.")
        if callable(match):
            value = match(value)
        elif match is not None:
            value = match.get(value)
        return None if value is None else str(value)

    unmatched = [s["id"] for s in sessions if key_of(s) not in rows]
    if unmatched and not allow_missing:
        shown = ", ".join(unmatched[:10]) + (" ..." if len(unmatched) > 10 else "")
        examples = ", ".join(list(rows)[:5])
        raise ValueError(
            f"{len(unmatched)} of {len(sessions)} sessions have no row in the table "
            f"(matching '{on}' to '{table_on}'): {shown}. The table's keys look like: "
            f"{examples}. Pass match= to turn the sessions' values into these keys, "
            "or allow_missing=True to give them missing values."
        )

    def plain(value):
        if pd.isna(value):
            return float("nan")
        return value.item() if hasattr(value, "item") else value

    missing = {c: float("nan") for c in columns}
    return [
        {**s, **{c: plain(v) for c, v in rows.get(key_of(s), missing).items()}}
        for s in sessions
    ]


def columns(sessions: list[dict]) -> set:
    """The columns any session has."""
    return {key for row in sessions for key in row}


def _plain_label(value) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", str(value))


def _mri_stem(path) -> str:
    name = Path(path).name
    for suffix in (".nii.gz", ".nii", ".mgz"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return re.sub(r"[^A-Za-z0-9-]", "", name)


def assign_mri_ids(sessions: list[dict], recorded=None) -> list[dict]:
    """Give each session an ``mri_id``: which of its subject's structural
    MRIs it uses. Surface extraction runs once per MRI, and the surfaces go
    to a folder named after it.

    - A subject with one MRI (the usual case): its subject, as before.
    - A subject with several (e.g. a longitudinal study with an MRI per
      visit): ``<subject>_ses-<visit>`` if each MRI belongs to one visit
      (the ``visit`` column), else ``<subject>_<MRI file name>``. Sessions
      with the same ``smri_file`` share it.

    A session that already has an ``mri_id`` keeps it, and so does one
    whose record has one (``recorded``: the ``mri_id`` an earlier run gave
    each session id), when its subject has one MRI in this run: a later
    run of some of the sessions then finds the same surfaces.

    Parameters
    ----------
    sessions : list of dict
        The sessions.
    recorded : dict, optional
        ``{id: mri_id}`` from earlier runs.

    Returns
    -------
    sessions : list of dict
        The sessions (changed in place), with ``mri_id``.

    Raises
    ------
    ValueError
        If sessions that share a head model (``head_model_id``) have
        different MRIs.
    """
    recorded = recorded or {}
    for subject, rows in by_subject(sessions).items():
        mris = OrderedDict()
        for row in rows:
            if row.get("smri_file") and not row.get("mri_id"):
                mris.setdefault(os.path.realpath(row["smri_file"]), []).append(row)
        if len(mris) <= 1:
            for row in rows:
                row.setdefault("mri_id", recorded.get(row["id"]) or subject)
            continue
        visits = [{r.get("visit") for r in members} for members in mris.values()]
        by_visit = all(len(v) == 1 and None not in v for v in visits) and len(
            {next(iter(v)) for v in visits}
        ) == len(mris)
        names = {}
        for i, (mri, members) in enumerate(mris.items()):
            if by_visit:
                visit = re.sub(r"^ses-", "", str(members[0]["visit"]))
                name = f"{subject}_ses-{_plain_label(visit)}"
            else:
                name = f"{subject}_{_mri_stem(mri)}"
                if name in names.values():
                    name = f"{name}{i + 1}"
            names[mri] = name
            for row in members:
                row["mri_id"] = name
        for row in rows:
            row.setdefault("mri_id", subject)
    # A head model is made from one MRI
    head_models = OrderedDict()
    for row in sessions:
        if row.get("head_model_id") and row.get("smri_file"):
            head_models.setdefault(row["head_model_id"], set()).add(row["mri_id"])
    shared = {h: sorted(m) for h, m in head_models.items() if len(m) > 1}
    if shared:
        head_model, mris = next(iter(shared.items()))
        raise ValueError(
            f"The sessions of head model '{head_model}' have different MRIs "
            f"({', '.join(mris)}); a head model is made from one MRI. Give these "
            "sessions different head_model_id values (e.g. per visit)."
        )
    return sessions


def by_mri(sessions: list[dict]) -> OrderedDict:
    """Sessions grouped by the MRI they use (``mri_id``, else the subject),
    in order of first appearance: the units of the steps that run once per
    subject's MRI (surface extraction)."""
    groups = OrderedDict()
    for row in sessions:
        groups.setdefault(
            row.get("mri_id") or row.get("subject", row["id"]), []
        ).append(row)
    return groups


def by_subject(sessions: list[dict]) -> OrderedDict:
    """Sessions grouped by subject, in order of first appearance.

    A session with no ``subject`` is its own subject (its id).
    """
    groups = OrderedDict()
    for row in sessions:
        groups.setdefault(row.get("subject", row["id"]), []).append(row)
    return groups


def group_by(sessions: list[dict], columns=None) -> OrderedDict:
    """Sessions in units that share the values of some columns, in order of
    first appearance; without columns, one unit (``None``) of all of them.

    Parameters
    ----------
    sessions : list of dict
        The sessions.
    columns : list of str, optional
        The columns, e.g. ``["subject"]``.

    Returns
    -------
    units : OrderedDict
        The sessions of each unit, by a label made of its values (see
        :func:`osl_ephys.pipeline.layout.unit_label`).
    """
    from osl_ephys.pipeline.layout import unit_label

    if not columns:
        return OrderedDict([(None, list(sessions))])
    units = OrderedDict()
    for row in sessions:
        absent = [c for c in columns if row.get(c) in (None, "")]
        if absent:
            raise ValueError(
                f"Session '{row['id']}' has no {absent}, which a stage groups by."
            )
        units.setdefault(unit_label([row[c] for c in columns]), []).append(row)
    return units
