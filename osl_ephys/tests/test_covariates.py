"""Covariates as columns of the sessions: add_covariates and covariates."""

import math

import pandas as pd
import pytest

from osl_ephys.pipeline import add_covariates
from osl_ephys.pipeline.manifest import covariates

# Six sessions of three subjects, named differently from the table below
SESSIONS = [
    {
        "id": f"sub{s:03d}_run-{r}",
        "subject": f"sub{s:03d}",
        "raw_file": f"/data/sub{s:03d}_{r}.fif",
    }
    for s in (1, 2, 3)
    for r in (1, 2)
]

# One row per participant, as such tables often are: other key names, an extra
# row that is no subject, and 'n/a' for a missing value
TABLE = "participant\tage\tgroup\nP01\t31\tpatient\nP02\tn/a\tcontrol\nP03\t25\tcontrol\nP99\t40\tcontrol\n"


def _match(subject):
    return f"P{int(subject[3:]):02d}"


@pytest.fixture
def table_file(tmp_path):
    path = tmp_path / "participants.tsv"
    path.write_text(TABLE)
    return path


def test_each_session_gets_its_subjects_row(table_file):
    sessions = add_covariates(
        SESSIONS, table_file, table_on="participant", match=_match
    )
    assert [s["age"] for s in sessions[::2]][::2] == [31, 25]
    assert math.isnan(sessions[2]["age"]) and sessions[3]["group"] == "control"
    assert all(s["group"] == "patient" for s in sessions[:2])
    # The sessions are new dicts; the original ones are unchanged
    assert "age" not in SESSIONS[0]


def test_sessions_without_a_row_are_named(table_file):
    with pytest.raises(ValueError) as error:
        add_covariates(SESSIONS, table_file, table_on="participant")
    message = str(error.value)
    assert "6 of 6 sessions have no row" in message
    assert "sub001_run-1" in message and "P01" in message and "match=" in message


def test_a_dict_can_map_the_keys_and_missing_rows_can_be_allowed(table_file):
    mapping = {"sub001": "P01", "sub002": "P02"}
    with pytest.raises(ValueError, match="2 of 6 sessions"):
        add_covariates(SESSIONS, table_file, table_on="participant", match=mapping)
    sessions = add_covariates(
        SESSIONS, table_file, table_on="participant", match=mapping, allow_missing=True
    )
    assert math.isnan(sessions[5]["age"]) and math.isnan(sessions[5]["group"])


def test_a_table_per_session_matches_on_id():
    table = pd.DataFrame(
        {"id": [s["id"] for s in SESSIONS], "time_of_day": list(range(6))}
    )
    sessions = add_covariates(SESSIONS, table, on="id")
    assert [s["time_of_day"] for s in sessions] == list(range(6))


def test_a_dict_of_columns_and_a_column_selection():
    table = {
        "subject": ["sub001", "sub002", "sub003"],
        "age": [1, 2, 3],
        "iq": [9, 9, 9],
    }
    sessions = add_covariates(SESSIONS, table, columns=["age"])
    assert [s["age"] for s in sessions] == [1, 1, 2, 2, 3, 3]
    assert "iq" not in sessions[0]


@pytest.mark.parametrize(
    "table, error",
    [
        ({"subject": ["sub001", "sub001"], "age": [1, 2]}, "more than once"),
        ({"subject": ["sub001"], "raw_file": ["x"]}, "have the name of a column"),
        ({"participant": ["sub001"], "age": [1]}, "has no column 'subject'"),
    ],
    ids=["duplicated key", "name clash", "no key column"],
)
def test_tables_that_cannot_be_matched_are_refused(table, error):
    with pytest.raises(ValueError, match=error):
        add_covariates(SESSIONS, table, allow_missing=True)


def test_csv_and_excel_files(tmp_path):
    table = pd.DataFrame({"subject": ["sub001", "sub002", "sub003"], "age": [1, 2, 3]})
    table.to_csv(tmp_path / "t.csv", index=False)
    assert add_covariates(SESSIONS, tmp_path / "t.csv")[2]["age"] == 2
    pytest.importorskip("openpyxl")
    table.to_excel(tmp_path / "t.xlsx", index=False)
    assert add_covariates(SESSIONS, tmp_path / "t.xlsx")[4]["age"] == 3


def test_covariates_are_the_columns_that_are_not_files(tmp_path):
    # As read from a sessions CSV: every value is text
    rows = [
        {"id": "a", "subject": "s1", "raw_file": "a.fif", "age": "31", "score": "0.5"},
        {"id": "b", "subject": "s2", "raw_file": "b.fif", "age": "25"},
    ]
    covs = covariates(rows)
    assert "raw_file" not in covs
    assert covs["subject"] == ["s1", "s2"] and covs["age"] == [31, 25]
    assert covs["score"][0] == 0.5 and math.isnan(covs["score"][1])
