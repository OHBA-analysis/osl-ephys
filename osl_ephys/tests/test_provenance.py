"""The records of what produced a file, in its description and beside it."""

from pathlib import Path

import mne
import numpy as np
import pytest

from osl_ephys.parcellation.parcellation import get_parcellation, record_parcellation
from osl_ephys.pipeline import provenance
from osl_ephys.pipeline.config import load_config, validate
from osl_ephys.preproc.dataset import get_config_from_fif


def _info():
    return mne.create_info(["a", "b"], 100.0, "misc")


def test_awkward_values_survive_a_saved_file(tmp_path):
    steps = [
        {"filter": {"l_freq": None, "h_freq": np.float64(40.0)}},
        {"pick": {"picks": ("mag", "grad")}},
        {
            "annotate": {
                "desc": "bad: manual",
                "note": "Müller",
                "file": Path("/x/y.fif"),
            }
        },
        {"weights": {"w": np.arange(3)}},
    ]
    raw = mne.io.RawArray(np.zeros((2, 100)), _info(), verbose=False)
    raw.info["description"] = "(meg) a scanner"
    provenance.add_block(
        raw.info,
        provenance.record("preproc", steps=steps, meta={"event_codes": {"x": 1}}),
    )
    raw.save(tmp_path / "x-raw.fif", verbose=False)

    info = mne.io.read_info(tmp_path / "x-raw.fif", verbose=False)
    assert info["description"].startswith(
        "(meg) a scanner\n\nOSL-EPHYS PREPROC APPLIED ON "
    )
    (entry,) = provenance.read_blocks(info)
    assert entry["config"]["preproc"] == [
        {"filter": {"l_freq": None, "h_freq": 40.0}},
        {"pick": {"picks": ["mag", "grad"]}},
        {"annotate": {"desc": "bad: manual", "note": "Müller", "file": "/x/y.fif"}},
        {"weights": {"w": [0, 1, 2]}},
    ]
    assert entry["config"]["meta"] == {"event_codes": {"x": 1}}


def test_blocks_written_before_json_are_read():
    info = _info()
    # As written by the preprocessing before (Python's dict text), and the
    # parcellation record without the section's config
    info["description"] = (
        "(meg) a scanner\n\nOSL-EPHYS BATCH PROCESSING APPLIED ON 11/11/2026 16:54:25 \n"
        "VERSION: 3.0.0rc2\n%% config start %% \n{'preproc': [{'filter': {'l_freq': 0.5, "
        "'h_freq': 125}}, {'resample': {'sfreq': 250}}], 'meta': {'event_codes': None, "
        "'versions': None}} \n%% config end %%\n\n%% parcellation start %% "
        '{"parcellation_file": "atlas.nii.gz", "freesurfer": false, "n_parcels": 2} '
        "%% parcellation end %%"
    )
    (config,) = get_config_from_fif(type("Inst", (), {"info": info}))
    assert config == [
        {
            "preproc": [
                {"filter": {"l_freq": 0.5, "h_freq": 125}},
                {"resample": {"sfreq": 250}},
            ]
        }
    ]
    assert get_parcellation(info) == {
        "parcellation_file": "atlas.nii.gz",
        "freesurfer": False,
        "n_parcels": 2,
    }
    pipeline = provenance.get_pipeline(info)
    assert [list(item) for item in pipeline] == [["preproc"]]


def test_the_records_of_a_file_are_its_pipelines():
    info = _info()
    add = lambda section, steps, **kw: provenance.add_block(
        info, provenance.record(section, steps=steps, **kw)
    )
    add("preproc", [{"resample": {"sfreq": 250}}], meta={"event_codes": {"face": 1}})
    add("coreg", [{"extract_surfaces": {"include_nose": False}}])  # per subject
    add("coreg", [{"coregister": {"use_nose": False}}])
    add("source_recon", [{"forward_model": {"model": "Single Layer"}}])
    record_parcellation(
        info,
        "/atlases/atlas.nii.gz",
        entry=provenance.record(
            "parcellation",
            steps=[{"parcellate": {"parcellation_file": "atlas.nii.gz"}}],
        ),
    )
    add("group", [{"sign_flip": {"n_embeddings": 15}}], sign_flip={"template": "s1"})
    # The statistics preprocess the sign-flipped data again
    add("preproc", [{"epochs": {"tmin": -0.2}}])

    pipeline = provenance.get_pipeline(info)
    assert [list(item)[0] for item in pipeline] == [
        "meta",
        "preproc",
        "coreg",
        "source_recon",
        "parcellation",
        "group",
        "preproc",
    ]
    assert pipeline[0] == {"meta": {"event_codes": {"face": 1}}}
    # The per-subject and per-session coregistration records join up
    assert pipeline[2]["coreg"] == [
        {"extract_surfaces": {"include_nose": False}},
        {"coregister": {"use_nose": False}},
    ]
    # The statistics preprocess the sign-flipped data again: a second stage
    assert pipeline[-1] == {"preproc": [{"epochs": {"tmin": -0.2}}]}
    config = load_config(pipeline)
    validate(config)
    assert [s.name for s in config["stages"]][-1] == "preproc2"
    assert provenance.read_blocks(info, "group")[0]["sign_flip"] == {"template": "s1"}
    assert get_parcellation(info) == {
        "parcellation_file": "atlas.nii.gz",
        "freesurfer": False,
    }


def test_a_session_keeps_the_latest_record_of_each_section(tmp_path):
    path = tmp_path / "provenance" / "s1.json"
    provenance.write_record(
        path, provenance.record("coreg", steps=[{"coregister": {"n_init": 1}}])
    )
    provenance.write_record(
        path, provenance.record("source_recon", steps=[{"beamform": {}}])
    )
    provenance.write_record(
        path, provenance.record("coreg", steps=[{"coregister": {"n_init": 3}}])
    )
    entries = provenance.read_records(path)
    assert [e["section"] for e in entries] == ["source_recon", "coreg"]
    assert entries[1]["config"]["coreg"] == [{"coregister": {"n_init": 3}}]
    assert provenance.read_records(tmp_path / "none.json") == []
