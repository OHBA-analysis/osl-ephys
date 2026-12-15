"""Config loading, step lookup and the manifest."""

from pathlib import Path

import pytest

from osl_ephys.pipeline import config as cfg
from osl_ephys.pipeline import manifest, registry


def example(dataset, userargs):
    """A custom function with the same name as a registered step."""
    return dataset


def test_registry_names_and_sections():
    def run_osl_example(dataset, userargs):
        return dataset

    registry.register(run_osl_example, "preproc")
    assert registry.find_function("example", "preproc").func is run_osl_example
    assert registry.find_function("run_osl_example", "preproc").func is run_osl_example
    assert registry.section_of("example") == "preproc"

    # A custom function wins over a registered one, and a bare MNE method works
    assert (
        registry.find_function("example", "preproc", extra_funcs=[example]).func
        is example
    )
    assert registry.find_function("resample", "preproc").name == "resample"
    with pytest.raises(LookupError, match="No step named 'nonsense'"):
        registry.find_function("nonsense", "preproc")


def test_load_config_normalizes_steps_and_meta():
    config = cfg.load_config("""
        preproc:
          - filter: {l_freq: 1, h_freq: 45}
          - resample
          - bad_segments: null
        group:
          - fix_sign_ambiguity: {}
        """)
    preproc, group = cfg.stages(config)
    assert preproc.steps == [
        ("filter", {"l_freq": 1, "h_freq": 45}),
        ("resample", {}),
        ("bad_segments", {}),
    ]
    assert group.steps == [("fix_sign_ambiguity", {})]
    assert cfg.stages(config, "coreg") == []
    assert config["meta"]["event_codes"] is None
    assert [s.name for s in cfg.stages(config)] == ["preproc", "group"]


def test_load_config_rejects_bad_input():
    with pytest.raises(KeyError, match="Unknown config section"):
        cfg.load_config({"preprocessing": []})
    with pytest.raises(KeyError, match="no steps"):
        cfg.load_config({"preproc": None})
    with pytest.raises(ValueError, match="single key"):
        cfg.load_config({"preproc": [{"filter": {}, "resample": {}}]})
    with pytest.raises(KeyError, match="event_codes"):
        cfg.load_config({"preproc": [{"find_events": {}}]})


def nonsense(dataset, userargs):
    return dataset


def test_validate_finds_unknown_steps():
    config = cfg.load_config(
        {"preproc": [{"resample": {"sfreq": 100}}, {"nonsense": {}}]}
    )
    with pytest.raises(LookupError, match="nonsense"):
        cfg.validate(config)
    cfg.validate(config, extra_funcs=[nonsense])
    cfg.validate(cfg.load_config({"preproc": [{"resample": {"sfreq": 100}}]}))


def test_manifest_from_rows_csv_and_files(tmp_path):
    rows = manifest.load_manifest(
        [
            {"id": "s1", "subject": "sub-01", "raw_file": "a.fif"},
            {"id": "s2", "subject": "sub-01", "raw_file": "b.fif"},
        ]
    )
    assert manifest.columns(rows) == {"id", "subject", "raw_file"}
    assert list(manifest.by_subject(rows)) == ["sub-01"]

    csv_file = tmp_path / "sessions.csv"
    csv_file.write_text("id,raw_file,smri_file\ns1,a.fif,\ns2,b.fif,b_T1w.nii.gz\n")
    rows = manifest.load_manifest(csv_file)
    assert "smri_file" not in rows[0] and rows[1]["smri_file"] == "b_T1w.nii.gz"

    rows = manifest.load_manifest(["/data/sub-01_task-rest_meg.fif"])
    assert rows[0]["id"] == "sub-01_task-rest_meg"

    with pytest.raises(ValueError, match="unique"):
        manifest.load_manifest([{"id": "s1"}, {"id": "s1"}])


def test_ids_drop_the_raw_suffix():
    # The id names the outputs, so the file's raw suffix must not carry over
    # (and not be removed from the middle of the id either)
    rows = manifest.load_manifest(
        ["/x/sub-01_task-rest_raw.fif", "/x/sub-01_raw_task-rest.fif", "/x/tmpraw.fif"]
    )
    assert [r["id"] for r in rows] == [
        "sub-01_task-rest",
        "sub-01_raw_task-rest",
        "tmpraw",
    ]


def _stage(config, name):
    return next(s for s in cfg.load_config(config)["stages"] if s.name == name)


def test_each_stage_writes_to_its_own_folder_with_a_folder_per_session(tmp_path):
    from osl_ephys.pipeline.layout import Layout

    layout = Layout(tmp_path)
    session = {"id": "s1", "subject": "sub-01"}
    preproc = _stage({"preproc": ["resample"]}, "preproc")
    paths = layout.stage_paths(session, preproc)
    assert paths["preproc_file"] == tmp_path / "preproc" / "s1" / "s1_preproc-raw.fif"
    assert paths["session_dir"] == tmp_path / "preproc" / "s1"
    # The ICA review: the pages with the QC, the decisions next to the ICA
    assert paths["review_dir"] == tmp_path / "qc" / "ica_review"
    assert paths["ica_label_file"] == tmp_path / "preproc" / "s1" / "s1_ica-labels.txt"
    assert (
        paths["bad_segments_file"]
        == tmp_path / "preproc" / "s1" / "s1_bad-segments.txt"
    )
    assert paths["freesurfer_dir"] == tmp_path / "coreg" / "surfaces"
    assert paths["record_file"] == tmp_path / "provenance" / "s1.json"
    assert paths["surfaces_dir"] == tmp_path / "coreg" / "surfaces" / "sub-01"
    # Each session has its own head model by default
    assert paths["coreg_dir"] == tmp_path / "coreg" / "s1"
    assert paths["forward_dir"] == paths["src_dir"] == tmp_path / "source_recon" / "s1"
    # A head model shared by the sessions of a subject
    shared = layout.stage_paths({**session, "head_model_id": "sub-01"}, preproc)
    assert shared["coreg_dir"] == tmp_path / "coreg" / "sub-01"
    assert shared["forward_dir"] == tmp_path / "source_recon" / "sub-01"
    assert shared["src_dir"] == tmp_path / "source_recon" / "s1"
    given = {"id": "s1", "preproc_file": "/elsewhere/s1.fif"}
    assert layout.preproc_file(given, preproc) == Path("/elsewhere/s1.fif")


def test_repeated_stages_write_to_their_own_folders(tmp_path):
    from osl_ephys.pipeline import record
    from osl_ephys.pipeline.layout import Layout

    config = cfg.load_config(
        [
            {"preproc": ["resample"]},
            {"coreg": ["extract_surfaces", "coregister"]},
            {"source_recon": ["beamform"]},
            {
                "parcellation": [
                    {
                        "parcellate": {
                            "parcellation_file": "atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz",
                            "orthogonalization": "symmetric",
                        }
                    }
                ]
            },
            {"coreg": ["coregister"]},
            {"source_recon": {"name": "fine", "steps": ["beamform"]}},
            {
                "parcellation": [
                    {
                        "parcellate": {
                            "parcellation_file": "aparc.annot",
                            "source_method": "minimum_norm",
                        }
                    }
                ]
            },
            {"preproc": {"name": "stats", "steps": ["resample"]}},
        ]
    )
    layout = Layout(tmp_path)
    session = {"id": "s1", "head_model_id": "sub-01", "subject": "sub-01"}
    stages = {s.name: s for s in config["stages"]}
    contexts = record.contexts([record.entry(s) for s in config["stages"]])

    def paths(name):
        return layout.stage_paths(session, stages[name], contexts[name])

    first = paths("parcellation")
    assert (
        first["parc_file"]
        == tmp_path
        / "parcellation"
        / "s1"
        / "s1_atlas-Glasser52_desc-lcmvOrth_parc-raw.fif"
    )
    assert first["src_dir"] == tmp_path / "source_recon" / "s1"
    # The second coregistration makes no surfaces: it uses the first's
    assert paths("coreg2")["coreg_dir"] == tmp_path / "coreg2" / "sub-01"
    assert paths("coreg2")["surfaces_dir"] == tmp_path / "coreg" / "surfaces" / "sub-01"
    # The second parcellation uses the forward model and filters of the
    # stages before it, and writes the same file name to its own folder
    second = paths("parcellation2")
    assert (
        second["parc_file"]
        == tmp_path / "parcellation2" / "s1" / "s1_atlas-aparc_desc-mne_parc-raw.fif"
    )
    assert second["coreg_dir"] == tmp_path / "coreg2" / "sub-01"
    assert second["forward_dir"] == tmp_path / "fine" / "sub-01"
    assert second["src_dir"] == tmp_path / "fine" / "s1"
    assert (
        paths("stats")["preproc_file"] == tmp_path / "stats" / "s1" / "s1_stats-raw.fif"
    )
    # The sign-flipped data goes next to the original
    flipped = layout.flipped_file(first["parc_file"])
    assert flipped == first["parc_file"].with_name(
        "s1_atlas-Glasser52_desc-lcmvOrthSflip_parc-raw.fif"
    )
    assert (
        layout.flipped_file(tmp_path / "x" / "s1_parc-raw.fif").name
        == "s1_desc-sflip_parc-raw.fif"
    )
    # ... or, for data outside the output directory, to the group stage's
    # folder for the session
    group = next(s for s in cfg.load_config({"group": ["sign_flip"]})["stages"])
    outside = layout.flipped_file(Path("/elsewhere/s1_parc-raw.fif"), group, session)
    assert outside == tmp_path / "group" / "s1" / "s1_desc-sflip_parc-raw.fif"


LIST_CONFIG = """
- meta: {event_codes: {face: 1}}
- preproc:
    - filter: {l_freq: 1, h_freq: 45}
- group:
    - sign_flip: {}
- preproc:
    name: stats
    save: glm
    steps:
      - epochs: {tmin: -0.2, tmax: 0.3}
- group:
    by: subject
    missing: skip
    steps:
      - glm_fit: {method: epochs}
"""


def test_the_list_form_gives_ordered_named_stages():
    config = cfg.load_config(LIST_CONFIG)
    stages = cfg.stages(config)
    assert [(s.section, s.name) for s in stages] == [
        ("preproc", "preproc"),
        ("group", "group"),
        ("preproc", "stats"),
        ("group", "group2"),
    ]
    assert stages[2].save == ["glm"] and stages[2].level == "session"
    assert stages[3].by == ["subject"] and stages[3].missing == "skip"
    assert stages[1].missing == "error"
    assert config["meta"]["event_codes"] == {"face": 1}
    # Written out and read again, it is the same config
    assert cfg.load_config(cfg.to_config(config))["stages"] == stages


def test_the_dict_form_is_the_list_in_the_standard_order():
    as_dict = cfg.load_config({"group": [{"sign_flip": {}}], "preproc": ["resample"]})
    as_list = cfg.load_config(
        [{"preproc": ["resample"]}, {"group": [{"sign_flip": {}}]}]
    )
    assert as_dict["stages"] == as_list["stages"]
    # A loaded config is taken as it is
    assert cfg.load_config(as_list) is as_list


@pytest.mark.parametrize(
    "config, error, match",
    [
        (
            [{"preproc": {"name": "my_stats", "steps": ["resample"]}}],
            ValueError,
            "letters and digits",
        ),
        (
            [
                {"preproc": {"name": "a", "steps": ["resample"]}},
                {"group": {"name": "a", "steps": ["sign_flip"]}},
            ],
            ValueError,
            "unique",
        ),
        (
            [{"preproc": {"name": "qc", "steps": ["resample"]}}],
            ValueError,
            "folders of the output",
        ),
        (
            [{"preproc": {"input": "group", "steps": ["resample"]}}],
            ValueError,
            "not a stage before it",
        ),
        (
            [{"preproc": {"by": "subject", "steps": ["resample"]}}],
            ValueError,
            "options of group stages",
        ),
        (
            [{"group": {"missing": "maybe", "steps": ["sign_flip"]}}],
            ValueError,
            "missing must be",
        ),
        (
            [{"group": {"when": "now", "steps": ["sign_flip"]}}],
            KeyError,
            "Unknown option",
        ),
        ([{"preprocessing": ["resample"]}], KeyError, "Unknown config section"),
    ],
)
def test_bad_stages_are_refused(config, error, match):
    with pytest.raises(error, match=match):
        cfg.load_config(config)


def test_an_explicit_name_keeps_the_default_free_for_another():
    config = cfg.load_config(
        [
            {"preproc": {"name": "preproc2", "steps": ["resample"]}},
            {"preproc": ["resample"]},
            {"preproc": ["resample"]},
        ]
    )
    assert [s.name for s in cfg.stages(config)] == ["preproc2", "preproc", "preproc3"]


def test_by_columns_must_be_in_the_sessions():
    config = cfg.load_config([{"group": {"by": "site", "steps": [{"sign_flip": {}}]}}])
    cfg.validate(config, columns={"id", "site"})
    with pytest.raises(LookupError, match="site"):
        cfg.validate(config, columns={"id", "subject"})


def test_the_preprocessed_data_and_surfaces_can_be_elsewhere(tmp_path):
    from osl_ephys.pipeline.layout import Layout

    layout = Layout(
        tmp_path, preproc_dir="/elsewhere/preproc", surfaces_dir="/elsewhere/surfaces"
    )
    session = {"id": "s1", "subject": "sub-01"}
    preproc = _stage({"preproc": ["resample"]}, "preproc")
    paths = layout.stage_paths(session, preproc)
    assert paths["preproc_file"] == Path("/elsewhere/preproc/s1/s1_preproc-raw.fif")
    assert paths["surfaces_dir"] == Path("/elsewhere/surfaces/sub-01")
    assert paths["freesurfer_dir"] == Path("/elsewhere/surfaces")
    # Only the stage named preproc moves
    stats = _stage([{"preproc": {"name": "stats", "steps": ["resample"]}}], "stats")
    assert (
        layout.preproc_file(session, stats)
        == tmp_path / "stats" / "s1" / "s1_stats-raw.fif"
    )


def test_a_subject_with_several_mris_has_surfaces_per_mri():
    from osl_ephys.pipeline.bids import BIDSLayout
    from osl_ephys.pipeline.layout import Layout

    def session(id_, subject, mri, visit=None, **extra):
        row = {"id": id_, "subject": subject, "smri_file": mri, **extra}
        if visit:
            row["visit"] = visit
        return row

    rows = manifest.assign_mri_ids(
        [
            # One MRI: the subject, as before
            session("a1", "sub-01", "/d/sub-01/t1.nii.gz"),
            session("a2", "sub-01", "/d/sub-01/t1.nii.gz"),
            # An MRI per visit
            session("b1", "sub-02", "/d/sub-02/ses-01/t1.nii.gz", visit="01"),
            session("b2", "sub-02", "/d/sub-02/ses-01/t1.nii.gz", visit="01"),
            session("b3", "sub-02", "/d/sub-02/ses-02/t1.nii.gz", visit="02"),
            # Several MRIs, not by visit: named after the file
            session("c1", "sub-03", "/d/sub-03/pre.nii.gz"),
            session("c2", "sub-03", "/d/sub-03/post.nii"),
            # No MRI (the MNI brain)
            {"id": "d1", "subject": "sub-04"},
        ]
    )
    ids = {r["id"]: r["mri_id"] for r in rows}
    assert ids == {
        "a1": "sub-01",
        "a2": "sub-01",
        "b1": "sub-02_ses-01",
        "b2": "sub-02_ses-01",
        "b3": "sub-02_ses-02",
        "c1": "sub-03_pre",
        "c2": "sub-03_post",
        "d1": "sub-04",
    }
    # Surface extraction runs once per MRI
    assert [g[0]["id"] for g in manifest.by_mri(rows).values()] == [
        "a1",
        "b1",
        "b3",
        "c1",
        "c2",
        "d1",
    ]
    layout = Layout("/o")
    assert str(layout.surfaces_dir(rows[0])) == "/o/coreg/surfaces/sub-01"
    assert str(layout.surfaces_dir(rows[4])) == "/o/coreg/surfaces/sub-02_ses-02"
    bids = BIDSLayout("/o")
    assert str(bids.surfaces_dir(rows[0])) == "/o/sub-01/anat/coreg"
    assert str(bids.surfaces_dir(rows[4])) == "/o/sub-02/ses-02/anat/coreg"
    assert str(bids.surfaces_dir(rows[5])) == "/o/sub-03/anat/coreg/pre"

    # A later run of some of the sessions keeps the MRI an earlier run recorded
    later = manifest.assign_mri_ids(
        [session("b3", "sub-02", "/d/sub-02/ses-02/t1.nii.gz", visit="02")],
        {"b3": "sub-02_ses-02"},
    )
    assert later[0]["mri_id"] == "sub-02_ses-02"


def test_a_head_model_is_made_from_one_mri():
    rows = [
        {
            "id": "b1",
            "subject": "s",
            "smri_file": "/a.nii",
            "visit": "1",
            "head_model_id": "s",
        },
        {
            "id": "b2",
            "subject": "s",
            "smri_file": "/b.nii",
            "visit": "2",
            "head_model_id": "s",
        },
    ]
    with pytest.raises(ValueError, match="different MRIs"):
        manifest.assign_mri_ids(rows)


def test_the_old_british_names_still_work_with_a_warning():
    from osl_ephys.pipeline.layout import parcellation_options
    from osl_ephys.preproc import qc
    from osl_ephys.preproc.functions import detect_artefacts, detect_artifacts

    config = {
        "parcellation": [
            {
                "parcellate": {
                    "parcellation_file": "atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz",
                    "orthogonalisation": "symmetric",
                }
            }
        ]
    }
    with pytest.warns(
        FutureWarning, match="orthogonalisation.*renamed orthogonalization"
    ):
        stage = cfg.load_config(config)["stages"][0]
    options, _ = parcellation_options(stage)
    assert options["orthogonalization"] == "symmetric"
    assert "orthogonalisation" not in options
    # Old function names are aliases of the new ones
    assert detect_artefacts.__wrapped__ is detect_artifacts
    assert qc.plot_digitisation.__wrapped__ is qc.plot_digitization
    with pytest.warns(FutureWarning, match="renamed plot_digitization"):
        assert qc.plot_digitisation(type("R", (), {"info": {"dig": None}})()) is None
