"""A pipeline that visits a section more than once: the stages, what each
reads, and that running it as one config or as several gives the same."""

import json
import pickle

import mne
import numpy as np
import pytest

from osl_ephys.pipeline import provenance, run_batch
from osl_ephys.pipeline.batch import MissingInputs

N_PARCELS = 5
SFREQ = 100.0

PREPROC = [{"filter": {"l_freq": 1, "h_freq": None}}]
SIGN_FLIP = [{"sign_flip": {"n_embeddings": 3}}]
STATS = [
    {"find_events": {"min_duration": 0.005}},
    {"epochs": {"tmin": -0.1, "tmax": 0.3}},
    {"glm_add_regressor": {"name": "face", "rtype": "Constant"}},
    {"glm_add_contrast": {"name": "Mean", "values": {"face": 1}}},
    {"glm_fit": {"method": "epochs", "plot_efficiency": False}},
]
GROUP_STATS = [
    {"glm_add_regressor": {"name": "Mean", "rtype": "Constant"}},
    {"glm_add_contrast": {"name": "Mean", "values": {"Mean": 1}}},
    {"glm_fit": {"method": "epochs", "plot_efficiency": False}},
]
META = {"meta": {"event_codes": {"face": 1}}}


@pytest.fixture
def sessions(tmp_path):
    """Parcel time courses with a stim channel, outside the output directory."""
    rng = np.random.default_rng(0)
    info = mne.create_info(
        [f"parcel_{i}" for i in range(N_PARCELS)] + ["STI101"],
        SFREQ,
        ["misc"] * N_PARCELS + ["stim"],
    )
    rows = []
    for subject in ("sub-01", "sub-02"):
        for run in ("run-01", "run-02"):
            data = rng.standard_normal((N_PARCELS + 1, int(30 * SFREQ)))
            data[-1] = 0
            data[-1, np.arange(100, 2900, 50)] = 1
            raw_file = tmp_path / "data" / f"{subject}_{run}-raw.fif"
            raw_file.parent.mkdir(exist_ok=True)
            mne.io.RawArray(data, info, verbose=False).save(raw_file, verbose=False)
            rows.append(
                {
                    "id": f"{subject}_{run}",
                    "subject": subject,
                    "raw_file": str(raw_file),
                }
            )
    return rows


def _names(outdir):
    return [
        r["name"] for r in json.loads((outdir / "pipeline.json").read_text())["stages"]
    ]


def _glm_info(directory, id_):
    with open(directory / id_ / f"{id_}_glm.pkl", "rb") as f:
        return pickle.load(f).info


def _check_outputs(outdir, sessions):
    for s in sessions:
        id_ = s["id"]
        assert (outdir / "preproc" / id_ / f"{id_}_preproc-raw.fif").exists()
        flipped = outdir / "preproc" / id_ / f"{id_}_desc-sflip_preproc-raw.fif"
        assert flipped.exists()
        # The second preproc stage read the sign-flipped data, and wrote its
        # GLM but not the data or epochs it only read
        assert any(
            e["section"] == "group"
            for e in provenance.read_blocks(_glm_info(outdir / "preproc2", id_))
        )
        assert not (outdir / "preproc2" / id_ / f"{id_}_preproc2-raw.fif").exists()
        assert not (outdir / "preproc2" / id_ / f"{id_}_epo.fif").exists()
        # Its record says what it wrote, for the stages after it
        records = {
            provenance.stage_of(e): e
            for e in provenance.read_records(outdir / "provenance" / f"{id_}.json")
        }
        assert records["preproc2"]["outputs"]["glm"].endswith(f"{id_}_glm.pkl")
        assert records["group"]["outputs"]["raw"] == str(flipped)
    assert (outdir / "group2" / "group_glm.pkl").exists()


def test_one_config_visits_preproc_and_group_twice(sessions, tmp_path):
    outdir = tmp_path / "out"
    config = [
        META,
        {"preproc": PREPROC},
        {"group": SIGN_FLIP},
        {"preproc": STATS},
        {"group": GROUP_STATS},
    ]
    results = run_batch(config, sessions, outdir, qc_dir=outdir / "qc")
    assert {status for _, status, _, _ in results} == {"ok"}, results
    assert _names(outdir) == ["preproc", "group", "preproc2", "group2"]
    _check_outputs(outdir, sessions)
    # The logs of the second preproc stage, and the QC of both group stages
    assert (outdir / "logs" / "preproc2" / "summary.csv").exists()
    assert (outdir / "qc" / "group" / "sign_flip" / "sign_flip.webp").exists()
    assert (outdir / "qc" / "group2" / "glm_fit").is_dir()
    report = (outdir / "qc" / "report.html").read_text()
    assert "group2/glm_fit/" in report


def test_separate_runs_give_what_one_config_gives(sessions, tmp_path):
    outdir = tmp_path / "out"
    run_batch([META, {"preproc": PREPROC}], sessions, outdir, qc_dir=False)
    run_batch([{"group": SIGN_FLIP}], sessions, outdir, qc_dir=False)
    # The statistics as their own config: its unnamed stages get the names
    # they have in one config
    results = run_batch(
        [META, {"preproc": STATS}, {"group": GROUP_STATS}],
        sessions,
        outdir,
        qc_dir=False,
    )
    assert {status for _, status, _, _ in results} == {"ok"}, results
    assert _names(outdir) == ["preproc", "group", "preproc2", "group2"]
    _check_outputs(outdir, sessions)

    # Run again, the stages are recognized and the preprocessing skipped
    run_batch(
        [META, {"preproc": STATS}, {"group": GROUP_STATS}],
        sessions,
        outdir,
        qc_dir=False,
    )
    assert _names(outdir) == ["preproc", "group", "preproc2", "group2"]
    assert (
        "Skipping preprocessing stage 'preproc2'"
        in (outdir / "logs" / "preproc2" / f"{sessions[0]['id']}.log").read_text()
    )


def test_a_changed_unnamed_stage_must_be_named_or_overwritten(sessions, tmp_path):
    outdir = tmp_path / "out"
    run_batch([{"preproc": PREPROC}], sessions[:1], outdir, qc_dir=False)
    changed = [{"preproc": PREPROC + [{"resample": {"sfreq": 50}}]}]
    with pytest.raises(ValueError, match="Name the stage"):
        run_batch(changed, sessions[:1], outdir, qc_dir=False)
    # Named, it is a stage of its own
    run_batch(
        [{"preproc": {"name": "lowrate", "steps": changed[0]["preproc"]}}],
        sessions[:1],
        outdir,
        qc_dir=False,
    )
    assert _names(outdir) == ["preproc", "lowrate"]
    assert (
        outdir / "lowrate" / sessions[0]["id"] / f"{sessions[0]['id']}_lowrate-raw.fif"
    ).exists()
    # With overwrite, it replaces the stage
    run_batch(changed, sessions[:1], outdir, qc_dir=False, overwrite=True)
    assert _names(outdir) == ["preproc", "lowrate"]
    raw = mne.io.read_raw_fif(
        outdir / "preproc" / sessions[0]["id"] / f"{sessions[0]['id']}_preproc-raw.fif",
        verbose=False,
    )
    assert raw.info["sfreq"] == 50


def test_a_stage_by_subject_runs_once_per_subject(sessions, tmp_path):
    outdir = tmp_path / "out"
    config = [{"preproc": PREPROC}, {"group": {"by": "subject", "steps": SIGN_FLIP}}]
    run_batch(config, sessions, outdir, qc_dir=outdir / "qc")
    for subject in ("sub-01", "sub-02"):
        summary = json.loads(
            (
                outdir / "qc" / "group" / subject / "sign_flip" / "summary.json"
            ).read_text()
        )
        # Each subject's template is one of its own sessions
        assert summary["template"].startswith(subject)
        assert set(summary) - {"template", "missing", "method", "method_kwargs"} == {
            f"{subject}_run-01",
            f"{subject}_run-02",
        }
        assert summary["method"] == "sdp"


def test_a_unit_with_a_failed_session_does_not_stop_the_others(
    sessions, tmp_path, capfd
):
    outdir = tmp_path / "out"
    broken = sessions + [
        {
            "id": "sub-02_run-03",
            "subject": "sub-02",
            "raw_file": str(tmp_path / "none.fif"),
        }
    ]
    config = [{"preproc": PREPROC}, {"group": {"by": "subject", "steps": SIGN_FLIP}}]
    run_batch(config, broken, outdir, qc_dir=False)
    assert "'group' (sub-02) does not run" in "".join(capfd.readouterr())
    assert (
        outdir
        / "preproc"
        / "sub-01_run-01"
        / "sub-01_run-01_desc-sflip_preproc-raw.fif"
    ).exists()
    assert not (
        outdir
        / "preproc"
        / "sub-02_run-01"
        / "sub-02_run-01_desc-sflip_preproc-raw.fif"
    ).exists()
    # Without units, the stage stops the run
    with pytest.raises(MissingInputs):
        run_batch([{"group": SIGN_FLIP}], broken, outdir, qc_dir=False)


def test_input_reads_a_named_stage(sessions, tmp_path):
    outdir = tmp_path / "out"
    config = [
        {"preproc": PREPROC},
        {"group": SIGN_FLIP},
        # The statistics on the data before the sign flip
        {"preproc": {"name": "stats", "input": "preproc", "steps": STATS}},
    ]
    run_batch([META] + config, sessions[:2], outdir, qc_dir=False)
    info = _glm_info(outdir / "stats", sessions[0]["id"])
    assert not any(e["section"] == "group" for e in provenance.read_blocks(info))


def test_input_reads_a_stage_of_an_earlier_run(sessions, tmp_path):
    outdir = tmp_path / "out"
    run_batch([META, {"preproc": PREPROC}], sessions[:2], outdir, qc_dir=False)
    run_batch([{"group": SIGN_FLIP}], sessions[:2], outdir, qc_dir=False)
    # A later run reads the preprocessed data, not the sign-flipped data
    stats = {"preproc": {"name": "stats", "input": "preproc", "steps": STATS}}
    results = run_batch([META, stats], sessions[:2], outdir, qc_dir=False)
    assert {status for _, status, _, _ in results} == {"ok"}, results
    info = _glm_info(outdir / "stats", sessions[0]["id"])
    assert not any(e["section"] == "group" for e in provenance.read_blocks(info))


def test_input_must_be_a_stage_before_it(sessions, tmp_path):
    from osl_ephys.pipeline import run_chain

    stats = {"preproc": {"name": "stats", "input": "nothing", "steps": STATS}}
    with pytest.raises(ValueError, match="not a stage before it"):
        run_batch([META, stats], sessions[:1], tmp_path / "out", qc_dir=False)
    with pytest.raises(ValueError, match="not a stage before it"):
        run_chain([META, stats], sessions[0], tmp_path / "out2")
    # Nor a stage that comes after it in the config
    config = [
        {"preproc": {"name": "a", "input": "b", "steps": PREPROC}},
        {"preproc": {"name": "b", "steps": PREPROC}},
    ]
    with pytest.raises(ValueError, match="not a stage before it"):
        run_batch(config, sessions[:1], tmp_path / "out3", qc_dir=False)


def test_save_lists_what_a_stage_writes(sessions, tmp_path):
    outdir = tmp_path / "out"
    config = [
        META,
        {"preproc": PREPROC},
        {"preproc": {"name": "stats", "save": ["epochs"], "steps": STATS}},
    ]
    run_batch(config, sessions[:1], outdir, qc_dir=False)
    id_ = sessions[0]["id"]
    written = {f.name for f in (outdir / "stats" / id_).iterdir()}
    assert f"{id_}_epo.fif" in written
    assert f"{id_}_glm.pkl" not in written and f"{id_}_stats-raw.fif" not in written
    # The figures are always written
    assert any(name.endswith(".png") for name in written)


def test_a_parcellation_reads_the_latest_sensor_data(tmp_path):
    from osl_ephys.pipeline import chain, record
    from osl_ephys.pipeline import config as cfg
    from osl_ephys.pipeline.layout import make_layout

    stages = cfg.load_config(
        [
            META,
            {"preproc": PREPROC},
            {"parcellation": ["parcellate"]},
            {"group": SIGN_FLIP},
            {"preproc": {"name": "stats", "steps": STATS}},
            {"parcellation": {"name": "second", "steps": ["parcellate"]}},
            {"group": {"name": "flip2", "steps": SIGN_FLIP}},
        ]
    )["stages"]
    pipeline = [record.entry(s) for s in stages]
    assert chain.source_space_stages(pipeline) == {
        "parcellation",
        "group",
        "stats",
        "second",
        "flip2",
    }

    # What the first three stages wrote for one session
    layout = make_layout(tmp_path)
    session = {"id": "sub-01"}
    files = {}
    for name, section in [
        ("preproc", "preproc"),
        ("parcellation", "parcellation"),
        ("group", "group"),
    ]:
        files[name] = tmp_path / f"{name}-raw.fif"
        files[name].touch()
        provenance.write_record(
            layout.record_file(session),
            provenance.record(section, stage=name, outputs={"raw": str(files[name])}),
        )
    inputs = {
        s.name: chain.session_inputs(layout, session, pipeline, s) for s in stages
    }
    # The second parcellation reads the preprocessed data, not the
    # sign-flipped parcel time courses; the stages after a sign flip read it
    assert inputs["second"]["raw"] == files["preproc"]
    assert inputs["stats"]["raw"] == files["group"]
    assert inputs["group"]["raw"] == files["parcellation"]
