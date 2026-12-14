"""The QC plots and the report on the test recordings."""

import json

import mne
import numpy as np
import pytest
from PIL import Image

from osl_ephys import files
from osl_ephys.report import generate_report
from osl_ephys.preproc.qc import save_qc_plots, gen_report_from_fif


@pytest.fixture(scope="module")
def raw():
    raw = mne.io.read_raw_fif(files.test_data.elekta, preload=True, verbose=False)
    raw.filter(1, 40, verbose=False).resample(100, verbose=False)
    raw.info["bads"] = [raw.ch_names[0]]
    raw.set_annotations(mne.Annotations([1.0], [0.5], ["bad_segment_mag"]))
    return raw


def test_save_qc_plots_and_report(raw, tmp_path):
    summary = save_qc_plots(tmp_path, "elekta", raw)
    qc = tmp_path / "preproc" / "elekta"
    assert json.loads((qc / "summary.json").read_text()) == summary
    assert summary["n_bad_channels"] == 1
    assert summary["bad_percent_mag"] > 0
    for name in ["psd", "sum_square", "channel_stds", "sensors", "digitization"]:
        assert (qc / f"{name}.webp").exists(), name

    path = generate_report(tmp_path, [{"id": "elekta"}])
    report = path.read_text()
    assert "Bad segments (%)" in report and '"elekta"' in report


def test_custom_figures_get_a_tab(raw, tmp_path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1])
    save_qc_plots(tmp_path, "elekta", raw, custom_figures={"line": fig}, plots=["psd"])
    assert (tmp_path / "preproc" / "elekta" / "custom_line.webp").exists()
    report = generate_report(tmp_path, [{"id": "elekta"}]).read_text()
    assert "Custom" in report and "custom_line.webp" in report


def test_epochs_and_manifest_columns(raw, tmp_path):
    events = mne.make_fixed_length_events(raw, duration=2.0)
    events[::2, 2] = 2
    epochs = mne.Epochs(
        raw, events, event_id={"a": 1, "b": 2}, tmin=-0.2, tmax=0.5, preload=True
    )
    summary = save_qc_plots(tmp_path, "elekta", raw, epochs=epochs, plots=["evoked"])
    assert summary["n_epochs"] == len(epochs)
    assert (tmp_path / "preproc" / "elekta" / "evoked.webp").exists()
    report = generate_report(
        tmp_path, [{"id": "elekta", "notes": "moved a lot", "raw_file": "x.fif"}]
    ).read_text()
    assert "Epochs" in report and "notes" in report and "moved a lot" in report
    assert "raw_file" not in report


def test_gen_report_from_fif(raw, tmp_path):
    fif = tmp_path / "elekta_preproc-raw.fif"
    raw.save(fif, verbose=False)
    path = gen_report_from_fif([str(fif)], tmp_path / "qc", plots=["psd"])
    assert path.exists()
    assert (tmp_path / "qc" / "preproc" / "elekta" / "psd.webp").exists()


@pytest.mark.parametrize(
    "n_parcels, drawn", [(52, True), (7, False)], ids=["known atlas", "unknown atlas"]
)
def test_frequency_bands_of_parcel_data(n_parcels, drawn):
    import matplotlib

    matplotlib.use("Agg")
    from osl_ephys.preproc.qc import plot_frequency_bands

    info = mne.create_info([f"parcel_{i}" for i in range(n_parcels)], 250.0, "misc")
    with info._unlock():
        info["lowpass"] = 45.0
    data = np.random.default_rng(0).standard_normal((n_parcels, 250 * 20))
    fig = plot_frequency_bands(mne.io.RawArray(data, info, verbose=False))
    assert (fig is not None) == drawn


def test_a_run_given_only_ids_finds_the_recorded_subject(tmp_path):
    from osl_ephys.pipeline import provenance
    from osl_ephys.report.build import complete_sessions

    provenance.write_record(
        tmp_path / "provenance" / "s1.json",
        provenance.record("session", subject="sub-01", head_model_id="s0"),
    )
    (row,) = complete_sessions([{"id": "s1"}], tmp_path)
    assert (row["subject"], row["head_model_id"]) == ("sub-01", "s0")
    # What the run was given comes first
    (row,) = complete_sessions([{"id": "s1", "subject": "x"}], tmp_path)
    assert row["subject"] == "x"
    # A session never coregistered is its own subject
    assert complete_sessions([{"id": "s2"}], tmp_path)[0]["subject"] == "s2"


def _touch(directory, paths):
    for path in paths:
        (directory / path).parent.mkdir(parents=True, exist_ok=True)
        (directory / path).write_bytes(b"")


def _views(qc_dir, sessions=({"id": "s1"},), outdir=None):
    from osl_ephys.report.build import complete_sessions, views

    return views(qc_dir, complete_sessions(list(sessions), outdir), outdir)


def _tabs(view):
    return {t["name"]: [p["path"] for p in t["plots"]] for t in view["tabs"]}


def test_an_older_qc_directory_shows_its_sections(tmp_path):
    _touch(
        tmp_path,
        [
            "preproc/s1/psd.webp",
            "sign_flip/sign_flip.webp",
            "group/glm_fit/group_glmdesign_summary.webp",
            "group/glm_permutations/group_glm_permsig99.webp",
        ],
    )
    stages, lanes, flow = _views(tmp_path)
    assert [(s["id"], s["lane"]) for s in stages] == [
        ("preproc", "session"),
        ("group", "all"),
    ]
    assert [l["key"] for l in lanes] == ["session", "all"]
    assert flow == [("preproc", "group")]
    # A group stage without a table shows its results, and its design checks apart
    group = stages[1]
    assert group["table"] is None
    assert [p["path"] for p in group["results"]] == [
        "sign_flip/sign_flip.webp",
        "group/glm_permutations/group_glm_permsig99.webp",
    ]
    assert [p["path"] for p in group["checks"]] == [
        "group/glm_fit/group_glmdesign_summary.webp"
    ]
    assert _views(tmp_path / "empty") == ([], [], [])


def test_the_pipeline_shows_every_stage_in_its_lane(tmp_path):
    from osl_ephys.pipeline import config as cfg
    from osl_ephys.pipeline import record

    config = cfg.load_config(
        [
            {"preproc": ["resample"]},
            {"coreg": ["extract_surfaces", "coregister"]},
            {"source_recon": ["beamform"]},
            {"group": [{"sign_flip": {"n_embeddings": 3}}]},
            {
                "preproc": {
                    "name": "stats",
                    "steps": ["epochs", {"glm_fit": {"method": "epochs"}}],
                }
            },
            {"group": {"by": "subject", "steps": [{"glm_fit": {"method": "epochs"}}]}},
            {
                "group": {
                    "name": "groupstats",
                    "steps": [{"glm_fit": {"method": "epochs"}}, "my_test"],
                }
            },
        ]
    )
    record.save(tmp_path / "pipeline.json", [record.entry(s) for s in config["stages"]])
    _touch(
        tmp_path,
        [
            "preproc/s1/psd.webp",
            "stats/s1/custom_glmdesign_summary.webp",
            "group/sign_flip/sign_flip.webp",
            "group2/sub-01/glm_fit/design.webp",
            "groupstats/glm_permutations/result.webp",
        ],
    )
    sessions = [{"id": "s1", "subject": "sub-01"}, {"id": "s2", "subject": "sub-02"}]
    stages, lanes, flow = _views(tmp_path, sessions)
    by_id = {s["id"]: s for s in stages}
    # Every stage, also those without plots, and the subject part of coreg apart
    assert list(by_id) == [
        "preproc",
        "coreg-surfaces",
        "coreg",
        "source_recon",
        "group",
        "stats",
        "group2",
        "groupstats",
    ]
    assert [l["key"] for l in lanes] == ["session", "subject", "all"]
    assert by_id["coreg-surfaces"]["lane"] == by_id["group2"]["lane"] == "subject"
    assert by_id["coreg-surfaces"]["col"] == by_id["coreg"]["col"]
    assert ("coreg-surfaces", "coreg") in flow and ("preproc", "coreg") in flow
    assert [s["name"] for s in by_id["coreg"]["steps"]] == ["coregister"]
    # A later preproc stage's plots are in its own folder; its GLM design has a tab
    assert _tabs(by_id["stats"])["Design"] == [
        "stats/{id}/custom_glmdesign_summary.webp"
    ]
    assert [c["key"] for c in by_id["stats"]["columns"]] == []
    # A stage by subject: a table of the subjects, with their plots
    assert [r["id"] for r in by_id["group2"]["rows"]] == ["sub-01", "sub-02"]
    assert _tabs(by_id["group2"]) == {
        "Design checks": ["group2/{unit}/glm_fit/design.webp"]
    }
    # A custom step is marked
    assert [s["custom"] for s in by_id["groupstats"]["steps"]] == [False, True]
    assert [p["title"] for p in by_id["groupstats"]["results"]] == ["result"]


def test_plots_no_session_saved_are_not_offered(tmp_path):
    _touch(tmp_path, ["preproc/s1/psd.webp", "preproc/s2/sum_square.webp"])
    (stage,), _, _ = _views(tmp_path, [{"id": "s1"}, {"id": "s2"}])
    tabs = _tabs(stage)
    # Only the plots some session has, the tabs with plots, and those with a panel
    assert tabs["Bad segments & channels"] == ["preproc/{id}/sum_square.webp"]
    assert tabs["Spectra"] == ["preproc/{id}/psd.webp"]
    assert "Head shape" not in tabs and "Summary" in tabs and "Log" in tabs
    # Each plot says what it shows and what to look for
    spectra = next(t for t in stage["tabs"] if t["name"] == "Spectra")["plots"][0]
    assert spectra["title"] == "Power spectra" and "alpha peak" in spectra["look"]


def test_the_artifacts_tab_links_to_the_ica_review_pages(tmp_path):
    _touch(
        tmp_path,
        ["preproc/s1/ica.webp", "preproc/s2/ica.webp", "ica_review/s1/single_ic.html"],
    )
    (stage,), _, _ = _views(tmp_path, [{"id": "s1"}, {"id": "s2"}])
    details = {r["id"]: r["details"] for r in stage["rows"]}
    # Relative to the report (in the qc folder), and only where there are pages
    assert details["s1"]["ica_review"] == "ica_review/s1/single_ic.html"
    assert "ica_review" not in details["s2"]


def test_the_report_script_is_valid_javascript(tmp_path):
    import shutil
    import subprocess

    from osl_ephys.report.page import JS

    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    script = tmp_path / "report.js"
    script.write_text(JS)
    result = subprocess.run(
        ["node", "--check", str(script)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


FLAG_SCRIPT = """
const DATA = {threshold: 3.5, stages: [], lanes: [], flow: [], key: [], meta: ''};
const document = {getElementById: () => ({}), addEventListener: () => {}};
const window = {addEventListener: () => {}};
const location = {hash: ''};
"""


def test_flags_point_to_problems_only(tmp_path):
    import json
    import shutil
    import subprocess

    from osl_ephys.report import content
    from osl_ephys.report.build import _columns
    from osl_ephys.report.page import JS

    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    columns = _columns(
        ["duration", "ica_eog", "heart_rate", "mni_overlap", "min_dipoles"]
    )
    rows = [
        {
            "duration": 500,
            "ica_eog": 1,
            "heart_rate": 60,
            "mni_overlap": 0.95,
            "min_dipoles": 14,
        }
        for _ in range(30)
    ]
    rows += [
        {"duration": 210},  # short: not a problem
        {"ica_eog": 14},  # many eye components
        {"heart_rate": 30},  # outside 40-120 bpm
        {"mni_overlap": 0.93},  # a little low, above the 0.9 limit: fine
        {"min_dipoles": 13},  # one fewer than the rest: fine
        {"min_dipoles": 3},  # below 5
    ]
    view = {
        "columns": columns,
        "rows": [{"id": str(i), "values": r} for i, r in enumerate(rows)],
        "tabs": [{"name": "Summary"}, {"name": "Artifacts"}],
    }
    script = tmp_path / "flags.js"
    script.write_text(
        FLAG_SCRIPT
        + JS.split("// ---- The pipeline")[0].replace(
            "const VIEWS = DATA.stages, LANES = DATA.lanes;", ""
        )
        + f"const v = {json.dumps(view)}; const st = columnStats(v);"
        + "console.log(JSON.stringify(v.rows.map(r => issuesOf(v, r, st).map(x => x.text))));"
    )
    out = subprocess.run(
        ["node", str(script)], capture_output=True, text=True, check=True
    ).stdout
    issues = json.loads(out)
    assert all(not i for i in issues[:30])
    assert issues[30] == [] and issues[33] == [] and issues[34] == []
    assert issues[31] == ["eye components high: 14 (most are 1)"]
    assert issues[32] == ["heart rate from the ECG 30 bpm, outside 40-120 bpm"]
    assert issues[35] == ["dipoles in the smallest parcel: 3 (limit 5)"]
    assert content.METRICS["ica_eog"]["tab"] == "Artifacts"


def test_the_data_over_time_shows_nulled_data_blank(raw, tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    from osl_ephys.preproc.qc import plot_data_overview

    nulled = raw.copy()
    nulled._data[:, 100:300] = 0  # two seconds nulled, as by MaxFilter
    fig = plot_data_overview(nulled, tmp_path / "overview.webp")
    assert (tmp_path / "overview.webp").exists()
    image = fig.axes[1].images[0].get_array()
    assert image.mask[:, 1:3].all() and not image.mask[:, 5].any()
    # Parcel time courses: one image of the parcels
    info = mne.create_info([f"parcel_{i}" for i in range(5)], 100.0, "misc")
    parcels = mne.io.RawArray(
        np.random.default_rng(0).standard_normal((5, 2000)), info, verbose=False
    )
    assert plot_data_overview(parcels) is not None


def test_the_ecg_and_eog_plots_mark_what_was_detected(raw):
    import matplotlib

    matplotlib.use("Agg")
    from osl_ephys.preproc.qc import plot_ecg, plot_eog

    full = mne.io.read_raw_fif(files.test_data.elekta, preload=True, verbose=False)
    for plot, kind, what in (
        (plot_ecg, "ECG", "heartbeats"),
        (plot_eog, "EOG", "blinks"),
    ):
        fig = plot(full)
        title = fig.axes[0].get_title(loc="left")
        assert f"({kind}):" in title and f"{what} detected" in title
        # The detections are marked on the whole recording
        assert len(fig.axes[0].lines[0].get_xdata()) > 0
    # Data without an ECG or EOG channel has no plot
    assert plot_ecg(raw.copy().pick("mag")) is None


def test_without_a_record_the_steps_come_from_the_data(tmp_path):
    from osl_ephys.pipeline import provenance

    info = mne.create_info(["MEG0111"], 100.0, "mag")
    raw = mne.io.RawArray(np.zeros((1, 500)), info, verbose=False)
    provenance.add_block(
        raw.info,
        provenance.record(
            "preproc", steps=[{"filter": {"l_freq": 1}}, {"my_step": {}}]
        ),
    )
    provenance.add_text_block(
        raw.info, "extra_funcs", "def my_step(dataset, userargs):\n    return dataset"
    )
    (tmp_path / "out" / "preproc" / "s1").mkdir(parents=True)
    raw.save(tmp_path / "out" / "preproc" / "s1" / "s1_preproc-raw.fif", verbose=False)
    _touch(tmp_path / "qc", ["preproc/s1/psd.webp"])
    (stage,), _, _ = _views(tmp_path / "qc", [{"id": "s1"}], tmp_path / "out")
    assert [s["name"] for s in stage["steps"]] == ["filter", "my_step"]
    assert (
        stage["steps"][0]["options"] == {"l_freq": 1}
        and not stage["steps"][0]["custom"]
    )
    assert stage["steps"][1]["custom"] and "def my_step" in stage["steps"][1]["code"]


def test_the_surfaces_can_be_elsewhere(tmp_path):
    surfaces = tmp_path / "elsewhere" / "sub-01"
    surfaces.mkdir(parents=True)
    Image.new("RGB", (4, 4)).save(surfaces / "surfaces.png")
    metrics = {"dice": 0.9, "mutual_information": 1.0}
    (surfaces / "mni_registration.json").write_text(
        json.dumps({"used": "flirt", "flirt": metrics})
    )
    # The run records where the surfaces are
    from osl_ephys.pipeline import record

    record.save(
        tmp_path / "osl" / "pipeline.json", [], {"surfaces_dir": str(surfaces.parent)}
    )
    row = {"id": "s1", "subject": "sub-01"}
    report = generate_report(tmp_path / "qc", [row], tmp_path / "osl").read_text()
    assert "MNI overlap" in report
    assert (tmp_path / "qc" / "surfaces" / "sub-01" / "surfaces.webp").exists()


def test_the_covariance_plot_and_the_band_power_maps(tmp_path):
    import mne
    import numpy as np

    from osl_ephys.parcellation.plotting import plot_band_power_maps
    from osl_ephys.source_recon.qc import plot_covariances

    rng = np.random.default_rng(0)
    info = mne.create_info([f"m{i}" for i in range(4)], 100, "mag")
    data = mne.Covariance(
        np.cov(rng.normal(size=(4, 500))) * 1e-24, info.ch_names, [], [], 500
    )
    noise = mne.Covariance(np.full(4, 1e-24), info.ch_names, [], [], 1e10)
    assert plot_covariances(data, noise, info, tmp_path / "cov.webp") is not None
    assert (tmp_path / "cov.webp").exists()

    f = np.arange(0, 50, 0.5)
    psd = rng.uniform(1, 2, size=(52, len(f)))
    fig = plot_band_power_maps(
        f,
        psd,
        "atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz",
        filename=tmp_path / "maps.webp",
    )
    assert fig is not None and (tmp_path / "maps.webp").exists()
    # Not drawn for a surface parcellation
    assert plot_band_power_maps(f, psd, "lh.aparc.annot") is None
