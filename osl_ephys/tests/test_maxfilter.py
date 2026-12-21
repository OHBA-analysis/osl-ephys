"""The MaxFilter commands, built without running MaxFilter."""

import os
from pathlib import Path

from osl_ephys import files
from osl_ephys.maxfilter import maxfilter, output_file
from osl_ephys.maxfilter.steps import maxfilter as maxfilter_step
from osl_ephys.pipeline.config import load_config
from osl_ephys.pipeline.layout import Layout


def test_the_command_has_the_flags():
    options = {
        "maxpath": "maxfilter",
        "tsss": True,
        "st": 10,
        "corr": 0.98,
        "movecomp": True,
        "headpos": True,
        "bads": "2233 2312",
        "scanner": "Neo",
        "autobad": False,
    }
    command = maxfilter._build_command(options, "in.fif", "out/in_proc-tsss.fif")
    assert command.startswith("maxfilter -f in.fif -o out/in_proc-tsss.fif")
    for flag in [
        "-st 10 -corr 0.98",
        "-movecomp",
        "-hp out/in_proc-tsss_headpos.log",
        "-bad 2233 2312",
        "-autobad off",
        "-cal",
        "-ctc",
    ]:
        assert flag in command, flag


def test_output_names_follow_bids():
    # The output name is joined with the platform's separator
    def out(name):
        return os.path.join("out", name)

    assert output_file("sub-01_task-rest_meg.fif", "out") == out(
        "sub-01_task-rest_proc-sss_meg.fif"
    )
    assert output_file("sub-01_task-rest_meg.fif", "out", tsss=True) == out(
        "sub-01_task-rest_proc-tsss_meg.fif"
    )
    assert output_file(
        "x.fif", "out", mode="multistage", tsss=True, trans="default"
    ) == out("x_proc-tsssTrans.fif")
    assert output_file("x.fif", "out", mode="cbu") == out("x_proc-tsssTrans.fif")


def test_the_step_in_a_dry_run(tmp_path, capsys):
    session = {"id": "elekta", "raw_file": str(files.test_data.elekta)}
    stage = load_config({"maxfilter": ["maxfilter"]})["stages"][0]
    dataset = {
        "session": session,
        "paths": Layout(tmp_path).stage_paths(session, stage),
    }
    dataset = maxfilter_step(
        dataset, {"mode": "multistage", "tsss": True, "dryrun": True}
    )
    assert dataset["maxfilter_file"].startswith(str(tmp_path / "maxfilter"))
    assert dataset["maxfilter_file"].endswith("_proc-tsss.fif")
    printed = capsys.readouterr().out
    assert "-autobad on" in printed and "-st 10" in printed


def test_the_scanner_of_the_session(tmp_path, capsys):
    # A session's scanner column sets the calibration files, unless the
    # config gives a scanner
    from osl_ephys.maxfilter.maxfilter import _SCANNER_FILES

    session = {
        "id": "elekta",
        "raw_file": str(files.test_data.elekta),
        "scanner": "VectorView2",
    }
    stage = load_config({"maxfilter": ["maxfilter"]})["stages"][0]
    paths = Layout(tmp_path).stage_paths(session, stage)

    maxfilter_step({"session": session, "paths": paths}, {"dryrun": True})
    printed = capsys.readouterr().out
    assert f"-cal {_SCANNER_FILES['VectorView2']['cal']}" in printed

    maxfilter_step(
        {"session": session, "paths": paths}, {"scanner": "Neo", "dryrun": True}
    )
    printed = capsys.readouterr().out
    assert f"-cal {_SCANNER_FILES['Neo']['cal']}" in printed
    assert _SCANNER_FILES["VectorView2"]["cal"] not in printed

    # Calibration files given in the config: the session's scanner is not used
    maxfilter_step(
        {"session": {**session, "scanner": "TRIUX"}, "paths": paths},
        {"cal": "my_cal.dat", "ctc": "my_ctc.fif", "dryrun": True},
    )
    printed = capsys.readouterr().out
    assert "-cal my_cal.dat" in printed and "-ctc my_ctc.fif" in printed


def test_the_maxfilter_output_in_the_bids_layout(tmp_path):
    # MaxFilter's output goes in the session's data folder with BIDS's proc
    # entity (computed without running MaxFilter)
    from osl_ephys.pipeline.bids import BIDSLayout

    raw_file = "/raw/sub-01/ses-meg/meg/sub-01_ses-meg_task-rest_run-01_meg.fif"
    session = {
        "id": "sub-01_ses-meg_task-rest_run-01",
        "subject": "sub-01",
        "visit": "meg",
        "task": "rest",
        "run": "01",
        "raw_file": raw_file,
    }
    stage = load_config({"maxfilter": ["maxfilter"]})["stages"][0]
    folder = BIDSLayout(tmp_path).stage_paths(session, stage)["session_dir"]
    assert folder == tmp_path / "sub-01" / "ses-meg" / "meg"
    assert output_file(raw_file, str(folder), tsss=True) == str(
        folder / "sub-01_ses-meg_task-rest_run-01_proc-tsss_meg.fif"
    )


def test_the_mne_maxwell_filter(tmp_path):
    import mne
    import pytest

    from osl_ephys.maxfilter.mne_maxwell import calibration_files
    from osl_ephys.maxfilter.steps import _mne_options
    from osl_ephys.pipeline import registry

    session = {"id": "elekta", "raw_file": str(files.test_data.elekta)}
    stage = load_config({"maxfilter": ["maxfilter"]})["stages"][0]

    def run(options):
        dataset = {
            "session": session,
            "paths": Layout(tmp_path).stage_paths(session, stage),
        }
        return maxfilter_step(dataset, {"program": "mne", **options})

    # Written to the stage's folder, named as MaxFilter's output
    dataset = run({"tsss": True, "st": 4})
    out = Path(dataset["maxfilter_file"])
    assert out.parent == tmp_path / "maxfilter" / "elekta"
    assert out.name.endswith("_proc-tsss.fif")
    assert dataset["outputs"]["raw"] == str(out)
    raw = mne.io.read_raw_fif(out, verbose=False)
    # MNE records the SSS in the data, as MaxFilter does
    assert raw.info["proc_history"][0]["max_info"]["max_st"]["buflen"] == 4
    # MNE's names for the options
    dataset = run({"st_duration": 4})
    assert dataset["maxfilter_file"].endswith("_proc-tsss.fif")
    with pytest.raises(ValueError, match="program must be one of"):
        run({"program": "elekta"})

    # MaxFilter's options as MNE's: those it has, converted; the others dropped
    options = _mne_options(
        {
            "mode": "multistage",
            "maxpath": "/neuro/bin/util/maxfilter",
            "inorder": 7,
            "origin": [0, 0, 40],
            "bads": "2233 2312",
            "headpos": True,
        }
    )
    assert options == {
        "autobad": True,
        "int_order": 7,
        "origin": [0.0, 0.0, 0.04],
        "bads": ["MEG2233", "MEG2312"],
        "headpos": True,
    }
    assert _mne_options({})["autobad"] is False
    assert _mne_options({"mode": "cbu"})["trans"] == "default"

    with pytest.raises(ValueError, match="Unknown scanner"):
        calibration_files("Triux")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        calibration_files(cal="/no/sss_cal.dat")
    # The OHBA presets are the licensed MaxFilter's (only on the OHBA computers)
    assert calibration_files("VectorView") == (None, None)
    # One step for both programs
    assert set(registry.registered("maxfilter")) == {"maxfilter"}
    assert "maxwell_filter" not in registry.registered("preproc")


def test_save_with_raw_puts_the_file_next_to_the_recording(tmp_path):
    import shutil

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw_file = raw_dir / "sub-01_task-rest_meg.fif"
    shutil.copy(files.test_data.elekta, raw_file)
    session = {"id": "s1", "raw_file": str(raw_file)}
    stage = load_config({"maxfilter": ["maxfilter"]})["stages"][0]
    dataset = {
        "session": session,
        "paths": Layout(tmp_path / "out").stage_paths(session, stage),
    }
    dataset = maxfilter_step(dataset, {"program": "mne", "save_with_raw": True})
    assert dataset["maxfilter_file"] == str(
        raw_dir / "sub-01_task-rest_proc-sss_meg.fif"
    )
    assert Path(dataset["maxfilter_file"]).exists()
    assert not list((tmp_path / "out").rglob("*.fif"))
