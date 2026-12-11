"""The MaxFilter commands, built without running MaxFilter."""

import os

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
    ) == out("x_proc-tsss+trans.fif")
    assert output_file("x.fif", "out", mode="cbu") == out("x_proc-tsss+trans.fif")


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
