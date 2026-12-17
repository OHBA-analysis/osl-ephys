"""Finding and setting up FSL."""

import os

import pytest

from osl_ephys.rhino import fsl


@pytest.fixture
def clean_env(monkeypatch):
    for var in ("FSLDIR", "FSLOUTPUTTYPE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("PATH", "/usr/bin")


def _fake_fsl(directory, new_layout=True):
    (directory / "etc").mkdir(parents=True)
    (directory / "etc" / "fslversion").write_text("6.0.7")
    (directory / ("share/fsl/bin" if new_layout else "bin")).mkdir(parents=True)
    return directory


def test_setup_fsl_expands_home_and_adds_the_commands_once(
    clean_env, tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    _fake_fsl(tmp_path / "fsl")
    fsl.setup_fsl("~/fsl")
    fsl.setup_fsl("~/fsl")
    assert os.environ["FSLDIR"] == str(tmp_path / "fsl")
    assert os.environ["PATH"] == f"{tmp_path}/fsl/share/fsl/bin:/usr/bin"
    assert os.environ["FSLOUTPUTTYPE"] == "NIFTI_GZ"


def test_setup_fsl_can_be_imported_from_the_package():
    from osl_ephys import setup_fsl

    assert setup_fsl is fsl.setup_fsl


def test_setup_fsl_uses_bin_for_older_installations(clean_env, tmp_path):
    _fake_fsl(tmp_path / "fsl", new_layout=False)
    fsl.setup_fsl(tmp_path / "fsl")
    assert os.environ["PATH"].split(os.pathsep)[0] == str(tmp_path / "fsl" / "bin")


def test_check_fsl_finds_an_installation_in_the_usual_places(
    clean_env, tmp_path, monkeypatch
):
    _fake_fsl(tmp_path / "opt_fsl")
    monkeypatch.setattr(
        fsl, "FSL_LOCATIONS", (str(tmp_path / "nowhere"), str(tmp_path / "opt_fsl"))
    )
    fsl.check_fsl()
    assert os.environ["FSLDIR"] == str(tmp_path / "opt_fsl")


def test_check_fsl_says_how_to_point_at_fsl(clean_env, tmp_path, monkeypatch):
    monkeypatch.setattr(fsl, "FSL_LOCATIONS", (str(tmp_path / "nowhere"),))
    with pytest.raises(RuntimeError, match=r"osl_ephys\.rhino\.setup_fsl"):
        fsl.check_fsl()
