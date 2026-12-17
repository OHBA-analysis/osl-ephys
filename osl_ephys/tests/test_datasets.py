"""The datasets of the tutorials: registry, sessions and downloads."""

import urllib.error
import urllib.request
from pathlib import Path

import pytest

from osl_ephys import datasets
from osl_ephys.datasets import _fetch
from osl_ephys.pipeline.cli import _numbers


@pytest.fixture
def no_download(monkeypatch, tmp_path):
    """fetch returns where a file would go, and records what was asked for."""
    monkeypatch.setenv("OSL_EPHYS_DATA", str(tmp_path))
    fetched = []

    def fetch(name, processor=None):
        fetched.append(name)
        return tmp_path / name

    monkeypatch.setattr(datasets, "fetch", fetch)
    return fetched


def test_the_registry_has_every_wakeman_henson_file():
    names = [n for n in _fetch.names() if n.startswith("ds000117/")]
    maxfiltered = [n for n in names if n.endswith("_proc-sss_meg.fif")]
    raw = [n for n in names if n.endswith("_meg.fif") and n not in maxfiltered]
    assert len(maxfiltered) == len(raw) == 16 * 6
    assert len([n for n in names if n.endswith("_T1w.nii.gz")]) == 16


def test_every_registry_entry_has_a_checksum_and_url():
    registry = _fetch._pooch()
    for name in registry.registry:
        assert registry.registry[name].startswith("md5:")
        assert registry.get_url(name).startswith("https://")


def test_the_data_directory_follows_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("OSL_EPHYS_DATA", str(tmp_path))
    assert datasets.data_directory() == tmp_path
    assert Path(_fetch._pooch().abspath) == tmp_path
    monkeypatch.delenv("OSL_EPHYS_DATA")
    assert datasets.data_directory() == Path.home() / "osl_ephys_data"


def test_wakeman_henson_sessions(no_download, tmp_path):
    sessions = datasets.wakeman_henson(subjects=[1, 12], runs=[2, 6])
    assert [s["id"] for s in sessions] == [
        "sub-01_run-02",
        "sub-01_run-06",
        "sub-12_run-02",
        "sub-12_run-06",
    ]
    assert sessions[2]["subject"] == "sub-12"
    assert sessions[2]["raw_file"].endswith(
        "derivatives/meg_derivatives/sub-12/ses-meg/meg/"
        "sub-12_ses-meg_task-facerecognition_run-02_proc-sss_meg.fif"
    )
    assert sessions[2]["smri_file"].endswith("sub-12_ses-mri_acq-mprage_T1w.nii.gz")
    # Every file asked for is in the registry
    assert set(no_download) <= set(_fetch.names())


def test_wakeman_henson_raw_without_mri(no_download):
    sessions = datasets.wakeman_henson(
        subjects="all", runs=1, maxfiltered=False, mri=False
    )
    assert len(sessions) == 16
    assert "smri_file" not in sessions[0]
    assert sessions[0]["raw_file"].endswith(
        "ds000117/sub-01/ses-meg/meg/sub-01_ses-meg_task-facerecognition_run-01_meg.fif"
    )
    assert set(no_download) <= set(_fetch.names())


@pytest.mark.parametrize("subjects, runs", [(17, 1), (0, 1), (1, 7)])
def test_wakeman_henson_checks_before_downloading(no_download, subjects, runs):
    with pytest.raises(ValueError):
        datasets.wakeman_henson(subjects=subjects, runs=runs)
    assert no_download == []


def test_osf_names():
    assert datasets.osf_names() == [
        "camcan_glm",
        "notts_ctf",
        "wakeman_henson_group",
    ]
    with pytest.raises(ValueError, match="camcan_glm"):
        datasets.osf("camcan")


def test_an_unknown_file_is_not_downloaded():
    with pytest.raises(FileNotFoundError):
        _fetch.fetch("ds000117/sub-99/nothing.fif")


@pytest.mark.parametrize(
    "text, numbers",
    [("1", [1]), ("1-3", [1, 2, 3]), ("1-3,5", [1, 2, 3, 5]), ("all", "all")],
)
def test_subject_and_run_ranges(text, numbers):
    assert _numbers(text) == numbers


@pytest.mark.parametrize(
    "name",
    [
        "ds000117/sub-01/ses-mri/anat/sub-01_ses-mri_acq-mprage_T1w.nii.gz",
        "osf/notts_ctf.zip",
    ],
)
def test_the_urls_resolve(name):
    """The first bytes of a file download from where the registry says."""
    url = _fetch._pooch().get_url(name)
    request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            assert response.status in (200, 206)
    except urllib.error.HTTPError:
        raise
    except urllib.error.URLError as error:
        pytest.skip(f"No network: {error}")
