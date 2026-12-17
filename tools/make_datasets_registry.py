"""Write the registry of the datasets the tutorials download.

``osl_ephys/datasets/registry.txt`` lists each file of
:py:mod:`osl_ephys.datasets` with its checksum and the URL it is downloaded
from. This script writes it from:

- OpenNeuro ds000117 (Wakeman & Henson), snapshot 1.1.0: the MaxFiltered and
  raw recordings of the face recognition runs and the structural MRIs. The
  checksums are the MD5 of the git-annex keys in the dataset's git repository
  (github.com/OpenNeuroDatasets/ds000117), so nothing large is downloaded.
- The OSL workshop project on OSF (osf.io/zxb6c): the files listed in
  ``OSF_FILES``, with the MD5 checksums OSF reports for them.

Run it after a file in ``OSF_FILES`` is replaced or added:

    python tools/make_datasets_registry.py

It needs git and network access.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import urllib.request
from pathlib import Path

REGISTRY = Path(__file__).parents[1] / "osl_ephys" / "datasets" / "registry.txt"

OPENNEURO_DATASET = "ds000117"
OPENNEURO_SNAPSHOT = "1.1.0"
OPENNEURO_GIT = f"https://github.com/OpenNeuroDatasets/{OPENNEURO_DATASET}.git"
OPENNEURO_FILES = re.compile(
    r"derivatives/meg_derivatives/sub-\d\d/ses-meg/meg/"
    r"sub-\d\d_ses-meg_task-facerecognition_run-\d\d_proc-sss_meg\.fif"
    r"|sub-\d\d/ses-meg/meg/sub-\d\d_ses-meg_task-facerecognition_run-\d\d_meg\.fif"
    r"|sub-\d\d/ses-mri/anat/sub-\d\d_ses-mri_acq-mprage_T1w\.nii\.gz"
)

OSF_PROJECT = "zxb6c"
OSF_FILES = {
    # Name in the registry: path in the OSF project
    "camcan_glm.zip": "data/osl-ephys/camcan_glm.zip",
    "notts_ctf.zip": "data/osl-ephys/notts_ctf.zip",
    "wakeman_henson_group.zip": "data/osl-ephys/wakeman_henson_group.zip",
}


def openneuro_entries() -> list[str]:
    """Registry lines of the OpenNeuro files, from the git-annex keys."""
    with tempfile.TemporaryDirectory() as tmp:
        # Only the symbolic links git-annex keeps in place of the data are
        # needed, and they are the only blobs under 1 kB
        subprocess.run(
            ["git", "clone", "--quiet", "--no-checkout", "--depth", "1",
             "--filter=blob:limit=1k", "--branch", OPENNEURO_SNAPSHOT,
             OPENNEURO_GIT, tmp],
            check=True,
        )  # fmt: skip
        tree = subprocess.run(
            ["git", "-C", tmp, "ls-tree", "-r", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        entries = []
        for line in tree.splitlines():
            info, path = line.split("\t")
            mode, _, blob = info.split()
            if not OPENNEURO_FILES.fullmatch(path):
                continue
            if mode != "120000":
                raise RuntimeError(f"{path} is not a git-annex file")
            target = subprocess.run(
                ["git", "-C", tmp, "cat-file", "blob", blob],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            key = re.search(r"MD5E-s\d+--([0-9a-f]{32})", target)
            if key is None:
                raise RuntimeError(f"No MD5 git-annex key for {path}: {target}")
            url = (
                f"https://openneuro.org/crn/datasets/{OPENNEURO_DATASET}/snapshots/"
                f"{OPENNEURO_SNAPSHOT}/files/{path.replace('/', ':')}"
            )
            entries.append(f"{OPENNEURO_DATASET}/{path} md5:{key.group(1)} {url}")
    return sorted(entries)


def _osf_files(url: str, wanted: set[str], prefix: str = ""):
    """Every file in an OSF folder, with its path, recursively. Only the
    folders of the wanted paths are listed: OSF limits the requests an hour."""
    while url:
        with urllib.request.urlopen(url, timeout=60) as response:
            page = json.load(response)
        for item in page["data"]:
            attributes = item["attributes"]
            path = prefix + attributes["name"]
            if attributes["kind"] == "folder":
                if not any(w.startswith(path + "/") for w in wanted):
                    continue
                folder = item["relationships"]["files"]["links"]["related"]["href"]
                yield from _osf_files(folder, wanted, path + "/")
            else:
                yield path, item
        url = page["links"].get("next")


def osf_entries() -> list[str]:
    """Registry lines of the files in OSF_FILES."""
    wanted = {path: name for name, path in OSF_FILES.items()}
    entries = []
    root = f"https://api.osf.io/v2/nodes/{OSF_PROJECT}/files/osfstorage/"
    for path, item in _osf_files(root, set(wanted)):
        if path not in wanted:
            continue
        md5 = item["attributes"]["extra"]["hashes"]["md5"]
        url = f"https://osf.io/download/{item['id']}/"
        entries.append(f"osf/{wanted.pop(path)} md5:{md5} {url}")
    if wanted:
        raise RuntimeError(f"Not in the OSF project: {sorted(wanted)}")
    return sorted(entries)


def main():
    lines = [
        "# The files osl_ephys.datasets downloads: name, checksum, URL.",
        "# Written by tools/make_datasets_registry.py; do not edit by hand.",
        *openneuro_entries(),
        *osf_entries(),
    ]
    REGISTRY.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(lines) - 2} files to {REGISTRY}")


if __name__ == "__main__":
    main()
