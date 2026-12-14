"""Write the people in AUTHORS to the software's citation metadata.

Every release on GitHub is archived on Zenodo by the GitHub-Zenodo
integration, which takes its metadata from ``.zenodo.json``. This script
writes that file, and the authors of ``CITATION.cff`` (GitHub's "Cite this
repository"), from ``AUTHORS``: its authors first, then its contributors, in
the order AUTHORS lists them, as MNE-Python credits everyone who contributed.
Their given and family names, ORCID and affiliation are taken from
``CITATION.cff`` where it has them; an ORCID can also be written after a name
in AUTHORS.

Run it before a release, after adding the new contributors to AUTHORS:

    python tools/update_citation.py

``--check`` writes nothing: it fails if the files are not up to date with
AUTHORS, and lists the people in the git history (with ``.mailmap``) who are
not in AUTHORS.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
AUTHORS = ROOT / "AUTHORS"
CITATION = ROOT / "CITATION.cff"
ZENODO = ROOT / ".zenodo.json"

_ORCID = re.compile(r"\s*\(?(\d{4}-\d{4}-\d{4}-\d{3}[\dX])\)?\s*$")
_PARTICLES = {"van", "von", "de", "der", "den", "la", "le", "du", "di", "da", "dos"}

DESCRIPTION = (
    "<p>osl-ephys (the OHBA Software Library for electrophysiological data) is "
    "a Python toolbox for the analysis of M/EEG data, built on MNE-Python: "
    "preprocessing, coregistration and source reconstruction, parcellation, "
    "sign flipping and statistics, from one config, with a QC report.</p>"
)


def read_authors(path=AUTHORS) -> list[dict]:
    """The people in AUTHORS, in order, with their section and ORCID."""
    people, section = [], None
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith((" ", "\t")):
            section = line.strip().lower()
            continue
        name = line.strip()
        orcid = None
        match = _ORCID.search(name)
        if match:
            orcid = match.group(1)
            name = name[: match.start()].strip()
        people.append({"name": name, "orcid": orcid, "section": section})
    return people


def split_name(name: str) -> tuple[str, str]:
    """``(given, family)`` of a full name, keeping particles with the family
    name (``Mats van Es`` gives ``("Mats", "van Es")``)."""
    words = name.split()
    i = len(words) - 1
    while i > 1 and words[i - 1].lower() in _PARTICLES:
        i -= 1
    return " ".join(words[:i]), " ".join(words[i:])


def _key(given: str, family: str) -> str:
    """A person as their family name and first given name, to match names
    written with and without middle initials."""
    first = given.split()[0] if given else ""
    return f"{first} {family}".lower()


def people() -> list[dict]:
    """AUTHORS, with the details CITATION.cff has of each person."""
    cff = yaml.safe_load(CITATION.read_text())
    known = {
        _key(a.get("given-names", ""), a.get("family-names", "")): a
        for a in cff.get("authors", [])
    }
    out = []
    for person in read_authors():
        given, family = split_name(person["name"])
        entry = dict(known.get(_key(given, family), {}))
        entry.setdefault("given-names", given)
        entry.setdefault("family-names", family)
        if person["orcid"]:
            entry["orcid"] = f"https://orcid.org/{person['orcid']}"
        out.append(entry)
    return out


def zenodo_metadata(everyone: list[dict]) -> dict:
    """The contents of ``.zenodo.json``."""
    cff = yaml.safe_load(CITATION.read_text())
    creators = []
    for p in everyone:
        creator = {"name": f"{p['family-names']}, {p['given-names']}"}
        if p.get("orcid"):
            creator["orcid"] = p["orcid"].rsplit("/", 1)[-1]
        if p.get("affiliation"):
            creator["affiliation"] = p["affiliation"]
        creators.append(creator)
    paper = cff.get("preferred-citation", {}).get("doi", "")
    return {
        "title": cff["title"],
        "upload_type": "software",
        "description": DESCRIPTION,
        "creators": creators,
        "keywords": cff.get("keywords", []),
        "license": "Apache-2.0",
        "related_identifiers": [
            {
                "identifier": paper.replace("https://doi.org/", ""),
                "relation": "isDocumentedBy",
                "resource_type": "publication-article",
                "scheme": "doi",
            }
        ],
    }


def citation_text(everyone: list[dict]) -> str:
    """CITATION.cff with its authors replaced (the rest kept as written)."""
    text = CITATION.read_text()
    lines = ["authors:"]
    for p in everyone:
        lines.append(f"  - family-names: {p['family-names']}")
        lines.append(f"    given-names: {p['given-names']}")
        for key in ("orcid", "affiliation"):
            if p.get(key):
                lines.append(f"    {key}: {p[key]}")
    # The top-level authors block: from "authors:" to the next top-level key
    return re.sub(
        r"^authors:\n(?:[ -].*\n)*",
        "\n".join(lines) + "\n",
        text,
        count=1,
        flags=re.MULTILINE,
    )


def git_contributors() -> list[str]:
    """Everyone in the git history, by name (after .mailmap)."""
    out = subprocess.run(
        ["git", "shortlog", "-sn", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [line.split("\t", 1)[1].strip() for line in out.splitlines() if "\t" in line]


def main(argv=None) -> int:
    check = "--check" in (argv if argv is not None else sys.argv[1:])
    everyone = people()
    zenodo = json.dumps(zenodo_metadata(everyone), indent=2, ensure_ascii=False) + "\n"
    citation = citation_text(everyone)
    listed = {p["name"].lower() for p in read_authors()}
    missing = [n for n in git_contributors() if n.lower() not in listed]
    # (On GitHub Actions, as warnings on the run's page)
    prefix = "::warning::" if os.environ.get("GITHUB_ACTIONS") else ""
    for name in missing:
        print(
            f"{prefix}In the git history but not in AUTHORS: {name} (add them, or "
            "map the name to theirs in .mailmap)"
        )
    if check:
        stale = [
            f.name
            for f, text in ((ZENODO, zenodo), (CITATION, citation))
            if not f.exists() or f.read_text() != text
        ]
        if stale:
            print(
                f"Not up to date with AUTHORS: {', '.join(stale)}; run "
                "python tools/update_citation.py"
            )
            return 1
        return 0
    ZENODO.write_text(zenodo)
    CITATION.write_text(citation)
    print(f"Wrote {len(everyone)} people to {ZENODO.name} and {CITATION.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
