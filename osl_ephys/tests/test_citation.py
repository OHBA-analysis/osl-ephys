"""The citation metadata (.zenodo.json, CITATION.cff) lists the people in
AUTHORS: run tools/update_citation.py after changing AUTHORS."""

import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(
    not (ROOT / "tools" / "update_citation.py").exists(),
    reason="not a source checkout",
)


@pytest.fixture(scope="module")
def tool():
    return runpy.run_path(str(ROOT / "tools" / "update_citation.py"))


def test_the_citation_files_are_up_to_date_with_authors(tool):
    everyone = tool["people"]()
    zenodo = json.loads((ROOT / ".zenodo.json").read_text())
    assert zenodo == tool["zenodo_metadata"](everyone)
    assert (ROOT / "CITATION.cff").read_text() == tool["citation_text"](everyone)
    # Everyone in AUTHORS, in its order
    names = [c["name"] for c in zenodo["creators"]]
    assert len(names) == len(tool["read_authors"]())
    assert names[1] == "van Es, Mats W.J."


def test_names_are_split_with_their_particles(tool):
    assert tool["split_name"]("Mats van Es") == ("Mats", "van Es")
    assert tool["split_name"]("Chetan Gohil") == ("Chetan", "Gohil")
    assert tool["split_name"]("Mark W. Woolrich") == ("Mark W.", "Woolrich")
