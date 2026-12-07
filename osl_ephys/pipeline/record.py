"""The stages run in an output directory, kept in ``<outdir>/pipeline.json``.

Running a pipeline as one config or as several configs one after the other
into the same output directory gives the same stage names, files and report.
For that, each run adds its stages to the record of the output directory
instead of starting again:

- A stage the config names is that stage: a stage of the record with the
  same name is rerun (it must be of the same section).
- An unnamed stage whose steps are those of an unnamed stage of the same
  section in the record is that stage, run again (e.g. resuming a run).
- An unnamed stage with other steps than every unnamed stage of its section
  in the record is a new stage, numbered as it would be in one config:
  a statistics config run after the sign flip has stages ``preproc2`` and
  ``group2``.
- An unnamed stage that shares some steps with a stage of the record but
  not all is most likely that stage changed (e.g. a step added to the
  preprocessing). That is an error, as a rerun and a new stage would both
  be guesses: the config names the stage to keep both, or ``overwrite``
  replaces the recorded stage.

The record also gives the order of the stages, which decides what each stage
reads: the latest data of a session written by the stages before it.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

logger = logging.getLogger("osl_ephys")


def load(path) -> list[dict]:
    """The recorded stages, in pipeline order; none if there is no record."""
    path = Path(path)
    if not path.exists():
        return []
    return json.loads(path.read_text())["stages"]


def save(path, recorded) -> None:
    """Write the record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"stages": recorded}, indent=1, default=str))


def entry(stage) -> dict:
    """A stage as the record keeps it."""
    return {
        "name": stage.name,
        "section": stage.section,
        "level": stage.level,
        "by": stage.by,
        "named": stage.named,
        "steps": [name for name, _ in stage.steps],
        "config": stage.to_config(),
    }


def resolve(stages, recorded, overwrite=False):
    """The config's stages named as the record has them, and the record with
    the config's stages added (see the module's description).

    Parameters
    ----------
    stages : list of Stage
        The config's stages.
    recorded : list of dict
        The stages recorded in the output directory.
    overwrite : bool, optional
        Replace a recorded stage whose steps an unnamed stage of the config
        changed, instead of stopping.

    Returns
    -------
    stages : list of Stage
        The stages with their names in this output directory.
    recorded : list of dict
        The record with the config's stages, in pipeline order.
    """
    recorded = [dict(r) for r in recorded]
    earlier = list(range(len(recorded)))  # the stages of earlier runs
    resolved, renamed = [], {}
    taken = {r["name"] for r in recorded} | {s.name for s in stages if s.named}
    for stage in stages:
        steps = [name for name, _ in stage.steps]
        if stage.named:
            index = _find(recorded, lambda r: r["name"] == stage.name)
            if index is not None and recorded[index]["section"] != stage.section:
                raise ValueError(
                    f"The output directory has a {recorded[index]['section']} stage "
                    f"named '{stage.name}'; this config's {stage.section} stage cannot "
                    "have that name."
                )
        else:
            same = [i for i in earlier if _unnamed_of(recorded[i], stage.section)]
            index = next((i for i in same if recorded[i]["steps"] == steps), None)
            if index is None:
                changed = next(
                    (i for i in same if set(recorded[i]["steps"]) & set(steps)), None
                )
                if changed is not None and not overwrite:
                    raise ValueError(
                        f"The output directory has a '{recorded[changed]['name']}' "
                        f"stage with the steps {recorded[changed]['steps']}; this "
                        f"config's unnamed {stage.section} stage has the steps "
                        f"{steps}. Name the stage (name: ...) to keep both, or pass "
                        f"overwrite=True to replace '{recorded[changed]['name']}'."
                    )
                index = changed
            if index is not None:
                name = recorded[index]["name"]
            else:
                name, n = stage.section, 1
                while name in taken:
                    n += 1
                    name = f"{stage.section}{n}"
            taken.add(name)
            if name != stage.name:
                renamed[stage.name] = name
                stage = replace(stage, name=name)
        if index is None:
            recorded.append(entry(stage))
        else:
            recorded[index] = entry(stage)
            earlier = [i for i in earlier if i != index]
        resolved.append(stage)
    # Inputs refer to stages by the names they now have
    resolved = [
        replace(s, input=renamed.get(s.input, s.input)) if s.input else s for s in resolved
    ]
    if renamed:
        logger.info(
            "Stages named as in the output directory: "
            + ", ".join(f"{a} -> {b}" for a, b in renamed.items())
        )
    return resolved, recorded


def _find(recorded, condition):
    return next((i for i, r in enumerate(recorded) if condition(r)), None)


def _unnamed_of(record, section) -> bool:
    return record["section"] == section and not record.get("named")


def contexts(recorded) -> dict:
    """For each stage, the coreg and source_recon stages whose outputs it
    uses: the latest of each before it, or itself."""
    found, current = {}, {}
    for r in recorded:
        if r["section"] in ("coreg", "source_recon"):
            current[r["section"]] = r["name"]
        found[r["name"]] = dict(current)
    return found
