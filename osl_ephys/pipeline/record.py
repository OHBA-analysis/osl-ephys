"""Keeping track of the stages run in an output directory.

The file ``<outdir>/pipeline.json`` lists the stages that have run in the
output directory, in order. It has two uses.

**Running a pipeline in parts.** A pipeline can be one config, or several
configs run one after the other into the same output directory (e.g. one
for the preprocessing, one for the source reconstruction, one for the
statistics). Both give the same stage names, files and report. For that,
each run compares its stages with the ones already listed, and adds its new
ones to the list:

- A stage with a ``name`` is the stage of that name. If it ran before, it
  runs again. (A name of another section's stage is an error.)
- An unnamed stage with exactly the same steps as an earlier unnamed stage
  of its section is that stage, run again. This is how a run that stopped
  halfway is resumed.
- An unnamed stage with entirely different steps is a new stage. It is
  numbered as it would be in one config: statistics run after the sign
  flip get the stages ``preproc2`` and ``group2``.
- An unnamed stage with some of the same steps is most likely an earlier
  stage that was changed, e.g. with a step added. Rerunning the earlier
  stage and adding a new one would both be a guess, so the run stops and
  asks to decide: give the stage a ``name`` to keep both, or pass
  ``overwrite=True`` to replace the earlier stage.

**Knowing what each stage reads.** A stage reads the latest data that the
stages listed before it wrote for a session (see
:func:`osl_ephys.pipeline.chain.session_inputs`).
"""

from __future__ import annotations

import json
import inspect
import logging
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

from osl_ephys.pipeline import config as cfg

logger = logging.getLogger("osl_ephys")


def load(path) -> list[dict]:
    """The stages listed in a ``pipeline.json``, in order; an empty list if
    there is no file yet."""
    path = Path(path)
    if not path.exists():
        return []
    return json.loads(path.read_text())["stages"]


def save(path, recorded, settings=None) -> None:
    """Write the list of stages to a ``pipeline.json``, with the output
    directory's layout settings (``layout``, and ``preproc_dir`` and
    ``surfaces_dir`` when given; kept from the file if not given)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text()) if path.exists() else {}
    if isinstance(settings, str):
        settings = {"layout": settings}
    data.update({k: v for k, v in (settings or {}).items() if v})
    data["stages"] = recorded
    path.write_text(json.dumps(data, indent=1, default=str))


def entry(stage, extra_funcs=None) -> dict:
    """A stage as ``pipeline.json`` lists it: its name, section, ``by``,
    whether the config named it, its step names, its config, and the code
    of its custom steps (those of ``extra_funcs`` it uses)."""
    out = {
        "name": stage.name,
        "section": stage.section,
        "level": stage.level,
        "by": stage.by,
        "named": stage.named,
        "steps": [name for name, _ in stage.steps],
        "config": stage.to_config(),
    }
    code = custom_code(stage, extra_funcs)
    if code:
        out["code"] = code
    return out


def source_code(func) -> str:
    """The source code of a custom function: what :func:`keep_source` kept, or
    else read from its file."""
    kept = getattr(func, "_source_code", None)
    if kept is not None:
        return kept
    try:
        return inspect.getsource(func)
    except (OSError, TypeError):
        return f"# The code of {func.__name__} could not be read"


def keep_source(extra_funcs) -> None:
    """Keep the source code of custom functions with them. A worker process
    cannot read the source of a function defined in a notebook or in the script
    being run."""
    for func in extra_funcs or []:
        with suppress(AttributeError, TypeError):
            func._source_code = source_code(func)


def custom_code(stage, extra_funcs) -> dict:
    """The source code of the custom functions a stage's steps use, by the
    step's name."""
    from osl_ephys.pipeline.registry import config_name

    names = {name for name, _ in stage.steps}
    code = {}
    for func in extra_funcs or []:
        name = config_name(func.__name__)
        if name in names or func.__name__ in names:
            code[name] = source_code(func)
    return code


def resolve(stages, recorded, overwrite=False, extra_funcs=None):
    """Match a config's stages with the stages already run in the output
    directory.

    Each stage of the config gets the name it has in the output directory,
    following the rules in this module's description, and the new stages
    are added to the list.

    Parameters
    ----------
    stages : list of Stage
        The config's stages.
    recorded : list of dict
        The stages listed in ``pipeline.json``.
    overwrite : bool, optional
        Replace an earlier stage that the config changed, instead of
        stopping.
    extra_funcs : list of callable, optional
        The custom steps, whose code the record keeps.

    Returns
    -------
    stages : list of Stage
        The config's stages, with their names in the output directory.
    recorded : list of dict
        The updated list of stages, in the order they run.
    """
    recorded = [dict(r) for r in recorded]
    earlier = list(range(len(recorded)))  # the stages of earlier runs
    earlier_names = [r["name"] for r in recorded]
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
            recorded.append(entry(stage, extra_funcs))
        else:
            recorded[index] = entry(stage, extra_funcs)
            earlier = [i for i in earlier if i != index]
        resolved.append(stage)
    # Inputs refer to stages by the names they now have
    resolved = [
        replace(s, input=renamed.get(s.input, s.input)) if s.input else s
        for s in resolved
    ]
    cfg.check_inputs(resolved, earlier_names)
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


def _makes_surfaces(entry) -> bool:
    """Whether a coreg stage makes surfaces: runs a step once per subject
    (e.g. ``extract_surfaces``, ``recon_all``)."""
    from osl_ephys.pipeline import registry

    registry.load_steps()
    steps = registry._REGISTRY.get("coreg", {})
    return any(
        name in steps and steps[name].per == "subject"
        for name in entry.get("steps", [])
    )


def contexts(recorded) -> dict:
    """Which surfaces, coregistration and source reconstruction each stage
    uses.

    A coreg stage needs surfaces, a source_recon stage a coregistration,
    and a parcellation stage both. They use the latest coreg and
    source_recon stages before them (or themselves); the surfaces are those
    of the latest coreg stage that made surfaces, so that a coreg stage
    that only redoes the coregistration uses the surfaces made before it.
    This matters only when those sections run more than once, each into its
    own folder.

    Returns
    -------
    contexts : dict
        For each stage name, ``{"surfaces": name, "coreg": name,
        "source_recon": name}`` of the stages it uses (each can be absent).
    """
    found, current = {}, {}
    for r in recorded:
        if r["section"] in ("coreg", "source_recon"):
            current[r["section"]] = r["name"]
        if r["section"] == "coreg" and _makes_surfaces(r):
            current["surfaces"] = r["name"]
        found[r["name"]] = dict(current)
    return found
