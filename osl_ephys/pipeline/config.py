"""Loading and checking a pipeline config.

A config is a list of stages, in the order they run. Each stage names the
section whose steps it runs, and lists the steps::

    - meta: {event_codes: {famous: 5, unfamiliar: 13}}
    - preproc:
        - filter: {l_freq: 1, h_freq: 45}
        - bad_segments: {picks: mag}
    - coreg:
        - extract_surfaces: {include_nose: false}
        - coregister: {use_nose: false}
    - source_recon:
        - forward_model: {gridstep: 8}
        - beamform: {chantypes: [mag, grad]}
    - parcellation:
        - parcellate: {parcellation_file: atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz}
    - group:
        - sign_flip: {}
    - preproc:                         # a section can come back
        name: stats
        steps:
          - epochs: {tmin: -0.2, tmax: 0.3}
          - glm_fit: {method: epochs}

The sections are ``maxfilter``, ``preproc``, ``coreg``, ``source_recon``,
``parcellation`` (each run per session) and ``group`` (run on the sessions
together). ``meta`` holds the ``event_codes`` and version checks.

The older form, one key per section, still works: it is the list with those
sections in this standard order.
"""

from __future__ import annotations

import logging
import operator
import re
from dataclasses import dataclass, field
from importlib.metadata import version

import yaml
from packaging.version import Version

from osl_ephys.pipeline import registry

logger = logging.getLogger(__name__)

SECTION_ORDER = list(registry.SECTIONS)

# Folders of the output directory, which no stage may be named after
_RESERVED = ("logs", "qc", "provenance", "session")
_MISSING = ("error", "skip")
# What a stage of the list form can have besides its section
_STAGE_OPTIONS = ("steps", "name", "input", "by", "missing", "save")


@dataclass
class Stage:
    """One visit to a section of the config.

    Parameters
    ----------
    section : str
        The section whose steps the stage runs.
    steps : list of (str, dict)
        The steps, as ``(name, options)``.
    name : str
        The stage's name: unique in the config, and used for its outputs,
        logs, QC and records. Letters and digits only; by default the
        section's name the first time the section appears, then
        ``<section>2``, ``<section>3``, ...
    input : str, optional
        The name of an earlier stage whose outputs the stage reads; by
        default it reads the latest data of each session.
    by : list of str, optional
        Group stages only: the columns of the sessions that split them into
        units, e.g. ``[subject]``; the steps run once per unit. By default
        once, on all sessions.
    missing : {'error', 'skip'}
        Group stages only: what to do when a session failed in an earlier
        stage, or lacks the file the stage reads. ``error`` (the default):
        the stage does not run; without ``by`` this stops the whole run,
        with ``by`` only that unit is skipped and the other units still run.
        ``skip``: the stage runs on the sessions that are there, and the log
        names the ones left out.
    save : list of str, optional
        What the stage writes (``raw``, ``epochs``, ``glm``, ...). By
        default, what it made or changed, and not what it only read: e.g. a
        stage that epochs the data and fits a GLM writes the GLM, but not
        the data or the epochs again.
    """

    section: str
    steps: list
    name: str | None = None
    input: str | None = None
    by: list | None = None
    missing: str = "error"
    save: list | None = None
    # Whether the config gave the name, rather than the default
    named: bool = field(default=False, compare=False, repr=False)

    @property
    def level(self) -> str:
        """``session`` for the per-session sections, ``group`` for group."""
        return "group" if self.section == "group" else "session"

    def to_config(self) -> dict:
        """The stage as an item of the list form."""
        steps = [{name: options} for name, options in self.steps]
        options = {
            key: value
            for key, value in (
                ("name", self.name if self.name != self.section else None),
                ("input", self.input),
                ("by", self.by),
                ("missing", self.missing if self.missing != "error" else None),
                ("save", self.save),
            )
            if value is not None
        }
        return {self.section: {**options, "steps": steps} if options else steps}


def load_config(config, require_event_codes=True) -> dict:
    """Read a config and check it.

    Parameters
    ----------
    config : str, list or dict
        A YAML file, a YAML string, or the config itself.
    require_event_codes : bool, optional
        Raise an error if a step finds events but ``meta`` has no
        ``event_codes``. :func:`~osl_ephys.pipeline.run_batch` checks this
        later, after taking the codes of a BIDS dataset's ``events.tsv``
        files when the config gives none (see :func:`check_event_codes`).

    Returns
    -------
    config : dict
        ``meta`` (a dict) and ``stages``: a list of :class:`Stage` in the
        order they run, each with a name.

    Notes
    -----
    A config is a list of stages. Each stage says which section's steps it
    runs, and lists them. ``meta`` can go anywhere in the list::

        - meta: {event_codes: {famous: 5, unfamiliar: 13}}
        - preproc:
            - filter: {l_freq: 1, h_freq: 45}
        - parcellation:
            - parcellate: {parcellation_file: Glasser52.nii.gz}
        - group:
            - sign_flip: {}
        - preproc:                     # a section can come back
            name: stats                # optional; else preproc2
            steps:
              - epochs: {tmin: -0.2, tmax: 0.3}
              - glm_fit: {method: epochs}

    A stage is a list of steps, or a dict with ``steps`` and any of the
    options ``name``, ``input``, ``by``, ``missing`` and ``save`` (see
    :class:`Stage`).

    The older form, with one key per section, still works. It means the
    same as the list with those sections in the standard order (maxfilter,
    preproc, coreg, source_recon, parcellation, group), whatever order they
    are written in::

        preproc: [...]               - preproc: [...]
        group: [...]          is     - group: [...]
    """
    if isinstance(config, dict) and "stages" in config:
        return config  # already loaded
    config = _read(config)
    if isinstance(config, dict):
        config = _from_mapping(config)
    meta, stages = _parse_list(config)
    if not any(stage.steps for stage in stages):
        raise KeyError(f"The config has no steps; sections are {SECTION_ORDER}.")
    _name_stages(stages)
    config = {"meta": meta, "stages": stages}
    if require_event_codes:
        check_event_codes(config)
    return config


def check_event_codes(config) -> None:
    """Raise an error if a step finds events but ``meta`` has no
    ``event_codes`` (a loaded config)."""
    if config["meta"]["event_codes"] is None and any(
        name == "find_events" for stage in config["stages"] for name, _ in stage.steps
    ):
        raise KeyError("event_codes must be given in meta if we are finding events.")


def _read(config):
    """A config from a YAML file or string, or as it was given."""
    if not isinstance(config, (str, dict, list)):
        raise TypeError(f"config must be a str, list or dict, got {type(config)}.")
    if isinstance(config, str):
        try:
            with open(config, "r") as f:
                config = yaml.load(f, Loader=yaml.FullLoader)
        except (UnicodeDecodeError, FileNotFoundError, OSError):
            config = yaml.load(config, Loader=yaml.FullLoader)
    if not isinstance(config, (dict, list)):
        raise TypeError(
            f"A config is a list of stages or a dict of sections, got {config!r}."
        )
    return config


def _from_mapping(config):
    """Turn the older form into the list form.

    ``{group: B, preproc: A}`` becomes ``[{preproc: A}, {group: B}]``: one
    item per section, in the standard order, with ``meta`` first.
    """
    unknown = [key for key in config if key not in (*SECTION_ORDER, "meta")]
    if unknown:
        raise KeyError(
            f"Unknown config section(s) {unknown}; sections are {SECTION_ORDER}."
        )
    items = [{"meta": config["meta"]}] if config.get("meta") else []
    return items + [
        {section: config[section]}
        for section in SECTION_ORDER
        if config.get(section) not in (None, "None", "null")
    ]


def _parse_list(items):
    """Read the list form: collect ``meta``, and make a :class:`Stage` of
    every other item.

    An item is ``{section: [steps]}``, or ``{section: {steps: [...],
    name: ..., input: ..., by: ..., missing: ..., save: ...}}``.
    """
    meta, stages = {}, []
    for item in items:
        if not isinstance(item, dict) or len(item) != 1:
            raise ValueError(
                f"Each item of the config must be a dict with one key, got {item!r}."
            )
        ((key, value),) = item.items()
        if key == "meta":
            meta.update(value or {})
            continue
        if key not in SECTION_ORDER:
            raise KeyError(
                f"Unknown config section '{key}'; sections are {SECTION_ORDER}."
            )
        options = dict(value) if isinstance(value, dict) else {"steps": value}
        unknown = set(options) - set(_STAGE_OPTIONS)
        if unknown:
            raise KeyError(
                f"Unknown option(s) {sorted(unknown)} of a '{key}' stage; a stage has "
                "steps, name, input, by, missing and save."
            )
        stage = Stage(
            section=key,
            steps=[_normalize_step(key, s) for s in _as_list(options.get("steps"))],
            name=options.get("name"),
            named=options.get("name") is not None,
            input=options.get("input"),
            by=_as_list(options.get("by")) or None,
            missing=options.get("missing", "error"),
            save=_as_list(options.get("save")) or None,
        )
        if stage.level == "session" and (stage.by or "missing" in options):
            raise ValueError(
                f"'by' and 'missing' are options of group stages; a '{key}' stage "
                "runs on each session."
            )
        if stage.missing not in _MISSING:
            raise ValueError(
                f"missing must be one of {_MISSING}, got {stage.missing!r}."
            )
        stages.append(stage)
    meta.setdefault("event_codes", None)
    meta.setdefault("versions", None)
    return meta, stages


def _as_list(value):
    """None, one value or a list, as a list."""
    if value in (None, "None", "null"):
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _name_stages(stages):
    """Name the stages that have no ``name``, and check the names.

    An unnamed stage is named after its section the first time the section
    appears, so a config without repeats writes the files it always did,
    and ``<section>2``, ``<section>3``, ... after that. Names are unique,
    letters and digits only (so that they can be BIDS labels; the built-in
    section names keep their underscore), and not a folder of the output
    directory.
    """
    given = [stage.name for stage in stages if stage.name is not None]
    for name in given:
        if not re.fullmatch(r"[A-Za-z0-9]+", str(name)):
            raise ValueError(f"Stage name '{name}' must be letters and digits only.")
    taken = list(given)
    for stage in stages:
        if stage.name is None:
            stage.name, n = stage.section, 1
            while stage.name in taken:
                n += 1
                stage.name = f"{stage.section}{n}"
            taken.append(stage.name)
    duplicates = sorted({name for name in taken if taken.count(name) > 1})
    if duplicates:
        raise ValueError(f"Stage names must be unique; repeated: {duplicates}.")
    reserved = [name for name in taken if name in _RESERVED]
    if reserved:
        raise ValueError(
            f"Stage name(s) {reserved} are folders of the output directory."
        )


def check_inputs(stages, earlier=()) -> None:
    """Check that the stage each stage reads (``input``) runs before it.

    Parameters
    ----------
    stages : list of Stage
        The stages, in the order they run.
    earlier : iterable of str, optional
        Names of the stages of earlier runs in the output directory, which a
        stage can read too.
    """
    names = set(earlier)
    for stage in stages:
        if stage.input is not None and stage.input not in names:
            raise ValueError(
                f"Stage '{stage.name}' reads '{stage.input}', which is not a stage "
                "before it in this config or in an earlier run in the output "
                "directory."
            )
        names.add(stage.name)


# Options renamed in version 3 (to American spelling): the old names still work
RENAMED_OPTIONS = {"orthogonalisation": "orthogonalization"}


def renamed_options(name: str, options: dict) -> dict:
    """A step's options with the old names of renamed options replaced (with
    a warning)."""
    import warnings

    options = dict(options)
    for old, new in RENAMED_OPTIONS.items():
        if old in options:
            warnings.warn(
                f"The option {old} of step '{name}' was renamed {new}.",
                FutureWarning,
                stacklevel=3,
            )
            options.setdefault(new, options.pop(old))
            options.pop(old, None)
    return options


def _normalize_step(section: str, step) -> tuple[str, dict]:
    """A step as ``(name, options)`` with the options a dict."""
    if isinstance(step, str):
        return step, {}
    if not isinstance(step, dict) or len(step) != 1:
        raise ValueError(
            f"Step '{step}' in section '{section}' must be a dict with a single key."
        )
    ((name, kwargs),) = step.items()
    if kwargs in (None, "None", "null"):
        kwargs = {}
    if not isinstance(kwargs, dict):
        raise ValueError(
            f"The options of step '{name}' must be a dict, got {type(kwargs)}."
        )
    return name, renamed_options(name, kwargs)


def stages(config: dict, section: str | None = None) -> list[Stage]:
    """The stages of a loaded config, or those of one section, in the order
    they run."""
    return [s for s in config["stages"] if section is None or s.section == section]


def to_config(config: dict) -> list:
    """A loaded config in the list form, e.g. to write it out or record it."""
    meta = {k: v for k, v in config["meta"].items() if v not in (None, "None")}
    return ([{"meta": meta}] if meta else []) + [
        s.to_config() for s in config["stages"]
    ]


def validate(
    config: dict, extra_funcs: list | None = None, columns: set | None = None
) -> None:
    """Check that every step exists and the sessions have what the stages
    need.

    Parameters
    ----------
    config : dict
        A loaded config.
    extra_funcs : list of callable, optional
        Custom functions passed by the user.
    columns : set of str, optional
        Columns of the sessions; given, the ``by`` columns of the group
        stages must be among them.

    Raises
    ------
    LookupError
        For a step nothing provides, or a ``by`` column the sessions lack.
    """
    for stage in config["stages"]:
        for name, kwargs in stage.steps:
            target = (
                kwargs.get("target", "raw") if stage.section == "preproc" else "raw"
            )
            registry.find_function(name, stage.section, extra_funcs, target=target)
        if columns is not None and stage.by:
            absent = [c for c in stage.by if c not in columns]
            if absent:
                raise LookupError(
                    f"Stage '{stage.name}' groups the sessions by {absent}, which "
                    "they do not have."
                )


def _parse_condition(cond):
    """Parse strings defining conditional statements.

    Borrowed from EMD package
    """
    name = re.split(r"[=<>!]", cond)[0]
    comp = cond[len(name) :]

    if comp[:2] == "==":
        func = operator.eq
    elif comp[:2] == "!=":
        func = operator.ne
    elif comp[:2] == "<=":
        func = operator.le
    elif comp[:2] == ">=":
        func = operator.ge
    elif comp[0] == "<":
        func = operator.lt
    elif comp[0] == ">":
        func = operator.gt
    else:
        print("Comparator not recognized!")

    val = comp.lstrip("!=<>")

    return (name, func, str(val))


def check_version(test_statement, mode="warn"):
    """Check whether the version of a package meets a specified condition.

    Parameters
    ----------
    test_statement : str
        Package version comparison string in the standard format expected by python installs.
        eg 'osl-ephys<1.0.0' or 'osl-ephys==0.6.dev0'
    mode : {'warn', 'assert'}
        Flag indicating whether to warn the user or raise an error if the comparison fails

    """
    test_module, comparator, target_version = _parse_condition(test_statement)

    test_version = Version(version(test_module))
    target_version = Version(target_version)

    if comparator(test_version, target_version) is False:
        msg = "Package '{}' version ({}) fails specified requirement ({})"
        msg = msg.format(test_module, test_version, test_statement)

        if mode == "warn":
            logger.warning(msg)
        elif mode == "assert":
            logger.warning(msg)
            raise AssertionError(msg)


def check_versions(config: dict) -> None:
    """Apply the ``version_assert`` and ``version_warn`` checks of ``meta``."""
    meta = config.get("meta", {})
    for spec in meta.get("version_assert") or []:
        check_version(spec, mode="assert")
    for spec in meta.get("version_warn") or []:
        check_version(spec, mode="warn")
