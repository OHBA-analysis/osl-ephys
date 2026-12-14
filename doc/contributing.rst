How to contribute
=================

Bug reports go in a `GitHub issue
<https://github.com/OHBA-analysis/osl-ephys/issues>`_, and code and
documentation in a pull request; `CONTRIBUTING.md
<https://github.com/OHBA-analysis/osl-ephys/blob/main/CONTRIBUTING.md>`_
explains how, and how to set up a development installation, run the tests
and build this documentation.

Conventions
-----------

- **American English** in everything: code, names of functions, steps and
  options, file names, messages, comments and documentation (``color``,
  ``center``, ``artifact``, ``labeled``, ``normalize``,
  ``orthogonalization``). `codespell
  <https://github.com/codespell-project/codespell>`_ checks this on every
  pull request. The only exceptions are names (the Oxford Centre for Human
  Brain Activity) and spellings that other software defines (e.g. FSL's
  ``nearestneighbour``, SPM's ``artefact`` event type).
- **Renaming something users call**: the old name keeps working, with a
  warning, so that scripts and configs written for an earlier version still
  run. Version 3 renamed the British spellings of version 2 this way, e.g.
  the config option ``orthogonalisation`` (now ``orthogonalization``) and
  ``detect_artefacts`` (now ``detect_artifacts``).
- **Docstrings** in the NumPy style, saying what something is or does in
  plain words.
- **Config steps** are functions ``step(dataset, userargs)`` registered
  with ``@step("<section>")`` (:mod:`osl_ephys.pipeline.registry`); their
  options are keyword arguments in lower case with underscores, and an
  unknown option is an error.
- **Output files** are named by the layout
  (:mod:`osl_ephys.pipeline.layout`), never by hand in a step, so that both
  layouts (stage folders and BIDS) work.
- **Plots for the report** are saved as WebP, with their titles and legends
  above the plot; what each plot shows and what to look for are written in
  ``osl_ephys/report/content.py``.
- **Tests** for every new feature or fixed bug, with pytest.
