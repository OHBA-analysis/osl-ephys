Getting Started
===============

This page is a quick introduction to osl-ephys. For installation instructions, see :doc:`Install <install>`.

Overview
--------

osl-ephys takes electrophysiological recordings (MEG, EEG and OPM) from the raw file to parcellated source-space time courses, the input of `osl-dynamics <https://osl-dynamics.readthedocs.io>`_ and of most group analyses. It builds on `MNE-Python <https://mne.tools>`_ and adds:

- **One config for the whole pipeline.** A YAML config names the steps of each stage: ``maxfilter``, ``preproc``, ``coreg``, ``source_recon``, ``parcellation`` and ``group``. :func:`~osl_ephys.pipeline.run_batch` runs it over a set of sessions in parallel, :func:`~osl_ephys.pipeline.run_chain` on one session.
- **Preprocessing**: filtering, bad segment and bad channel detection, ICA artifact rejection (automatic, or reviewed in a GUI or the browser), epoching, and MaxFilter for Elekta/MEGIN data.
- **Coregistration and source reconstruction** with RHINO: head surfaces from a structural MRI (or the MNI152 template), coregistration to the head shape, forward modeling, LCMV beamforming and minimum norm; or the surface-based route on FreeSurfer surfaces.
- **Parcellation** with spatial leakage correction and sign flipping across sessions.
- **Statistics**: GLM-Spectrum and GLM-Epochs with permutation testing, at the sensor or parcel level, per session and across the group.
- **Quality control**: one report for the run, with a sortable table of the sessions and the plots of every stage, and a record of what made every file.

A Typical Workflow
------------------

1. **List the sessions**: one row per recording, with an ``id``, its ``raw_file`` and, for source reconstruction, its ``smri_file``; a ``subject`` column groups a subject's sessions. A list of dicts, a CSV file or a BIDS dataset folder all work (see :doc:`pipeline`).
2. **Write the config**: the steps of each stage and their options. An unknown step or option is an error before the run starts.
3. **Run it**: ``run_batch(config, sessions, outdir, n_workers=...)``, or ``osl-ephys run`` from the command line. Each session gets a log; a session that fails does not stop the others.
4. **Check the report**: ``outdir/qc/report.html`` flags the sessions that need a look.
5. **Go on** from the parcel time courses in ``outdir/parcellation/``, with the ``group`` stage, osl-dynamics, or your own analysis. A later config into the same output directory picks up where the earlier one stopped.

Quick Example
-------------

Preprocessing, coregistration, source reconstruction and parcellation of two sessions, in parallel:

.. code-block:: python

   from osl_ephys.pipeline import run_batch

   config = """
   preproc:
     - filter: {l_freq: 1, h_freq: 45}
     - resample: {sfreq: 250}
     - bad_segments: {picks: mag}
     - bad_channels: {picks: mag}
     - ica_label: {picks: mag}
   coreg:
     - extract_surfaces: {include_nose: false}
     - extract_fiducials_and_headshape: {}
     - coregister: {use_nose: false}
   source_recon:
     - forward_model: {model: Single Layer}
     - beamform: {chantypes: mag, rank: {mag: 60}}
   parcellation:
     - parcellate: {parcellation_file: atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz}
   group:
     - sign_flip: {}
   """

   sessions = [
       {"id": "sub-01", "subject": "sub-01", "raw_file": "raw/sub-01.fif", "smri_file": "smri/sub-01.nii.gz"},
       {"id": "sub-02", "subject": "sub-02", "raw_file": "raw/sub-02.fif", "smri_file": "smri/sub-02.nii.gz"},
   ]

   if __name__ == "__main__":
       run_batch(config, sessions, "derivatives", n_workers=2)

The same run from the command line, with the sessions in a CSV file::

   osl-ephys run config.yml sessions.csv derivatives --n-workers 2

The preprocessed data is written to ``derivatives/preproc/<id>/``, the parcel time courses to ``derivatives/parcellation/<id>/``, the logs to ``derivatives/logs/`` and the report to ``derivatives/qc/report.html``.

One session at a time, in a notebook, keeping the results in memory:

.. code-block:: python

   from osl_ephys.pipeline import run_chain

   dataset = run_chain(config, sessions[0])
   dataset["raw"]  # the preprocessed data

Custom steps are functions ``my_step(dataset, userargs)`` passed in ``extra_funcs``, and are named in the config like any other step.

What Next?
----------

- :doc:`How the pipeline works <pipeline>`: the sessions, the config and its stages (including running a stage more than once), what each stage reads, where everything is written, and the report.
- :doc:`Tutorials <tutorials>`: preprocessing, source reconstruction and statistics on real data, step by step.
- :doc:`FAQ <faq>`: which options to use, and what to do when something goes wrong.
- :doc:`API reference <autoapi/osl_ephys/index>`: every module, class and function.
- Used version 2? :doc:`coming_from_v2` lists what changed and where things went.
