:orphan:

Coming from osl-ephys 2
=======================

osl-ephys 3 runs the whole analysis, from MaxFilter to group statistics,
from one config, with one runner, and writes every result to one output
directory with a record of how it was made. Scripts written for version 2
do not run unchanged: the entry points, module paths and some step names
have changed, and the old ones are not kept as aliases. This page answers
the questions you are likely to have when moving a version 2 analysis to
version 3, and points to what is new.

For how the pipeline works in full, see :doc:`pipeline`.

.. contents::
   :local:
   :depth: 2

Running an analysis
-------------------

Where did ``run_proc_batch`` and ``run_src_batch`` go?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

They are replaced by one function for everything:
:func:`osl_ephys.pipeline.run_batch` (a set of sessions, in parallel) and
:func:`osl_ephys.pipeline.run_chain` (one session).

.. code-block:: python

   # osl-ephys 2
   from osl_ephys import preprocessing, source_recon
   preprocessing.run_proc_batch(config, files, subjects=ids, outdir=outdir, dask_client=True)
   source_recon.run_src_batch(src_config, outdir, subjects=ids, smri_files=smri_files)

   # osl-ephys 3
   from osl_ephys.pipeline import run_batch
   run_batch(config, sessions, outdir, n_workers=8)

``n_workers`` replaces the dask client (dask is no longer used). There is
no ``gen_report`` argument: the QC report is always made (``qc_dir=False``
turns it off).

How do I tell it which files to use?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Instead of separate lists of files and subject names, you give a list of
**sessions**: one dict (or CSV row) per recording, with an ``id`` and its
files.

.. code-block:: python

   sessions = [
       {"id": "sub-01_run-01", "subject": "sub-01",
        "raw_file": "raw/sub-01_run-01.fif", "smri_file": "smri/sub-01.nii.gz"},
       ...
   ]

``subject`` groups a subject's sessions (they share the surfaces of the
subject's MRI, and group stages can work per subject). Any other column
(age, group, ...) is a covariate for the GLM steps. A list of file names,
a CSV file, or a BIDS dataset folder also work. :class:`osl_ephys.io.Study`
still finds files by a pattern, to build the list. See
"The sessions" in :doc:`pipeline`.

How do I convert my config?
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``preproc`` section is mostly unchanged. The version 2
``source_recon`` section is split into three sections, and there are two
new ones:

- ``maxfilter``: MaxFilter, before preprocessing;
- ``coreg``: the surfaces of the MRI, the fiducials and head shape points,
  and the coregistration;
- ``source_recon``: the forward model and the beamformer (or minimum norm);
- ``parcellation``: the parcel time courses;
- ``group``: steps over all the sessions together, such as sign flipping
  and group GLMs.

.. code-block:: yaml

   preproc:
     - filter: {l_freq: 1, h_freq: 45}
     - bad_segments: {picks: mag}
   coreg:
     - extract_surfaces: {include_nose: false}
     - extract_fiducials_and_headshape: {}
     - coregister: {use_nose: false}
   source_recon:
     - forward_model: {model: Single Layer}
     - beamform: {chantypes: [mag, grad], rank: {meg: 60}}
   parcellation:
     - parcellate: {parcellation_file: atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz,
                    orthogonalization: symmetric}
   group:
     - sign_flip: {}

Some steps and options have new names:

===================================  =====================================
osl-ephys 2                          osl-ephys 3
===================================  =====================================
``compute_surfaces``                 ``extract_surfaces``
``extract_polhemus_from_info``,      ``extract_fiducials_and_headshape``
``extract_fiducials_from_fif``
``extract_polhemus_from_pos``        ``extract_fiducials_and_headshape_from_pos``
``extract_polhemus_from_elc``        ``extract_fiducials_and_headshape_from_elc``
``beamform``: ``freq_range``         ``beamform``: ``frequency_range``
``fix_sign_ambiguity``               ``sign_flip`` in ``group`` (it picks the
                                     template itself); ``fix_sign_ambiguity``
                                     still flips to a template you name
``allow_smri_scaling``               ``allow_mri_scaling``
``gridstep`` (surface source space)  ``spacing``
``apply_ica`` (manual ICA review)    ``apply_manual_ica``; MNE-Python's apply is
                                     ``apply_ica``
===================================  =====================================

An option a step does not know is an error, so a misspelt or outdated
option is caught before the run starts.
``osl_ephys.pipeline.registry.registered()`` lists every step by section.

Why are some names spelled differently?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

osl-ephys now uses American English throughout, as osl-dynamics, MNE-Python
and most scientific Python packages do. The old names still work, with a
warning:

==========================================  ==========================================
osl-ephys 2                                 osl-ephys 3
==========================================  ==========================================
``orthogonalisation`` (config option)       ``orthogonalization``
``detect_artefacts``                        ``detect_artifacts``
``plot_digitisation``                       ``plot_digitization``
``plot_artefact_scan``                      ``plot_artifact_scan``
``local_orthogonalise``                     ``local_orthogonalize``
``glm_spectrum(standardise_data=...)``      ``glm_spectrum(standardize_data=...)``
``simulate_data(num_realisations=...)``     ``simulate_data(num_realizations=...)``
``SPMMEEG.mark_artefacts_as_bad``           ``SPMMEEG.mark_artifacts_as_bad``
==========================================  ==========================================

The QC report's plot of the digitized points is ``digitization.webp``; the
report still shows the ``digitisation.webp`` of a run made before.

Can I run the same section twice, e.g. preprocessing and then a GLM?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Yes. In version 2 this needed separate scripts and output folders. In
version 3 a config can be a list of **stages**, run in order, and a stage
can have a name:

.. code-block:: yaml

   - preproc:
     - filter: {l_freq: 1, h_freq: 45}
   - parcellation:
     - parcellate: {parcellation_file: atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz}
   - preproc:
       name: stats
       steps:
         - epochs: {tmin: -0.2, tmax: 0.5}
         - glm_fit: {method: epochs}

Each stage reads what the stages before it wrote (here, the ``stats``
stage reads the parcel time courses). See
"Running a section more than once: stages" in :doc:`pipeline`.

Do I have to run everything again when I change one stage?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

No. ``run_batch`` skips the stages a session has already done (its outputs
exist), so you can run a pipeline in parts, in separate scripts, into the
same output directory: a later config with only a group stage finds the
sessions' results from the earlier runs. Pass ``overwrite=True`` to redo
the stages in the config. See
"Running a pipeline in parts" in :doc:`pipeline`.

What happened to ``osl_preproc`` and the other commands?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

They are subcommands of one ``osl-ephys`` command:

=========================================  =============================================
osl-ephys 2                                osl-ephys 3
=========================================  =============================================
``osl_preproc config.yml files.txt``       ``osl-ephys run config.yml sessions.csv outdir``
``osl_maxfilter files.txt outdir --tsss``  ``osl-ephys maxfilter files.txt outdir --tsss``
``osl_ica_label all outdir sub-01``        ``osl-ephys ica review outdir sub-01 --reject all``
``osl_ica_apply outdir``                   ``osl-ephys ica apply outdir``
``osl-ica-review 8000``                    ``osl-ephys ica review outdir --browser``
``osl_func module.function args``          ``osl-ephys func module.function args``
=========================================  =============================================

``osl-ephys check`` checks the installation, and ``osl-ephys
download-data`` downloads the data files for use offline.

Can I still use custom functions?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Yes, as before: ``function(dataset, userargs)`` passed in ``extra_funcs``.
The dataset now also has ``dataset["session"]`` (the session's row) and
``dataset["paths"]`` (where the stage reads and writes), so a function
does not need to work out file names. Custom functions in the
source-reconstruction sections take the dataset too, rather than
``(outdir, subject, ...)``; ``Session.from_dataset(dataset)`` gives the
session's files.

Where are my results?
---------------------

Where does everything go now?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In one output directory, with a folder per stage and a folder per session
in each:

::

   outdir/
     preproc/<id>/<id>_preproc-raw.fif     with _ica.fif, _events.npy, ...
     coreg/surfaces/<subject>/             the surfaces of the subject's MRI
     coreg/<id>/                           the coregistration
     source_recon/<id>/                    the forward model and the filters
     parcellation/<id>/<id>_atlas-Glasser52_desc-lcmvOrth_parc-raw.fif
     parcellation/<id>/<id>_atlas-Glasser52_desc-lcmvOrthSflip_parc-raw.fif
     stats/<id>/<id>_glm.pkl               a stage named stats
     group/                                group stages
     logs/<stage>/<id>.log                 the logs
     provenance/<id>.json                  what each stage did and wrote
     pipeline.json                         the stages and their configs
     qc/report.html                        the QC report

In version 2 the preprocessed file was ``outdir/<id>/<id>_preproc-raw.fif``
and the parcellated one ``outdir/<id>/parc/parc-raw.fif``. The parcel
files now say how they were made in their names (the atlas, the source
estimator, orthogonalization, sign flipping). A BIDS derivatives layout
is also available (``layout="bids"``). See
"The output directory" in :doc:`pipeline`.

Can I use the preprocessed data of a version 2 analysis?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Yes. Give each session its file in a ``preproc_file`` column (or pass
``preproc_dir``, the folder of the version 2 output), and start the
config at ``coreg``: the stages read that file instead of preprocessing
again.

How do I know how a file was made?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every data file records, in its description, the config of each stage
that made it (with the osl-ephys version and the date), and
``provenance/<id>.json`` lists what each stage did for a session and the
files it wrote. ``osl_ephys.pipeline.provenance.get_pipeline(raw.info)``
puts the records of a file back together as a config.

Where is the report?
~~~~~~~~~~~~~~~~~~~~

The subject and summary report pages are replaced by one page per run,
``qc/report.html``: a table with a row per session (bad segments and
channels, ICA components removed, coregistration error, ...) that can be
sorted and filtered, next to the plots of the selected session, with a tab
per stage. The table flags sessions that need a look. Custom figures put
in ``dataset["fig"]`` get their own tab.

What has changed in the analysis
--------------------------------

Will I get the same results as with version 2?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Close, but not identical. The steps that changed the most:

- **Source reconstruction** is shared with osl-dynamics and uses MNE-Python
  functions where version 2 had modified copies of them; the rank of the
  data is checked (a rank above it is an error).
- **Sign flipping** uses `osl-signflip <https://pypi.org/project/osl-signflip>`_,
  with a semidefinite relaxation (``method: sdp``) by default instead of
  version 2's random search (``method: random``), and the template is
  picked automatically. See "Which sign flipping method should I use?" in :doc:`faq`.
- **Parcel time courses** have channels named ``parcel_<i>`` and record
  their atlas, so the GLM and plotting functions know them; epochs of
  parcel data are baseline-corrected (MNE-Python skips the ``misc`` channels
  otherwise).

What should I do about the ICA?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

FastICA, the default, does not always converge, and its components then
differ from run to run. For results that can be reproduced (and for a
list of components labeled by hand that stays valid), fit with Picard
and a fixed seed:

.. code-block:: yaml

   - ica_raw: {picks: meg, n_components: 40, method: picard, random_state: 42}

Components can be labeled automatically (``ica_autoreject``, or
``ica_label`` with mne-icalabel), or by hand: in a GUI (``osl-ephys ica
review outdir``) or in the browser (the ``manual_ica`` step, then
``osl-ephys ica review outdir --browser`` and ``osl-ephys ica apply
outdir``).

Are the parcellation files the same?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The same atlases, with new names of the form
``atlas-<Name>_nparc-<N>_space-MNI_res-<r>x<r>x<r>.nii.gz``. They are
downloaded from `osl-files <https://github.com/OHBA-analysis/osl-files>`_
when first used.

=================================================================  =====================================================
osl-ephys 2                                                        osl-ephys 3
=================================================================  =====================================================
``Glasser52_binary_space-MNI152NLin6_res-8x8x8.nii.gz``            ``atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz``
``Glasser50_space-MNI152NLin6_res-8x8x8.nii.gz``                   ``atlas-Glasser_nparc-50_space-MNI_res-8x8x8.nii.gz``
``dk_cortical.nii.gz``                                             ``atlas-DK_nparc-68_space-MNI_res-8x8x8.nii.gz``
``fMRI_parcellation_ds8mm.nii.gz``                                 ``atlas-Giles_nparc-38_space-MNI_res-8x8x8.nii.gz``
``fmri_d100_parcellation_with_PCC_tighterMay15_v2_8mm.nii.gz``     ``atlas-Giles_nparc-39_space-MNI_res-8x8x8.nii.gz``
``aal_cortical_merged_8mm_stacked.nii.gz``                         ``atlas-AAL_nparc-78_space-MNI_res-8x8x8.nii.gz``
``Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm_4d_ds8``   ``atlas-Schaefer_nparc-100_space-MNI_res-8x8x8.nii.gz``
``HarvOxf-sub-Schaefer100-combined-2mm_4d_ds8.nii.gz``             ``atlas-SchaeferHarvOxf_nparc-114_space-MNI_res-8x8x8.nii.gz``
other files, e.g. ``dk_full.nii.gz``                               ``legacy/<the same name>``
=================================================================  =====================================================

Which modules moved?
~~~~~~~~~~~~~~~~~~~~

=========================================  =====================================
osl-ephys 2                                osl-ephys 3
=========================================  =====================================
``osl_ephys.preprocessing``                ``osl_ephys.preproc``
``osl_ephys.source_recon.rhino``           ``osl_ephys.rhino``
``osl_ephys.source_recon.parcellation``    ``osl_ephys.parcellation``
``osl_ephys.source_recon.sign_flipping``   ``osl_ephys.group.sign_flipping``
``osl_ephys.utils.spmio``, ``utils.opm``,  ``osl_ephys.io``
``utils.study``
``osl_ephys.report``                       ``osl_ephys.report`` (one page) and
                                           ``osl_ephys.preproc.qc``
=========================================  =====================================

What is new
-----------

What can version 3 do that version 2 could not?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **One config for the whole analysis**, with stages that can repeat
  (e.g. a first-level GLM after the parcellation) and group stages
  (``group``), per unit with ``by`` (e.g. ``by: subject``).
- **Covariates** as session columns, for the GLM steps
  (:func:`~osl_ephys.pipeline.add_covariates` adds them from a table).
- **BIDS**: read a BIDS dataset directly (``run_batch(config, "ds000117",
  outdir)``), and write a BIDS derivatives dataset (``layout="bids"``),
  with the optional ``mne-bids`` (``pip install osl-ephys[bids]``).
- **MaxFilter in the config** (the ``maxfilter`` section), with MEGIN's
  MaxFilter or, without a license, MNE-Python's (``program: mne``). See
  "MaxFilter: licensed or MNE-Python" in :doc:`pipeline`.
- **Simultaneous EEG-fMRI** preprocessing (the SEMP steps) and a browser
  review of ICA components.
- **OPM-MEG**: AMM interference rejection (``amm``).
- **Records** of what made every file, and a QC report for the whole run.
