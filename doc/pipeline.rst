How the pipeline works
======================

A run of the pipeline needs three things:

- the **sessions**: which recordings to process, and the files and
  information that belong to each;
- the **config**: which steps to run on them, in which order;
- the **output directory**: where everything is written.

:func:`~osl_ephys.pipeline.run_batch` puts them together:

.. code-block:: python

   from osl_ephys.pipeline import run_batch

   run_batch(config, sessions, "derivatives", n_workers=4)

This page explains each of the three, and how they fit together.


The sessions
------------

A session is one recording. The sessions are a list of dicts, or a CSV file
with one row per session:

.. code-block:: python

   sessions = [
       {"id": "sub-01_run-01", "subject": "sub-01", "raw_file": "raw/sub-01_run-01.fif", "smri_file": "smri/sub-01.nii.gz"},
       {"id": "sub-01_run-02", "subject": "sub-01", "raw_file": "raw/sub-01_run-02.fif", "smri_file": "smri/sub-01.nii.gz"},
       {"id": "sub-02_run-01", "subject": "sub-02", "raw_file": "raw/sub-02_run-01.fif", "smri_file": "smri/sub-02.nii.gz"},
   ]

``id``
    The session's name. It must be unique; output files and log files are
    named after it.
``subject``
    The participant. Sessions of the same subject share the surfaces
    extracted from the subject's structural MRI, and group stages can work
    per subject (see `Group stages`_).
``raw_file``
    The recording.
``smri_file``
    The structural MRI, for source reconstruction. Without one, the MNI152
    template brain is used (see :ref:`no-structural-mri`). A subject can
    have several, e.g. one per visit in a longitudinal study: the surfaces
    are made once per MRI, and the sessions that have the same ``smri_file``
    share them.
``mri_id`` (optional)
    The name of a session's MRI, for its surfaces folder. By default it is
    the subject; for a subject with several MRIs it is
    ``<subject>_ses-<visit>`` when each MRI belongs to one ``visit``, else
    ``<subject>_<MRI file name>``.
``head_model_id`` (optional)
    Sessions with the same value share one coregistration and forward
    model, e.g. when every session of a subject uses the same template
    head shape. By default each session has its own. Sessions that share a
    head model must have the same MRI.

Any other column is information about the session, e.g. age, group or
condition. The GLM steps use these columns as covariates.
:func:`~osl_ephys.pipeline.add_covariates` adds the columns of a table
(e.g. a spreadsheet with one row per subject) to the sessions.

Sessions from a BIDS dataset
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The sessions of a `BIDS <https://bids.neuroimaging.io>`_ dataset do not
have to be written by hand. :func:`~osl_ephys.pipeline.load_bids` makes a
session of each recording:

.. code-block:: python

   from osl_ephys.pipeline import load_bids, run_batch

   sessions = load_bids("ds000117", tasks="facerecognition")
   run_batch(config, sessions, "derivatives", n_workers=4)

Or give the dataset's folder as the sessions, for all its MEG recordings:
``run_batch(config, "ds000117", "derivatives")``.

This needs `mne-bids <https://mne.tools/mne-bids>`_, which osl-ephys does
not install by default: ``pip install "osl-ephys[bids]"`` (or ``conda
install -c conda-forge mne-bids``). Nothing else in osl-ephys needs it.

Each session gets:

- ``id``: the recording's BIDS name without its suffix, e.g.
  ``sub-01_ses-meg_task-facerecognition_run-01``;
- ``subject`` (``sub-01``), and the parts of the BIDS name it has:
  ``visit``, ``task``, ``acquisition`` and ``run``;
- ``raw_file``, and ``smri_file``: the subject's T1-weighted MRI, from the
  same visit if it has one, else from another visit of the subject;
- the subject's columns of ``participants.tsv`` (e.g. ``age``), which are
  covariates like any other column.

``visit`` is what BIDS calls a session (``ses-``): a visit to the lab, with
its own folder in the dataset. osl-ephys calls a recording a session, so
the BIDS session is called a visit here; file and folder names keep
``ses-``. A dataset without visits has no ``visit`` column. The runs of a
task in one visit are separate sessions, told apart by ``run``.

The recordings are read with their BIDS sidecar files: the bad channels of
``channels.tsv``, the events of ``events.tsv`` (as annotations) and the
channel types. When the config has no ``event_codes``, they are taken from
the ``events.tsv`` files (``trial_type`` and ``value``).

The outputs can be written as a BIDS derivatives dataset too (see `The
output directory as a BIDS dataset`_).


The config
----------

The pipeline has six **sections**, one for each kind of processing:

``maxfilter``
    Signal space separation (SSS) of Elekta/MEGIN recordings, with MEGIN's
    MaxFilter or MNE-Python's Maxwell filter.
``preproc``
    Preprocessing: filtering, bad segment and channel detection, ICA,
    epoching, and first-level GLMs.
``coreg``
    Coregistration: surfaces from the structural MRI, and the alignment of
    the MEG sensors and digitized head shape to the MRI.
``source_recon``
    The forward model and the beamformer (or minimum norm).
``parcellation``
    Parcel time courses (see the :doc:`parcellations <parcellations/index>`
    available).
``group``
    Steps on all the sessions together: sign flipping, group GLMs.

The first five run on each session separately; ``group`` runs on the
sessions together.

The simplest config has one key per section, each with its list of steps:

.. code-block:: yaml

   meta:
     event_codes: {famous: 5, unfamiliar: 13, scrambled: 17}
   preproc:
     - filter: {l_freq: 1, h_freq: 45}
     - bad_segments: {picks: mag}
   coreg:
     - extract_surfaces: {include_nose: false}
     - coregister: {use_nose: false}
   source_recon:
     - forward_model: {model: Single Layer}
     - beamform: {chantypes: mag, rank: {mag: 60}}
   parcellation:
     - parcellate: {parcellation_file: atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz}
   group:
     - sign_flip: {}

The sections always run in the order above, whatever order they are
written in. ``meta`` holds the event codes (for finding events and
epoching) and version checks.

MaxFilter: licensed or MNE-Python
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Signal space separation (SSS) of Elekta/MEGIN recordings is the
``maxfilter`` section, with its one step, ``maxfilter``. Its ``program``
option chooses the program:

- ``program: maxfilter`` (the default): MEGIN's MaxFilter. It needs the
  license, so the section must run on the computer that has it, often as a
  config of its own before the rest of the pipeline.
- ``program: mne``: MNE-Python's Maxwell filter, which needs no license.

The other options are MaxFilter's, with the same names and defaults for
both programs:

.. code-block:: yaml

   # MEGIN's MaxFilter, on the computer with the license
   maxfilter:
     - maxfilter: {scanner: Neo, mode: multistage, tsss: true, movecomp: true}

   # The same with MNE-Python
   maxfilter:
     - maxfilter: {program: mne, scanner: Neo, mode: multistage, tsss: true, movecomp: true}

With ``program: mne``, the options MNE-Python has work the same way
(``scanner`` or ``cal`` and ``ctc``, ``tsss`` with ``st`` and ``corr``, ``movecomp``,
``headpos``, ``trans``, ``origin``, ``bads``, ``inorder`` and
``outorder``; ``mode: multistage`` finds the bad channels first, as
``autobad: true`` does); MaxFilter's other options (e.g. ``maxpath``,
``hpie``) are ignored with a warning, and MNE-Python's own can be added (see
:func:`osl_ephys.maxfilter.mne_maxwell.maxwell_filter`). The two give
close but not identical results, so use one for a whole study.

At OHBA, for a study recorded on several scanners, leave ``scanner`` out
of the config and give each session its own in a ``scanner`` column of the
sessions (e.g. ``{"id": "sub-01", "raw_file": ..., "scanner": "Neo"}``). It
is used only when the config has none of ``scanner``, ``cal`` and ``ctc``.

Either program writes the maxfiltered recording to the same place,
``maxfilter/<id>/``, named with BIDS's ``proc`` entity
(``sub-01_task-rest_meg.fif`` becomes ``sub-01_task-rest_proc-tsss_meg.fif``,
or ``..._proc-tsssTrans_meg.fif`` when moved to another head position), and
the ``preproc`` section reads it instead of the raw recording. To keep the
results of both programs, give one stage another name (``name:``). With
``save_with_raw: true`` the file goes next to the raw recording instead,
e.g. to share it with the raw data: in a BIDS dataset, with its
``_meg.json`` and ``_channels.tsv``
(:func:`~osl_ephys.pipeline.bids.load_bids` reads the raw recordings by
default, and these with ``processing="sss"``).


Running a section more than once: stages
----------------------------------------

Many analyses need a section more than once. The toolbox paper's analysis,
for example:

1. preprocess, coregister, source-reconstruct and parcellate each session;
2. sign-flip the parcel time courses of all sessions together (``group``);
3. epoch each session's sign-flipped data and fit a GLM (i.e., using ``preproc``
   again);
4. fit a group GLM to the sessions' GLMs (i.e., using ``group`` again).

For this the config is written as a **list**. Each item of the list is a
**stage**: one visit to a section. The stages run in the order of the list:

.. code-block:: yaml

   - meta:
       event_codes: {famous: 5, unfamiliar: 13, scrambled: 17}
   - preproc:
       - filter: {l_freq: 1, h_freq: 45}
       - bad_segments: {picks: mag}
   - coreg:
       - extract_surfaces: {include_nose: false}
       - coregister: {use_nose: false}
   - source_recon:
       - forward_model: {model: Single Layer}
       - beamform: {chantypes: mag, rank: {mag: 60}}
   - parcellation:
       - parcellate: {parcellation_file: atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz}
   - group:
       - sign_flip: {}
   - preproc:
       name: stats
       steps:
         - find_events: {min_duration: 0.005}
         - epochs: {tmin: -0.2, tmax: 0.3}
         - glm_add_regressor: {name: faces, rtype: Categorical, codes: [5 13]}
         - glm_fit: {method: epochs}
   - group:
       name: groupstats
       steps:
         - glm_add_regressor: {name: mean, rtype: Constant}
         - glm_add_contrast: {name: mean, values: {mean: 1}}
         - glm_fit: {method: epochs}

The dict form above is a shorthand: it means the same as the list with the
sections in the standard order.

A stage is either just a list of steps, or a dict with its ``steps`` and
any of these options:

``name``
    The stage's name. Output folders, logs and QC are named after it (see
    `The output directory`_). Letters and digits only.
``input``
    The name of an earlier stage whose output the stage should read,
    instead of the latest data (see `What each stage reads`_).
``by``
    Group stages only: run once per subject (``by: subject``), or per
    value of any other session column (see `Group stages`_).
``missing``
    Group stages only: what to do when a session failed earlier (see
    `Group stages`_).
``save``
    Which results to write (see `What gets saved`_).

Stage names
~~~~~~~~~~~

A stage without a ``name`` is named after its section the first time the
section appears, and numbered after that: in the list above without names,
the stages would be ``preproc``, ``coreg``, ``source_recon``,
``parcellation``, ``group``, ``preproc2`` and ``group2``. So a config that
visits each section once writes exactly where it always did.

Naming a stage makes its outputs easier to find: e.g. ``stats/`` rather than
``preproc2/``.


What each stage reads
---------------------

Each stage reads the **latest data** of a session: what the stages before
it last wrote for that session. In the example above:

======================  ===========================================  ==========================================
Stage                   Reads                                        Writes
======================  ===========================================  ==========================================
``preproc``             the recording (``raw_file``)                 the preprocessed data
``coreg``               the preprocessed data                        the coregistration
``source_recon``        the preprocessed data                        the forward model and beamformer filters
``parcellation``        the preprocessed data and the filters        the parcel time courses
``group``               each session's parcel time courses           the sign-flipped parcel time courses
``stats``               the sign-flipped parcel time courses         the first-level GLM
``groupstats``          each session's first-level GLM               the group GLM
======================  ===========================================  ==========================================

A ``coreg``, ``source_recon`` or ``parcellation`` stage needs sensor data,
so it reads the latest data in sensor space, skipping the parcel time
courses and what was made from them: a second parcellation after the sign
flip reads the preprocessed data.

``input`` chooses another stage's output instead: a stage before it in the
config, or in an earlier run in the same output directory. For example, to
run the statistics on the parcel time courses before the sign flip:

.. code-block:: yaml

   - preproc:
       name: stats
       input: parcellation
       steps: [...]

How does the pipeline know what a stage wrote? Each stage records the files
it wrote for a session in the session's record (``provenance/<id>.json``),
and the output directory keeps the order of the stages
(``pipeline.json``). The next stage, or a later run, reads both.

The record also lists the coregistration and source reconstruction files a
stage wrote (the coregistration transform, forward model, source grid,
beamformer filters or minimum-norm inverse operator), so you can see which
stage made which file. The steps themselves find those files by their
usual names, in the folders of the latest coreg and source_recon stages
(see `The output directory`_).


Group stages
------------

A group stage runs once, on all the sessions. With ``by``, it runs once per
**unit** instead: ``by: subject`` makes a unit of each subject's sessions,
e.g. to sign-flip each subject's runs to one another, or to combine each
subject's first-level GLMs. ``by`` can name any column of the sessions, or
several (``by: [subject, task]``); every session needs a value in each.

A session can be missing from a group stage: it failed in an earlier stage,
or it lacks the file the stage needs (e.g. a first-level GLM). What happens
then is set by ``missing``:

``missing: error`` (the default)
    The stage does not run. Without ``by`` this stops the whole run, with
    an error that names the missing sessions. With ``by``, only the units
    with a missing session are skipped; the other units still run.
``missing: skip``
    The stage runs on the sessions that are there, and the log names the
    ones that were left out.

The default makes sure that a group result is never quietly based on fewer
sessions than intended.


What gets saved
---------------

A ``preproc`` stage writes what it **made or changed**, and not what it
only read:

- the data, but only when a step changed it (filtered it, marked bad
  segments, ...). A stage that only epochs and fits a GLM does not write
  another copy of its input;
- the epochs, unless a GLM was fitted on them in the same stage: the stage
  keeps the GLM, not what the GLM was fitted on;
- everything else the steps made: events, ICA, GLMs, figures, and new keys
  of custom steps.

``save`` lists what to write instead, e.g. ``save: [glm, epochs]``. Figures
are always written.

The other sections write their own outputs (coregistration, filters, parcel
time courses, sign-flipped data, group results), described below.


The output directory
--------------------

For the example config above, with sessions ``sub-01_run-01``, ...:

.. code-block:: text

   derivatives/
   ├── pipeline.json                     the stages run here, in order
   ├── preproc/                          the preproc stage
   │   └── sub-01_run-01/                a folder per session
   │       ├── sub-01_run-01_preproc-raw.fif
   │       ├── sub-01_run-01_ica.fif, sub-01_run-01_events.npy, figures, ...
   │       └── sub-01_run-01_ica-labels.txt  the ICA review's decisions, if any
   ├── coreg/                            the coreg stage
   │   ├── surfaces/sub-01/              the surfaces of sub-01's structural MRI
   │   └── sub-01_run-01/                the coregistration
   ├── source_recon/                     the source_recon stage
   │   └── sub-01_run-01/                the forward model (with bem/) and the beamformer filters
   ├── parcellation/                     the parcellation stage
   │   └── sub-01_run-01/
   │       ├── sub-01_run-01_atlas-Glasser52_desc-lcmv_parc-raw.fif        parcel time courses
   │       └── sub-01_run-01_atlas-Glasser52_desc-lcmvSflip_parc-raw.fif   sign-flipped by the group stage
   ├── stats/                            the stats stage
   │   └── sub-01_run-01/
   │       └── sub-01_run-01_glm.pkl, sub-01_run-01_events.npy, figures, ...
   ├── groupstats/                       the groupstats stage
   │   └── group_glm.pkl, design_config.pkl, figures
   ├── provenance/                       what each stage did and wrote,
   │   └── sub-01_run-01.json            one file per session
   ├── logs/                             a log per session, for each run of stages
   │   ├── preproc/                      named after the run's first stage
   │   └── stats/
   └── qc/                               the QC report (report.html), and the
       └── ica_review/sub-01_run-01/     pages to review the ICA in the browser

The rules behind it:

- Each stage writes to a folder named after the stage, with a folder per
  session in it: ``<stage>/<id>/``. The data of a ``preproc`` stage is
  ``<stage>/<id>/<id>_<stage>-raw.fif``, with its other results next to it
  (``<id>_glm.pkl``, ``<id>_epo.fif``, ...).
- The coregistration and the forward model belong to a **head model**:
  ``coreg/<head model>/`` and ``source_recon/<head model>/``, where the head
  model is the session's ``head_model_id``, or else its ``id``. Sessions
  that share a head model (e.g. ``head_model_id: sub-01``) share these
  folders, and they are made once. The beamformer filters are always the
  session's own: ``source_recon/<id>/``. With the default head model (the
  ``id``), the forward model and the filters are in the same folder.
- The surfaces of a structural MRI are made once per MRI, in the coreg
  stage's ``surfaces/<subject>/`` folder (``surfaces/<mri_id>/`` for a
  subject with several MRIs). For the FreeSurfer route this
  ``surfaces/`` folder is FreeSurfer's ``SUBJECTS_DIR``.
- A group stage writes its results to its folder; with ``by``, a subfolder
  per unit (``<stage>/sub-01/``). The sign-flipped data is the exception: it
  goes next to the data it was made from.
- What each stage did for a session, and the files it wrote, are in
  ``provenance/<id>.json``.
- The pages to review an ICA in the browser (``osl-ephys ica review
  --browser``) are with the QC, in ``qc/ica_review/<id>/``. The decisions
  they save are the session's, next to its ICA: the labels of the
  components (``<id>_ica-labels.txt``) and the bad segments marked during
  the review (``<id>_bad-segments.txt``). ``osl-ephys ica apply`` reads
  them, and so does the ``apply_manual_ica`` step, which applies each
  session's reviewed labels at the start of a later config (e.g. one that
  goes on with interpolation and the source reconstruction); keep them when
  cleaning up the QC.

Parcel time courses are named after how they were made:

- ``atlas-Glasser52``: the atlas (``atlas-Glasser_nparc-52_...nii.gz``);
- ``desc-``: the source estimator, ``lcmv`` for the beamformer, or the
  minimum norm's inverse method (``mne``, ``dspm``, ``sloreta`` or
  ``eloreta``), with ``Orth`` added for symmetric orthogonalization
  (``desc-lcmvOrth``, ``desc-eloretaOrth``);
- ``Sflip`` added to the ``desc`` once they are sign-flipped.

So variants of the parcellation (another atlas or estimator, with or
without orthogonalization) are kept side by side instead of overwriting each
other. A sign flip of sessions parcellated with several estimators takes
the one named by its ``estimator`` option.

Two folders can be elsewhere than in the output directory, e.g. to reuse
preprocessed data or surfaces made in another run:
``run_batch(..., preproc_dir=..., surfaces_dir=...)`` (on the command line
``--preproc-dir`` and ``--surfaces-dir``) replace the folder of the stage
named ``preproc``, and the folder of the surfaces of the stage named
``coreg`` (a folder per subject). The output directory records them in
``pipeline.json``, so that later runs, the QC report and the ICA review find
them.

When a section comes back, its stage writes in the same way to a folder of
its own, named after the stage: ``coreg2/``, ``parcellation2/``, or the
``name`` the config gives it. The stages after it use the surfaces,
coregistration and forward model of the latest ``coreg`` and
``source_recon`` stages before them. A ``coreg`` stage that only redoes the
coregistration (without extracting surfaces) uses the surfaces of the
``coreg`` stage before it.

The file names follow the BIDS naming scheme (``key-value`` parts such as
``atlas-`` and ``desc-``), so that the output can later be written as a BIDS
derivatives dataset.


The output directory as a BIDS dataset
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``run_batch(..., layout="bids")`` writes the outputs as a `BIDS
derivatives <https://bids-specification.readthedocs.io/en/stable/derivatives/introduction.html>`_
dataset instead, e.g. into ``ds000117/derivatives/osl-ephys``. It does not
need mne-bids. The files are in each subject's and visit's folder, named
after the session's BIDS name (its ``subject``, ``visit``, ``task``,
``acquisition`` and ``run`` columns, which the sessions of a BIDS dataset
have), with the stage in ``desc``:

.. code-block:: text

   derivatives/osl-ephys/
   ├── dataset_description.json          a BIDS derivatives dataset made by osl-ephys
   ├── participants.tsv                  the source dataset's
   ├── .bidsignore                       the pipeline's own folders below
   ├── pipeline.json  logs/  qc/  provenance/  group/
   ├── sourcedata/freesurfer/            FreeSurfer's SUBJECTS_DIR (FreeSurfer route)
   └── sub-01/
       ├── anat/coreg/                   the surfaces of sub-01's MRI
       ├── ses-meg/meg/
       │   ├── <stem>_desc-preproc_meg.fif           the preprocessed data, with
       │   ├── <stem>_desc-preproc_meg.json          its sidecar files: the
       │   ├── <stem>_desc-preproc_channels.tsv      channels (the bad ones
       │   ├── <stem>_desc-preproc_events.tsv        marked) and the events
       │   ├── <stem>_desc-preproc_ica.fif (+ .json)
       │   ├── coreg/  source_recon/                 coregistration, forward model, filters
       │   ├── <stem>_atlas-Glasser52_desc-lcmv_meg.fif       parcel time courses
       │   ├── <stem>_atlas-Glasser52_desc-lcmvSflip_meg.fif  sign-flipped
       │   └── <stem>_desc-stats_glm.pkl (+ .json)
       └── meg/                          the subject's own, over its visits:
           └── sub-01_desc-groupstats_glm.pkl   e.g. a group stage with by: subject

where ``<stem>`` is the session's BIDS name, e.g.
``sub-01_ses-meg_task-facerecognition_run-01``. The rules:

- A session's files go in its data folder: ``sub-01/ses-meg/meg/``, or
  ``sub-01/meg/`` for a dataset without visits.
- What belongs to a subject over its visits goes in ``sub-01/meg/``: a
  head model shared by the subject's sessions, and the results of a group
  stage with ``by: subject``. Group stages over several subjects write to
  ``group/<stage>/``, with a folder per unit (e.g. ``task-facerecognition``).
- Stages that write many files nobody opens (the coregistration, the
  forward model) have a folder of their own.
- Every data file has the usual BIDS sidecar files; every other file a JSON
  with what it is (``Description``) and what it was made from
  (``Sources``, as BIDS URIs).

There is no BIDS standard yet for MEG and EEG derivatives beyond
continuous data (BEP021 is in progress), so files BIDS does not define keep
MNE-Python's suffixes (``_ica.fif``, ``_epo.fif``). An output directory keeps the
layout it was first written with.

Running a pipeline in parts
---------------------------

A pipeline does not have to be one config. Running its parts one after the
other **into the same output directory** gives the same stage names, files
and report as one config. For example, the scripts in
``examples/toolbox-paper`` run the preprocessing, the coregistration, the
source reconstruction, the sign flip and the statistics separately.

For that, each run adds its stages to ``pipeline.json`` instead of starting
again, and recognizes the stages that are already there:

- **A named stage** is the stage of that name. If it ran before, it runs
  again.
- **An unnamed stage with the same steps as an earlier unnamed stage of its
  section** is that stage, run again. This is how a run that stopped
  halfway is resumed.
- **An unnamed stage with entirely different steps** is a new stage, and is
  numbered as it would be in one config. The statistics run after the sign
  flip, for example, get ``preproc2`` and ``group2``.
- **An unnamed stage with some of the same steps** most likely is an earlier
  stage that was changed, e.g. with a step added. The run stops and asks
  you to decide: give the stage a ``name`` to keep both, or pass
  ``overwrite=True`` to replace the earlier stage.

A preprocessing stage that already wrote its outputs for a session is
skipped, unless ``overwrite=True``.


The QC report
-------------

``qc/report.html`` (open it in a browser) starts with an overview: the
pipeline, and a card per stage saying what it did and how many sessions
need a look.

The pipeline has a box per stage, in the order the stages ran, and a lane
per grouping, each in its own color: the stages on single recordings, the
steps that run once per subject (e.g. the surfaces of a subject's MRI, which
its sessions share), group stages by a column (``by: subject``, ...), and
group stages on all sessions together. Some colors are fixed, so that they
are the same in every report: session, subject, visit, task or condition, a
group column (e.g. patients and controls), and all sessions. Custom steps
are marked *(custom)*.

Clicking a stage opens its QC:

- **a table** of its sessions (or subjects, or units), with the numbers that
  stage saved, next to the plots of the selected one. Sort by any column,
  filter by name, and use *Needs attention* to keep only those with an issue;
- **tabs of plots**, each plot with what it shows and what to look for, and
  panels with the facts (e.g. the bad channels by name, why each ICA
  component was rejected, the events, the log of the stage);
- a group stage on all sessions shows its results, with the GLM's design
  checks below them.

**Issues.** A number is flagged (red) only when it points to a problem, and
only on the problem side: past a limit that is a problem whatever the other
sessions do (e.g. a heart rate outside 40-120 bpm, a head shape more than
5 mm from the scalp, an empty parcel), or, where there is no such limit,
unusual among the sessions by enough to matter (e.g. at least 3 more
rejected ICA components than usual). Numbers such as the duration of a
recording are shown but never flagged. Hovering over a red number gives the
reason; clicking it opens the tab with the evidence. The *Issues* column
lists the reasons, and a session that failed or finished with warnings is
an issue too. The rules are in :mod:`osl_ephys.report.content`.

The arrow keys move between sessions (up/down) and tabs (left/right), and
shift+left/right between stages. The address names the open stage
(``report.html#stats``), so a stage can be linked to. The divider between
the table and the plots can be dragged.


Records of what was done
------------------------

Every file the pipeline writes says how it was made. The data files carry
the config of each stage that produced them in their
``info["description"]``. :func:`~osl_ephys.pipeline.provenance.get_pipeline`
reads them back as a config that can be run again:

.. code-block:: python

   import mne
   from osl_ephys.pipeline.provenance import get_pipeline

   info = mne.io.read_info(
       "derivatives/parcellation/sub-01_run-01/sub-01_run-01_atlas-Glasser52_desc-lcmvSflip_parc-raw.fif"
   )
   config = get_pipeline(info)

The coregistration and source reconstruction write no MNE-Python files, so their
records are only in the session's record (``provenance/<id>.json``) and, for
the surfaces, in ``provenance.json`` in the subject's surfaces folder. The
parcellation copies them into the parcel file.
