Frequently Asked Questions (FAQ)
================================

.. contents::
   :local:

If you have a question that's not listed here, please submit an issue to the `GitHub repository <https://github.com/OHBA-analysis/osl-ephys/issues>`_.

Used osl-ephys version 2 before? See :doc:`coming_from_v2` for what changed and how to move an analysis to version 3.

Installation
------------

How do I install osl-ephys?
~~~~~~~~~~~~~~~~~~~~~~~~~~~

See the :doc:`installation page <install>`: osl-ephys is installed with pip into its own environment.

The config and the pipeline
---------------------------

How do I write a config?
~~~~~~~~~~~~~~~~~~~~~~~~

A config is YAML text (or a ``.yml`` file, or a Python dict) with one section per stage of the pipeline, each a list of steps with their options:

.. code-block:: yaml

   meta:
     event_codes:
       event_1: 1
       event_2: 2
   preproc:
     - filter: {l_freq: 1, h_freq: 45}
     - bad_segments: {picks: mag}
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

The sections are ``maxfilter``, ``preproc``, ``coreg``, ``source_recon``, ``parcellation`` and ``group``, and any of them can be left out. ``meta`` holds the event trigger codes. In ``preproc``, any method of MNE-Python's ``Raw`` or ``Epochs`` can be named (``filter``, ``resample``, ``crop``, ...) as well as the osl-ephys steps; ``osl_ephys.pipeline.registry.registered()`` lists every step by section.

To run a section more than once (e.g. preprocessing again after the sign flip, for statistics), write the config as a list of stages; see :doc:`How the pipeline works <pipeline>`.

How do I run a config?
~~~~~~~~~~~~~~~~~~~~~~

On one session, in Python: ``run_chain(config, session, outdir=...)``, where the session is a dict with an ``id`` and the files the steps need (``raw_file``, ``smri_file``, ...), or just a raw file. On a set of sessions, ``run_batch(config, sessions, outdir, n_workers=4)`` runs them in parallel, with a log per session and the QC report. From the terminal, ``osl-ephys run config.yml sessions.csv outdir``, with the sessions as a CSV file with the same columns.

Can I use a BIDS dataset?
~~~~~~~~~~~~~~~~~~~~~~~~~

Yes: ``load_bids("my_dataset")`` makes a session of each recording, with its subject, visit, task, run, structural MRI and ``participants.tsv`` columns, and the recordings are read with their BIDS sidecar files. ``run_batch`` also takes the dataset's folder as the sessions. It needs the optional dependency mne-bids (``pip install "osl-ephys[bids]"``). ``run_batch(..., layout="bids")`` writes the outputs as a BIDS derivatives dataset, with its sidecar files (this does not need mne-bids); see :doc:`How the pipeline works <pipeline>`.

How do I use a custom function in the pipeline?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Define a function that takes the ``dataset`` and the step's options and returns the dataset, and pass it in ``extra_funcs``:

.. code-block:: python

   import logging
   import numpy as np

   logger = logging.getLogger("osl_ephys")

   def custom_function(dataset, userargs):
       target = userargs.pop("target", "raw")
       picks = userargs.pop("picks", "meg")
       # The logger writes to the session's log file
       logger.info(f"Taking the absolute value of the {target} data.")
       # Manipulate any key of the dataset, or add a new one
       dataset["rawabs"] = dataset[target].copy().apply_function(np.abs, picks=picks)
       # A figure in dataset["fig"] is saved and gets a tab in the report
       dataset["fig"]["rawabs_psd"] = dataset["rawabs"].compute_psd().plot(show=False)
       return dataset

   config = """
   preproc:
     - custom_function: {picks: meg}
   """
   run_chain(config, session, outdir=outdir, extra_funcs=[custom_function])

A new key of the dataset is saved under the session's name (``sub-01_rawabs.fif`` here, a pickle for other objects). The same signature works in every section: a ``coreg``, ``source_recon`` or ``parcellation`` function gets the session's files with ``Session.from_dataset(dataset)``.

Can I do group analysis with the config?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Yes: a ``group`` stage runs once the stages before it have finished for every session. Its dataset has ``raw``, the list of each session's latest data files, ``glm``, the list of their first-level GLMs, ``inputs``, every file of each session by kind, and ``sessions``, the sessions themselves. ``sign_flip`` is the built-in group step; the GLM group steps and custom functions work the same way as in ``preproc``. A group stage can also run once per subject (``by: subject``), and decides what to do with sessions that failed earlier (``missing``); see :doc:`How the pipeline works <pipeline>`.

Where are the outputs written?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In folders named after the stages and the sessions, with file names that say how they were made (e.g. ``sub-01_atlas-Glasser52_desc-lcmv_parc-raw.fif``); see :doc:`How the pipeline works <pipeline>` for the whole tree.

How can I use multiple cores?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``run_batch(..., n_workers=4)`` processes four sessions at a time, each in its own process. Use fewer than half the cores of the computer, and on a shared system discuss the number with your IT support.

Preprocessing
-------------

How do I refine the pipeline for my data?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Have a look at the :doc:`tutorials_build/1-2_preprocessing_config` tutorial, and at the QC report: sort its table by the metric that worries you to find the sessions to look at.

What is MaxFilter and how do I use it?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

MaxFilter is Elekta/MEGIN licensed software for their scanners. It uses the reference sensors and Signal Space Separation (SSS) to remove external noise and compensate for head movement. In osl-ephys it is the ``maxfilter`` section of a config, run on the machine that has the license (``osl-ephys maxfilter files.txt outdir --scanner Neo --mode multistage --tsss`` is the same thing from the terminal); see :mod:`osl_ephys.maxfilter` for the options. `MNE-Python has a maxwell filter that does not need a license <https://mne.tools/stable/generated/mne.preprocessing.maxwell_filter.html>`_ (``program: mne`` in the ``maxfilter`` step, which otherwise takes the same options, e.g. ``{maxfilter: {program: mne, scanner: Neo, tsss: true, movecomp: true}}``; the results are close to MaxFilter's but not identical; see "MaxFilter: licensed or MNE-Python" in :doc:`pipeline`). Also see the `MaxFilter user manual <https://ohba-analysis.github.io/osl-docs/downloads/maxfilter_user_guide.pdf>`_ and `these guidelines <https://lsr-wiki-01.mrc-cbu.cam.ac.uk/meg/maxpreproc>`_.

How do I select which components to remove in ICA?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Commonly the components related to heartbeats and eye movements are removed. They can be found automatically: ``ica_label`` labels them with a classifier (mne-icalabel), and ``ica_raw`` followed by ``ica_autoreject`` (or ``ica_ecg_eog_correlation``) by their correlation with the ECG and EOG channels. We recommend an automatic first pass and a manual check: ``osl-ephys ica review outdir`` opens each session's components in a GUI (click a time course to mark it, number keys label the artifact type, close the window to save), and ``osl-ephys ica apply outdir`` removes the labeled components from the data. The report's Artifacts tab shows the properties of every rejected component.

Eye and heart components are usually easy to recognize; `this advice from the FieldTrip toolbox is useful <https://www.fieldtriptoolbox.org/tutorial/ica_artifact_cleaning/#identifying-artifactual-components>`_: eye-related components are frontal, blinks and vertical saccades symmetric, horizontal saccades left-right; heart-related components in MEG are a deep bipolar source over the left and right of the helmet. Heart components are rarely seen in EEG.

How do I preprocess my OPM-MEG data?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``amm`` step (adaptive multipole models) rejects interference using the sensor geometry, and ``decimate_headshape_points`` thins a dense headshape scan; see the ``examples/opm`` scripts. For OHBA's CERCA system there are scripts by Rob Seymour at https://github.com/neurofractal/OPM-oxford/tree/main/tutorials.

Source reconstruction
---------------------

How do I coregister my MRI and MEG data?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Coregistration maps between the MEG (device) space, the Polhemus (head) space of the fiducials and headshape points, the native space of the structural MRI and MNI space. See the :doc:`tutorials_build/2-1_coregistration` tutorial, and the ``coreg`` section of a config (surfaces, fiducials and headshape, coregistration).

.. _no-structural-mri:

What do I do without a structural MRI?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use a template head, scaled to the subject's digitized headshape during the coregistration. We recommend the MNI152 template, for all ages:

.. code-block:: python

    from osl_ephys import files, rhino
    from osl_ephys.session import Session

    session = Session(
        outdir=outdir,
        id=id,
        preproc_file=preproc_file,
        surfaces_dir=files.mni152_surfaces.directory,
    )
    rhino.extract_fiducials_and_headshape_from_fif(session)
    rhino.remove_stray_headshape_points(session)
    rhino.coregister_head_and_mri(session, use_nose=False, allow_mri_scaling="headshape")

The options for :code:`allow_mri_scaling` in :func:`~osl_ephys.rhino.coregister_head_and_mri` are:

- :code:`"headshape"`: fits the width, length and height of the head to the headshape points, which should cover the whole scalp.
- :code:`"fiducials"`: fits one overall size to the fiducials. Use this if there are few headshape points.
- :code:`True`: :code:`"headshape"`, or :code:`"fiducials"` (with a warning) if there are fewer than 10 headshape points.
- :code:`False` (default): no scaling. Use this for a subject's own MRI.

If some subjects have their own MRI, use the same kind of head model in every group you compare.

In a config, sessions without an :code:`smri_file` use the MNI152 template: pass :code:`allow_mri_scaling: headshape` to :code:`coregister`. This applies to every session of the config, so run sessions with their own MRI separately.

.. _age-matched-template:

How do I use an age-matched template MRI?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The `Neurodevelopmental MRI Database <https://jerlab.sc.edu/projects/neurodevelopmental-mri-database/>`_ has average MRIs of healthy people from infancy to 89 years. It is free for non-commercial use, and is not included in osl-ephys.

1. Join the `project on NITRC <https://www.nitrc.org/projects/neurodevdata/>`_, accept the terms of use, and download the archive for the ages you need.
2. Pick the whole-head, bias-corrected T1 average for the subject's age, e.g. :code:`ANTS70-74Years3T_head_bias_corrected.nii.gz`. The brain-only averages cannot be used.
3. Extract its surfaces with FSL, once per age:

   .. code-block:: python

       rhino.extract_surfaces(
           mri_file="ANTS70-74Years3T_head_bias_corrected.nii.gz",
           outdir="templates/70-74",
           include_nose=False,
       )

   If the MRI is rejected because its sform code is 0, copy the qform to the sform first: :code:`fslorient -copyqform2sform <file>`.
4. Check :code:`surfaces.png` and :code:`mni_registration.png` in the output folder.
5. Follow the steps for the MNI152 template in :ref:`the previous question <no-structural-mri>`, with :code:`surfaces_dir="templates/70-74"`.

Always coregister with :code:`use_nose=False`: the nose is not reliable in these templates. A template of healthy people does not capture atrophy due to disease, and choosing it by age can itself add differences between ages, so check that results across ages also hold with one template for everyone. Cite the papers listed on the database's page.

In a config, give the template as the :code:`smri_file` of the session and pass :code:`allow_mri_scaling: headshape` to :code:`coregister`, again separately from sessions with their own MRI.

.. _freesurfer-source-recon:

How do I use FreeSurfer for source reconstruction?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`Install FreeSurfer <https://surfer.nmr.mgh.harvard.edu/fswiki/DownloadAndInstall>`__ and set ``FREESURFER_HOME`` (or call ``osl_ephys.source_recon.setup_freesurfer``), then run the config with ``surface_extraction_method="freesurfer"``: ``recon_all`` and ``make_watershed_bem`` replace the surface extraction (``recon_all`` takes hours per subject), ``coregister`` and ``forward_model`` take their FreeSurfer options, and ``minimum_norm`` with ``parcellate: {source_method: minimum_norm}`` replaces the beamformer. An example on the Wakeman-Henson dataset is `2_coregister_freesurfer.py <https://github.com/OHBA-analysis/osl-ephys/blob/main/examples/toolbox-paper/2_coregister_freesurfer.py>`_ with `3_source_reconstruct_freesurfer.py <https://github.com/OHBA-analysis/osl-ephys/blob/main/examples/toolbox-paper/3_source_reconstruct_freesurfer.py>`_.

How do I refine the coregistration of a particular subject?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Rerun its ``coregister`` step with a higher ``n_init`` (``run_batch(config, [session], outdir, overwrite=True)``), or remove misleading headshape points first: see :ref:`deleting-headshape-points` in the coregistration tutorial.

What should I set ``rank`` to?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``rank`` in ``beamform``, ``beamform_and_parcellate`` and ``minimum_norm`` is the rank of the data covariance, i.e. the number of independent components left in the sensor data. MaxFilter's SSS leaves about 64 to 80, each ICA component removed takes one away, as do the average reference of EEG and each interpolated channel. The rank must not be above the rank of the data, otherwise the inverse uses eigenvalues that carry no signal and the result is wrong without any warning (osl-ephys raises an error instead, which names the rank of the data; use that value or a lower one). The default ``rank: info`` reads the MaxFilter rank from the recording, which is right only if nothing removed components after MaxFilter, so after ICA pass the rank yourself, or use ``rank: data`` in ``beamform`` and ``beamform_and_parcellate``, which estimates it from the data covariance. It is a dict with one entry per channel type: ``{meg: 60}`` when magnetometers and gradiometers are used together, otherwise ``{mag: 60}``, ``{grad: 60}`` or ``{eeg: 45}``. A rank somewhat below that of the data is safe and regularizes the estimate of the covariance.

Which beamformer options should I use for EEG?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``forward_model: {model: Triple Layer}``, since EEG needs the scalp and skull surfaces as well as the brain, and ``beamform: {chantypes: eeg, rank: {eeg: <rank>}}`` with the rank of the data after referencing and any interpolation or ICA. ``reduce_rank`` then defaults to False: for MEG the weakest (radial) orientation of each dipole mostly carries noise and is removed from the lead field by default, but EEG is sensitive to all three orientations, so nothing is removed (see `the MNE-Python documentation <https://mne.tools/stable/generated/mne.beamformer.make_lcmv.html>`_ and section 3.3 of `Westner et al., 2022 <https://doi.org/10.1016/j.neuroimage.2021.118789>`_). Set ``reduce_rank`` explicitly to override the default for either modality.

A recording without electrode positions gets them from the ``set_montage`` step, with a standard montage (``set_montage: {montage: easycap-M1}``) or a file of digitized positions (``set_montage: {montage: /path/to/positions.fif}``, or any format MNE-Python reads); ``extract_fiducials_and_headshape: {include_eeg_as_headshape: true}`` then uses the electrodes for the coregistration. The beamformer needs the average reference as a projection (``set_eeg_reference: {ref_channels: average, projection: true}``), and the rank of the data is the number of channels minus one for the reference and one per interpolated channel. The forward model is for the EEG sensors when the data has no MEG channels.

Which sign flipping method should I use?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``sign_flip`` (and ``fix_sign_ambiguity``) align the arbitrary sign of each parcel across sessions with the methods implemented in `osl-signflip <https://pypi.org/project/osl-signflip>`_, chosen with the ``method`` option: ``sdp`` (the default; a semidefinite relaxation that is fast and gives the same answer whatever the random seed), ``spectral``, ``belief_propagation``, or ``random`` (random search, the method of osl-ephys version 2). The method's hyperparameters go in the same options, e.g. ``sign_flip: {method: random, n_restarts: 3, n_iter: 2500, max_flips: 20}``; ``osl_ephys.group.get_method_hyperparameters("sdp")`` lists the options of a method and their defaults, and an unknown option is an error.

Utilities
---------

How do I use the Study class for finding my data?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`osl_ephys.io.Study` finds the files matching a pattern with wildcards, and selects those that match a value:

.. code-block:: python

   from osl_ephys.io import Study

   study = Study('/path/to/sub{subject_id}-run{run_id}_preproc-raw.fif')
   all_files = study.get()
   subject1_files = study.get(subject_id=1)

Where are the parcellations and templates?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

They are downloaded from `osl-files <https://github.com/OHBA-analysis/osl-files>`_ on first use and cached (``osl-ephys download-data`` fetches them all, for working offline). A parcellation is named in a config by its file name, e.g. ``atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz``; the :doc:`parcellations page <parcellations/index>` lists them, with the labels, MNI coordinates and a picture of each one.

Where do the tutorials' datasets go?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:py:mod:`osl_ephys.datasets` downloads them the first time a tutorial asks for them, checks them against their checksums and keeps them in ``~/osl_ephys_data``, or in the directory ``OSL_EPHYS_DATA`` names. The Wakeman-Henson recordings come from `OpenNeuro ds000117 <https://openneuro.org/datasets/ds000117/versions/1.1.0>`_ (about 900 MB each); the data that is not on OpenNeuro comes from the `OSL workshop project on OSF <https://osf.io/zxb6c/>`_. ``osl-ephys download-data --tutorials`` downloads everything the tutorials use in one go, e.g. before a workshop; ``osl-ephys download-data --wakeman-henson 1-16 --runs 1-6`` downloads the whole dataset.

Other
-----

I found a bug, what do I do?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Create an issue `here <https://github.com/OHBA-analysis/osl-ephys/issues>`_.

Does osl-ephys contain functionality for training generative models (e.g., HMM, DyNeMo)?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

No; that is `osl-dynamics <https://github.com/OHBA-analysis/osl-dynamics>`_ (`documentation <https://osl-dynamics.readthedocs.io/en/latest/>`_), which trains its models on the parcel time courses osl-ephys produces.

How can I cite the package?
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Please cite the `paper <https://doi.org/10.3389/fnins.2025.1522675>`_ (van Es, Gohil, Quinn & Woolrich, 2025, Frontiers in Neuroscience) and the version of the software you used, which is archived on Zenodo with everyone who contributed to it: `doi:10.5281/zenodo.23543782 <https://doi.org/10.5281/zenodo.23543782>`_ (this DOI always points to the latest version; each version has its own). GitHub's "Cite this repository" gives both (`CITATION.cff <https://github.com/OHBA-analysis/osl-ephys/blob/main/CITATION.cff>`_). Please also cite `MNE-Python <https://github.com/mne-tools/mne-python>`_, and `FSL <https://fsl.fmrib.ox.ac.uk/fsl/docs/#/license>`_ if you used the source reconstruction.
