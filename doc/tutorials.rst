Tutorials
=========

The tutorials walk through each stage of an osl-ephys analysis on real data, most of them on the `Wakeman & Henson (2015) <https://www.nature.com/articles/sdata20151>`_ faces dataset (see Datasets below). Each tutorial can be downloaded as a Python script or Jupyter notebook from the links at the bottom of its page.

If you are new to osl-ephys, start with :doc:`Getting Started <getting_started>`, then follow the tutorials in order: they are numbered by section, and each builds on the ones before it. Example scripts for each scanner type, the pipelines used at OHBA and the analysis of the toolbox paper are in the `examples directory <https://github.com/OHBA-analysis/osl-ephys/tree/main/examples>`_ of the repository.

.. toctree::
   :hidden:

   tutorials_build/index

1. Preprocessing
----------------

From the raw recording to clean sensor data: filtering, bad segments and channels, ICA, epoching, and running it all from a config over a dataset.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: 1-1 Preprocessing step by step
      :link: tutorials_build/1-1_preprocessing_manual
      :link-type: doc

      Each step in Python with MNE-Python and osl-ephys, looking at the data after each one.

   .. grid-item-card:: 1-2 Preprocessing with a config
      :link: tutorials_build/1-2_preprocessing_config
      :link-type: doc

      The same steps as an osl-ephys config, run on one session, with the QC report.

   .. grid-item-card:: 1-3 Removing eye and heart artifacts with ICA
      :link: tutorials_build/1-3_preprocessing_ica
      :link-type: doc

      Choosing the number of components, finding the artifacts, what they look like, and checking the result.

   .. grid-item-card:: 1-4 Preprocessing a dataset in parallel
      :link: tutorials_build/1-4_preprocessing_batch
      :link-type: doc

      A config over many sessions at once, with a log per session and the report.

2. Source reconstruction
------------------------

From preprocessed sensor data to parcel time courses: coregistration, forward modeling, beamforming and parcellation, for one session and for a dataset.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: 2-1 Coregistration
      :link: tutorials_build/2-1_coregistration
      :link-type: doc

      Aligning the MRI with the sensors, checking the result, and the forward model.

   .. grid-item-card:: 2-2 Source reconstruction of one session
      :link: tutorials_build/2-2_source_reconstruction
      :link-type: doc

      Beamforming and parcellation step by step, to the evoked response of a parcel.

   .. grid-item-card:: 2-3 Source reconstruction of a dataset
      :link: tutorials_build/2-3_source_reconstruction_batch
      :link-type: doc

      The whole pipeline over a dataset, with sign flipping, and the evoked response.

3. Statistics
-------------

General linear modeling of spectra and evoked responses, with covariates, confounds and permutation testing.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: 3-1 The GLM-Spectrum: simulations
      :link: tutorials_build/3-1_glm_spectrum_simulations
      :link-type: doc

      Spectrum estimation and the general linear model behind the GLM-Spectrum, on simulated signals.

   .. grid-item-card:: 3-2 The GLM-Spectrum on MEG data
      :link: tutorials_build/3-2_glm_spectrum_meg
      :link-type: doc

      First-level and group GLM-Spectra of resting-state MEG, with permutation tests.

   .. grid-item-card:: 3-3 Group statistics of evoked responses
      :link: tutorials_build/3-3_group_evoked_statistics
      :link-type: doc

      A GLM per subject and a group GLM on the parcel responses of 16 subjects to faces, with a permutation test.

4. Simultaneous EEG-fMRI
------------------------

The ``semp`` steps remove the gradient and pulse artifacts of EEG recorded in the scanner, and the ICA review runs in the browser.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: 4-1 Removing MR artifacts from EEG-fMRI with SEMP
      :link: tutorials_build/4-1_eeg_fmri_semp
      :link-type: doc

      Gradient and pulse artifact removal, in a config.

   .. grid-item-card:: 4-2 Labeling ICA components in the browser (EEG-fMRI)
      :link: tutorials_build/4-2_eeg_fmri_ica_review
      :link-type: doc

      Reviewing ICA components in a web page and applying the labels.

Datasets
--------

The tutorials download what they need with :py:mod:`osl_ephys.datasets`, into ``~/osl_ephys_data`` (or the folder in the ``OSL_EPHYS_DATA`` environment variable; see :doc:`faq`):

- **Wakeman & Henson (2015)**: MEG of 16 subjects watching famous, unfamiliar and scrambled faces, from `OpenNeuro ds000117 <https://openneuro.org/datasets/ds000117>`_ (the authors' MaxFiltered recordings and the structural MRIs). A recording is about 900 MB; the tutorials use runs of the first three subjects. The group statistics tutorial uses the parcel epochs of all 16, from our `OSL workshop project on OSF <https://osf.io/zxb6c/>`__ (about 450 MB).
- **Cam-CAN**: resting-state MEG spectra of the GLM-Spectrum tutorial, from the `OSL workshop project on OSF <https://osf.io/zxb6c/>`_ (about 730 MB).
- **Nottingham CTF**: two subjects' resting-state CTF recordings, MRIs and headshape points, for the coregistration tutorial, also on OSF (about 200 MB).
- **NATVIEW**: simultaneous EEG-fMRI, from the `NATVIEW project <https://fcon_1000.projects.nitrc.org/indi/retro/nat_view.html>`_ (about 730 MB). The EEG-fMRI tutorials download it themselves.

To download the data of tutorials 1-1 to 3-3 up front (about 4 GB), e.g. before a workshop:

.. code-block:: shell

   osl-ephys download-data --tutorials

Workshops
---------

The `OHBA Methods Group <https://www.psych.ox.ac.uk/research/ohba-analysis-group>`_ organizes teaching workshops for analyzing M/EEG data with osl-ephys and `osl-dynamics <https://osl-dynamics.readthedocs.io>`_. Links to past workshops:

- `2023 (Oxford) and 2025 (Oxford and Yale) OSL workshops <https://osf.io/zxb6c/>`_: slides, notebooks and data
- `2025 OSL workshop, dynamics session <https://github.com/OHBA-analysis/osl-workshop-2025-dynamics>`_
