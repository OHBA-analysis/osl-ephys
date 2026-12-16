Tutorials
=========

The tutorials walk through each stage of an osl-ephys analysis on real data, with the `Wakeman & Henson (2015) <https://www.nature.com/articles/sdata20151>`_ multimodal faces dataset. Each tutorial can be downloaded as a Python script or Jupyter notebook from the links at the bottom of its page.

If you are new to osl-ephys, start with :doc:`Getting Started <getting_started>`, then follow the tutorials in order. Example scripts for each scanner type, the pipelines used at OHBA and the analysis of the toolbox paper are in the `examples directory <https://github.com/OHBA-analysis/osl-ephys/tree/main/examples>`_ of the repository.

.. toctree::
   :hidden:

   tutorials_build/index

Preprocessing
-------------

From the raw recording to clean sensor data: filtering, bad segments and channels, ICA, epoching, and running it all from a config over a dataset.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Manual preprocessing
      :link: tutorials_build/preprocessing_manual
      :link-type: doc

      The steps one by one in Python, with MNE-Python and osl-ephys.

   .. grid-item-card:: Automatic preprocessing
      :link: tutorials_build/preprocessing_automatic
      :link-type: doc

      The same steps as a config, run on one session.

   .. grid-item-card:: Batch preprocessing
      :link: tutorials_build/preprocessing_batch
      :link-type: doc

      A config over a dataset, in parallel, with a log per session and the report.

   .. grid-item-card:: Removing eye and heart artifacts with ICA
      :link: tutorials_build/preprocessing_ica
      :link-type: doc

      Choosing the number of components, finding the artifacts, what they look like, and checking the result.

Simultaneous EEG-fMRI
---------------------

The ``semp`` steps remove the gradient and pulse artifacts of EEG recorded in the scanner, and the ICA review runs in the browser.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Preprocessing EEG-fMRI with SEMP
      :link: tutorials_build/preprocessing_eeg-fmri
      :link-type: doc

      Gradient and pulse artifact removal, in a config.

   .. grid-item-card:: Manual ICA review
      :link: tutorials_build/preprocessing_manual-ica
      :link-type: doc

      Labeling ICA components in the browser and applying the review.

Source Reconstruction
---------------------

From preprocessed sensor data to parcel time courses: coregistration, forward modeling, beamforming and parcellation, for one subject and for a group.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Coregistration
      :link: tutorials_build/source-recon_coreg
      :link-type: doc

      Surfaces from the MRI, the head shape points, and checking the coregistration.

   .. grid-item-card:: Deleting headshape points
      :link: tutorials_build/source-recon_deleting-headshape-points
      :link-type: doc

      Removing stray points before the coregistration.

   .. grid-item-card:: Single subject source reconstruction
      :link: tutorials_build/source-recon_subject
      :link-type: doc

      Forward model, beamformer and parcellation of one subject.

   .. grid-item-card:: Group analysis of source-space data
      :link: tutorials_build/source-recon_batch
      :link-type: doc

      The whole pipeline over a dataset, sign flipping, and a group GLM.

Statistics
----------

General linear modeling of spectra and epochs, with permutation testing.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Spectrum estimation with GLMs
      :link: tutorials_build/glm_simulation
      :link-type: doc

      Simulations and the general linear model behind GLM-Spectrum (:doc:`solution <tutorials_build/glm_simulation_solution>`).

   .. grid-item-card:: GLM-Spectrum with MEG data
      :link: tutorials_build/glm_sensor
      :link-type: doc

      Spectra, covariates and permutation tests on sensor data (:doc:`solution <tutorials_build/glm_sensor_solution>`).

Workshops
---------

The `OHBA Methods Group <https://www.psych.ox.ac.uk/research/ohba-analysis-group>`_ organizes teaching workshops for analyzing M/EEG data with osl-ephys and `osl-dynamics <https://osl-dynamics.readthedocs.io>`_. Links to past workshops:

- `2023 OSL workshop <https://osf.io/zxb6c/>`_
- `2025 OSL workshop <https://github.com/OHBA-analysis/osl-workshop-2025-dynamics>`_
