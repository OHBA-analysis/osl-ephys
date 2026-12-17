:html_theme.sidebar_secondary.remove:

.. rst-class:: home-page

OSL Electrophysiology Toolbox
=============================

.. raw:: html

   <div class="institution-logos">
     <a href="https://www.oxcin.ox.ac.uk/about/our-locations/OHBA"><img src="https://raw.githubusercontent.com/OHBA-analysis/osl-files/main/docs/logo/ohba-logo.png" alt="OHBA"></a>
     <a href="https://www.oxcin.ox.ac.uk"><img src="https://raw.githubusercontent.com/OHBA-analysis/osl-files/main/docs/logo/oxcin-logo.png" alt="Oxford Centre for Integrative Neuroimaging"></a>
   </div>

.. rst-class:: lead

   A Python toolbox for analyzing electrophysiological data (MEG, EEG and OPM), from the raw recording to parcellated source-space time courses: one config for the whole pipeline, run in parallel over a dataset, with a quality control report and a record of how every file was made. It builds on `MNE-Python <https://mne.tools>`_.

.. grid:: 1 2 3 3
   :gutter: 3

   .. grid-item-card:: :octicon:`download` Install
      :link: install
      :link-type: doc

      Install from PyPI into a conda environment, and run the pipeline on a test recording.

   .. grid-item-card:: :octicon:`rocket` Getting Started
      :link: getting_started
      :link-type: doc

      A quick introduction: what the toolbox does, a typical workflow and a short example.

   .. grid-item-card:: :octicon:`history` Coming from osl-ephys 2
      :link: coming_from_v2
      :link-type: doc

      What changed in version 3, and how to move a version 2 analysis to it.

   .. grid-item-card:: :octicon:`workflow` How the Pipeline Works
      :link: pipeline
      :link-type: doc

      The sessions, the config and its stages, what each stage reads and writes, and the report.

   .. grid-item-card:: :octicon:`mortar-board` Tutorials
      :link: tutorials
      :link-type: doc

      Preprocessing, source reconstruction and statistics on real data, as scripts and notebooks you can download.

   .. grid-item-card:: :octicon:`apps` Parcellations
      :link: parcellations/index
      :link-type: doc

      The brain parcellations available in osl-ephys, with labels, MNI coordinates and pictures.

   .. grid-item-card:: :octicon:`question` FAQ
      :link: faq
      :link-type: doc

      Common questions on the config, preprocessing, coregistration, source reconstruction and parcellation.

   .. grid-item-card:: :octicon:`code` API Reference
      :link: autoapi/osl_ephys/index
      :link-type: doc

      Every module, class and function, with its parameters.

   .. grid-item-card:: :octicon:`git-pull-request` Contributing
      :link: contributing
      :link-type: doc

      Reporting bugs, proposing changes, and the conventions of the code.

If you find this toolbox useful, please cite:

   van Es, M. W. J., Gohil, C., Quinn, A. J., & Woolrich, M. W. (2025). `osl-ephys: a Python toolbox for the analysis of electrophysiology data <https://doi.org/10.3389/fnins.2025.1522675>`_. *Frontiers in Neuroscience*, 19, 1522675.

and the version of the software you used, archived on `Zenodo <https://doi.org/10.5281/zenodo.23543782>`_. osl-ephys builds on `MNE-Python <https://mne.tools>`_, and the source reconstruction on `FSL <https://fsl.fmrib.ox.ac.uk/fsl>`_; please cite those packages as well when you use them.

osl-ephys is developed by the Oxford Centre for Human Brain Activity (OHBA) Methods Group at the University of Oxford (`group website <https://www.psych.ox.ac.uk/research/ohba-analysis-group>`_). To request a feature or report a bug, open an issue on `GitHub <https://github.com/OHBA-analysis/osl-ephys/issues>`_.

.. toctree::
   :hidden:

   Install <install>
   Getting Started <getting_started>
   How the Pipeline Works <pipeline>
   Tutorials <tutorials>
   FAQ <faq>
   Contributing <contributing>
   API Reference <autoapi/osl_ephys/index>
