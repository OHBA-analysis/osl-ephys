Installation
============

osl-ephys is on `PyPI <https://pypi.org/project/osl-ephys>`_ and needs Python 3.10 or newer. It runs on Linux and macOS; on Windows, install it inside `Ubuntu on WSL <https://ubuntu.com/wsl>`_ and follow the Linux instructions, as extracting the head surfaces from a structural MRI needs FSL, which has no Windows version. We recommend installing osl-ephys into its own conda environment.

In short: create a conda environment from the file for your platform (or ``pip install osl-ephys`` into an empty one), run ``osl-ephys check``, and install FSL if you will source reconstruct with subjects' MRIs.

Conda environment (recommended)
-------------------------------

The `envs <https://github.com/OHBA-analysis/osl-ephys/tree/main/envs>`_ directory of the repository has an environment file per platform (if you do not already have conda, `Miniforge <https://conda-forge.org/download/>`_ provides :code:`conda` and :code:`mamba`):

================== ================================= ====================================
Platform           Machine                           Environment file
================== ================================= ====================================
``linux-64``       Linux on x86-64, including        ``linux-64.yml``
                   servers without a display
``linux-aarch64``  Linux on ARM64                    ``linux-aarch64.yml``
``osx-64``         Intel Mac                         ``osx-64.yml``
``osx-arm64``      Apple silicon Mac                 ``osx-arm64.yml``
================== ================================= ====================================

Then download the file and create the environment from it. This fills your platform in for you:

.. code::

    platform=$(conda info | awk '/platform/ {print $3}')
    curl -LO "https://raw.githubusercontent.com/OHBA-analysis/osl-ephys/main/envs/$platform.yml"
    mamba env create -f "$platform.yml"
    conda activate osle
    rm "$platform.yml"

Activate the environment with :code:`conda activate osle` in every new terminal. If that fails with a :code:`conda init` error inside a job on a cluster, use :code:`source activate osle` instead.

Check the installation with :code:`osl-ephys check`, which imports the package, reports the versions of its main dependencies and runs a short preprocessing chain on a test recording.

Pip installation
----------------

Alternatively, install everything from PyPI into an empty conda environment:

.. code::

    conda create -n osle python=3.12
    conda activate osle
    pip install osl-ephys

Every dependency ships wheels, so this works on every platform. Prefer the environment files if a compiled dependency gives trouble, e.g. Qt not finding its platform plugin.

BIDS datasets (optional)
------------------------

Reading BIDS datasets (:func:`~osl_ephys.pipeline.load_bids`) needs the optional dependency `mne-bids <https://mne.tools/mne-bids>`_, a small pure-Python package that only needs MNE-Python, NumPy and SciPy. Install osl-ephys with it, or add it later:

.. code-block:: shell

    pip install "osl-ephys[bids]"
    # or: conda install -c conda-forge mne-bids

FSL and FreeSurfer
------------------

Extracting the head surfaces from a subject's structural MRI (the ``extract_surfaces`` step) needs `FSL <https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/FslInstallation>`_, and the surface-based route (``recon_all``) needs `FreeSurfer <https://surfer.nmr.mgh.harvard.edu/fswiki/DownloadAndInstall>`_. Nothing else does: preprocessing, and source reconstruction of sessions without an MRI, which use the MNI152 template surfaces, run without either. osl-ephys finds FSL at ``$FSLDIR`` or in the usual places; :func:`osl_ephys.setup_fsl <osl_ephys.rhino.setup_fsl>` points it elsewhere.

Headless Linux servers
----------------------

The standard VTK needs a display for the 3D coregistration plots. On Linux x86-64, :code:`linux-64.yml` installs the software-rendering (OSMesa) build of VTK from conda-forge, as the conda package of osl-dynamics does, so the plots render on servers and clusters without a display; set :code:`PYVISTA_OFF_SCREEN=true` in the environment there. This build saves the plots to image files but cannot open interactive 3D windows, so pass :code:`display=False` (the default) to the plotting functions.

conda-forge has no OSMesa build for ARM Linux, so on an ARM server without a display run osl-ephys under :code:`xvfb-run`, which the Linux distribution's package manager provides.

With a pip installation, swap in the software-rendering wheel instead:

.. code::

    pip uninstall vtk
    pip install --extra-index-url https://wheels.vtk.org vtk-osmesa

Or keep the standard VTK and run osl-ephys under :code:`xvfb-run`.

A first run
-----------

The test recordings in `osl-files <https://github.com/OHBA-analysis/osl-files/tree/main/test_data>`_ (a few MB each, downloaded on first use) let you run the whole pipeline in a couple of minutes, without FSL or an MRI. Save this as ``first_run.py`` and run it:

.. code-block:: python

   from osl_ephys import files
   from osl_ephys.pipeline import run_batch

   config = """
   preproc:
     - filter: {l_freq: 1, h_freq: 45}
     - resample: {sfreq: 100}
     - bad_segments: {picks: mag}
     - bad_channels: {picks: mag}
   coreg:
     - extract_fiducials_and_headshape: {}
     - coregister: {use_nose: false, allow_mri_scaling: true}
   source_recon:
     - forward_model: {model: Single Layer, gridstep: 10}
   parcellation:
     - beamform_and_parcellate:
         chantypes: [mag, grad]
         rank: {meg: 60}
         parcellation_file: atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz
         orthogonalization: symmetric
   """

   sessions = [{"id": "elekta", "subject": "sub-01", "raw_file": files.test_data.elekta}]

   if __name__ == "__main__":
       run_batch(config, sessions, "first_run", n_workers=1)

Then open ``first_run/qc/report.html`` in a browser. The parcel time courses are in ``first_run/parcellation/elekta/``. The data files a config needs (parcellations, the MNI152 surfaces) are downloaded on first use and cached; ``osl-ephys download-data`` fetches them all, for a machine that will be offline.

Install the latest development code (optional)
----------------------------------------------

You should only need to do this if you need a feature or fix that has not been released yet.

In the :code:`osle` environment created above, install the latest development version from the `GitHub repository <https://github.com/OHBA-analysis/osl-ephys>`_ with:

.. code::

    pip install git+https://github.com/OHBA-analysis/osl-ephys.git

Copy the source code (optional)
-------------------------------

To work on osl-ephys itself, install a local copy of the source code (`GitHub repository <https://github.com/OHBA-analysis/osl-ephys>`_) into the :code:`osle` environment:

.. code::

    git clone https://github.com/OHBA-analysis/osl-ephys.git
    cd osl-ephys
    pip install -e .

Now you can run osl-ephys with your own local changes to the code.

Removing osl-ephys
------------------

To remove osl-ephys simply delete the environment:

::

    conda env remove -n osle

The downloaded data files are cached separately, and can be removed with:

::

    rm -rf ~/.cache/osl-files        # linux
    rm -rf ~/Library/Caches/osl-files  # macOS
