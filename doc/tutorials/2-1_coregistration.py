"""
Coregistration
==============

To reconstruct sources we need the MEG sensors and the head in the same
coordinate system, but they are measured in different ones:

- **MEG (device) space**: the sensors.
- **Polhemus (head) space**: points on the head digitized before the scan. These
  are the fiducials (nasion, LPA and RPA) and the headshape points, spread over
  the scalp and nose.
- **MRI (native) space**: the subject's structural MRI.
- **MNI space**: the standard brain, to compare subjects.

Coregistration finds the transforms between them. The scanner measures the one
between MEG and Polhemus space, so the one left to find is between Polhemus and
MRI space. osl-ephys does this with RHINO (Registration of Headshapes Including
Nose in osl-ephys), which matches the fiducials in both spaces, then refines the
fit by matching the headshape points to the scalp surface of the MRI.

To use FreeSurfer's surfaces instead, see :ref:`freesurfer-source-recon` in the
FAQ.

.. admonition:: Recording data for a good coregistration

   - **MRI**: include the whole head, with the scalp and nose. MRI operators may
     crop them to gain resolution in the brain.
   - **Headshape points**: more than 200, over the scalp, brow and the rigid part
     of the nose. The scalp is nearly a sphere, so without the nose a fit can be
     rotated and still look good.

The steps are:

1. Downloading the data
2. Extracting the surfaces
3. Coregistration
4. Computing the forward model
5. Running all of it on several subjects

You need FSL as well as osl-ephys: see the :doc:`installation page <../install>`.

1. Downloading the data
***********************

We use resting-state recordings of two subjects from the CTF scanner in
Nottingham, with their headshape points and structural MRIs, from the `OSL
workshop project on OSF <https://osf.io/zxb6c/>`_.
:py:func:`osl_ephys.datasets.osf` downloads them the first time (about 190 MB).
"""

import os
import os.path as op

import mne
import numpy as np

from osl_ephys import datasets, rhino, setup_fsl
from osl_ephys.session import Session

data_dir = op.join(datasets.osf("notts_ctf"), "notts_2subjects")
subjects = ["sub-not001", "sub-not002"]
sessions = [
    {
        "id": subject,
        "subject": subject,
        "preproc_file": op.join(data_dir, subject, f"{subject}_task-resteyesopen_meg_preproc_raw.fif"),
        "smri_file": op.join(data_dir, subject, f"{subject}_T1w.nii.gz"),
    }
    for subject in subjects
]

# Only needed when FSLDIR is not set in your environment: where FSL is installed
setup_fsl("~/fsl")

#%%
# We start with the first subject. A :class:`~osl_ephys.session.Session` holds
# the paths of the files that the steps read and write:

outdir = "./recon"

session = Session(
    outdir=outdir,
    id=subjects[0],
    surfaces_dir=op.join(outdir, "surfaces", subjects[0]),
    preproc_file=sessions[0]["preproc_file"],
)
print(session)

#%%
# 2. Extracting the surfaces
# **************************
#
# :func:`~osl_ephys.rhino.surfaces.extract_surfaces` finds the scalp and skull in the MRI
# with FSL, and registers the MRI to MNI space. It runs once per subject and
# takes a few minutes. Set ``include_nose=True`` only if both the MRI and the
# headshape points include the nose.

rhino.extract_surfaces(sessions[0]["smri_file"], session.surfaces_dir, include_nose=True)

#%%
# Check that the surfaces follow the head, with the nose, in the picture saved as
# ``surfaces.png``, or in FSLeyes:

print(session.surfaces.surfaces_plot_file)
rhino.fsleyes([
    session.surfaces.mri_file,
    session.surfaces.bet_outskin_mesh_file,
    session.surfaces.bet_inskull_mesh_file,
])

#%%
# If they look wrong, check the quality of the MRI and the orientation in its
# header. Next to an MNI brain in FSLeyes, the head should be in about the same
# place and face the same way.
#
# 3. Coregistration
# *****************
#
# RHINO reads the fiducials and headshape points, in mm in Polhemus space, from
# text files in the session's coregistration directory. Most recordings have the
# points in their fif file, and
# :func:`~osl_ephys.rhino.extract_fiducials_and_headshape_from_fif` writes these
# files from it. Here they came as separate text files, so we copy them. The
# function takes a ``dataset`` so that we can also use it as a step of a config
# in section 5:


def copy_polhemus_files(dataset, userargs):
    session = Session.from_dataset(dataset)
    os.makedirs(session.coreg_dir, exist_ok=True)
    for name in ["nasion", "rpa", "lpa", "headshape"]:
        points = np.loadtxt(op.join(data_dir, session.id, "polhemus", f"polhemus_{name}.txt"))
        np.savetxt(getattr(session.coreg, f"head_{name}_file"), points)
    return dataset


copy_polhemus_files({"session_files": session}, {})

#%%
# Now we can coregister. ``use_nose=True`` needs a nose in the surfaces and in
# the headshape points.

rhino.coregister_head_and_mri(session, use_headshape=True, use_nose=True)
print("Coregistration error (mm, rms over the headshape points):", rhino.coreg_rms(session))

#%%
# A small error is not enough: always look at the result. It is saved as
# ``coreg.png``, or can be drawn in a window. We leave out the nose, which is slow to
# draw, so the headshape points on it seem to float:

rhino.plot_coregistration(session, include_nose=False, show=True)

#%%
# - Green surface: the scalp from the MRI
# - Red spheres: the headshape points
# - Pink spheres: the fiducials from the Polhemus
# - Yellow diamonds: the fiducials from the MRI
# - Gray disks with blue arrows: the MEG sensors and their orientations
#
# In a good coregistration the headshape points lie on the scalp, both sets of
# fiducials are in the right places, and the head sits upright inside the
# sensors.
#
# If it is bad:
#
# - check the surfaces (section 2);
# - remove misplaced headshape points (see below);
# - run it again with a higher ``n_init``, the number of starting positions: the
#   fit can get stuck in a wrong one;
# - as a last resort, leave the subject out.
#
# .. _deleting-headshape-points:
#
# Deleting headshape points
# -------------------------
#
# Headshape points recorded away from the scalp pull the fit away from it.
# :func:`~osl_ephys.rhino.delete_headshape_points` shows the points in a window:
# click a point to delete it, press ``w`` to save and ``q`` to close. Rotate the
# view by dragging from a place without points, so as not to delete one.

rhino.delete_headshape_points(session)

# Coregister again, with the points that are left
rhino.coregister_head_and_mri(session, use_headshape=True, use_nose=True)
print("Coregistration error (mm, rms over the headshape points):", rhino.coreg_rms(session))

#%%
# 4. Computing the forward model
# ******************************
#
# The forward model, or lead field, says what each sensor would measure from a
# source at each point in the brain. :func:`~osl_ephys.rhino.forward.forward_model`
# computes it for a grid of points, here 10 mm apart. ``Single Layer`` models the
# head by the inside of the skull, which is enough for MEG.

rhino.forward_model(session, model="Single Layer", gridstep=10)

leadfield = mne.read_forward_solution(session.fwd_model_file)["sol"]["data"]
print("Lead field: {} sensors x {} (3 orientations per grid point)".format(*leadfield.shape))

#%%
# 5. Running all of it on several subjects
# ****************************************
#
# In a config these steps are the ``coreg`` section, and the forward model is the
# first step of ``source_recon``. :func:`~osl_ephys.pipeline.run_batch` runs them
# on every session, with our function in ``extra_funcs``:

from osl_ephys.pipeline import run_batch

config = """
coreg:
  - extract_surfaces: {include_nose: true}
  - copy_polhemus_files: {}
  - coregister: {use_nose: true, use_headshape: true}
source_recon:
  - forward_model: {model: Single Layer, gridstep: 10}
"""

run_batch(config, sessions, outdir, extra_funcs=[copy_polhemus_files])

#%%
# The QC report, ``recon/qc/report.html``, has the coregistration error of each
# session in its table, and tabs with the surfaces, the registration to MNI space
# and the coregistration. Look at the coregistration of every session before
# going on to the :doc:`source reconstruction <2-2_source_reconstruction>`.
