import os

from osl_ephys.pipeline import run_batch
from osl_ephys.io import Study
from osl_ephys.rhino import setup_fsl

# FSL needs to be installed (setup_fsl does not expand "~", hence expanduser)
setup_fsl(os.path.expanduser("~/fsl"))

if __name__ == "__main__":
  basedir = "/Users/matsvanes/Data/wakeman_henson"

  # The headshape points on the nose are removed before the coregistration,
  # which does not use the nose (the paper's custom fix_headshape_points
  # function is now the remove_stray_headshape_points step). The surfaces
  # are extracted once per subject and shared by its six runs.
  config = """
    coreg:
      - extract_surfaces: {include_nose: False}
      - extract_fiducials_and_headshape: {}
      - remove_stray_headshape_points: {nose: True, neck: False, far: False}
      - coregister: {use_nose: False, use_headshape: True}
    source_recon:
      - forward_model: {model: Single Layer}
      - beamform: {chantypes: [mag, grad], rank: {meg: 60}, frequency_range: [1, 45]}
    parcellation:
      - parcellate:
          parcellation_file: atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz
          orthogonalisation: symmetric
    """

  # The structural MRI of each subject
  smri = Study(os.path.join(basedir, "sub{sub_id}/anatomy/highres001.nii.gz"))

  # The sessions: the ids of 1_preprocessing.py, with the subject they belong
  # to and its structural MRI. The preprocessed data is read from
  # processed/preproc/<id>/<id>_preproc-raw.fif
  sessions = [
    {
      "id": f"sub{i:03d}-run{j:02d}",
      "subject": f"sub{i:03d}",
      "smri_file": smri.get(sub_id=f"{i:03d}")[0],
    }
    for i in range(1, 20)
    for j in range(1, 7)
  ]

  # Each stage writes to its own folder: the surfaces to
  # processed/coreg/surfaces/<subject>/, the coregistration to
  # processed/coreg/<id>/, the forward model and filters to
  # processed/source_recon/<id>/ and the parcel time courses to
  # processed/parcellation/<id>/<id>_atlas-Glasser52_desc-lcmvOrth_parc-raw.fif
  outdir = os.path.join(basedir, "processed")

  run_batch(
    config,
    sessions,
    outdir,
    n_workers=6,
    random_seed=1392754308,
  )
