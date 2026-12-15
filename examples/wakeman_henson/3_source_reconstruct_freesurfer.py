"""Surface forward model, minimum norm and the aparc parcellation.

The alternative to 3_source_reconstruct.py after 2_coregister_freesurfer.py:
eLORETA on a surface source space, with one time course per aparc label.
The stages are named, so that they write to their own folders and use the
FreeSurfer coregistration (the latest coreg stage before them): the forward
model and inverse operator in data/fssource/<id>, the parcel time courses
in data/fsparc/<id>/<id>_atlas-aparc_desc-eloreta_parc-raw.fif (eloreta:
the inverse method).
"""

from osl_ephys.pipeline import run_batch
from osl_ephys.source_recon import setup_freesurfer
from sessions import sessions

setup_freesurfer("/Applications/freesurfer/7.4.1")

config = """
- source_recon:
    name: fssource
    steps:
      - forward_model: {spacing: oct6, ico: 5}
      - minimum_norm: {chantypes: [mag, grad], rank: {meg: 60}, loose: 0.2, depth: 0.8}
- parcellation:
    name: fsparc
    steps:
      - parcellate:
          source_method: minimum_norm
          inverse_method: eLORETA
          lambda2: 0.1
          parcellation_file: aparc
          method: pca_flip
"""

if __name__ == "__main__":
    run_batch(
        config, sessions, "data", n_workers=4, surface_extraction_method="freesurfer"
    )
