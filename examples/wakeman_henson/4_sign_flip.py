"""Align the sign of each parcel time course across sessions.

Writes the result next to the parcel time courses, with Sflip in its
name: data/parcellation/<id>/<id>_atlas-Glasser52_desc-lcmvOrthSflip_parc-raw.fif.
After the FreeSurfer route the estimator in the name is eloreta
(<id>_atlas-aparc_desc-eloretaSflip_parc-raw.fif).
"""

from osl_ephys.pipeline import run_batch
from sessions import sessions

config = """
group:
  - sign_flip: {n_embeddings: 15, standardize: true}
"""

if __name__ == "__main__":
    run_batch(config, sessions, "data")
