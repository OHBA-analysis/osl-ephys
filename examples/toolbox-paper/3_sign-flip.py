import os

from osl_ephys.pipeline import run_batch

if __name__ == "__main__":
  basedir = "/Users/matsvanes/Data/wakeman_henson"

  # The template is the session whose time-embedded covariance correlates best
  # with the others' on average, and every session is flipped to match it.
  # The paper picked the template with find_template_subject and ran a
  # random search (n_init, n_iter, max_flips); in this version both are
  # replaced by a deterministic search. Add `template: <id>` to pin the
  # template session.
  config = """
    group:
      - sign_flip: {n_embeddings: 15, standardize: True}
    """

  # The sessions: the parcel time courses that 2_source-reconstruct.py wrote
  # are read. The subject is not needed for the sign flip, but the QC report
  # is rebuilt from these sessions and finds each subject's surfaces by it
  sessions = [
    {"id": f"sub{i:03d}-run{j:02d}", "subject": f"sub{i:03d}"}
    for i in range(1, 20)
    for j in range(1, 7)
  ]

  # The sign-flipped data is written next to the parcel time courses, with
  # Sflip in its name:
  # processed/parcellation/<id>/<id>_atlas-Glasser52_desc-lcmvOrthSflip_parc-raw.fif
  outdir = os.path.join(basedir, "processed")

  run_batch(config, sessions, outdir)
