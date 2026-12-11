import os

from osl_ephys.pipeline import run_batch

if __name__ == "__main__":
  basedir = "/Users/matsvanes/Data/wakeman_henson"
  proc_dir = os.path.join(basedir, "processed")

  # Two stages, added to the pipeline in processed/ and named so that their
  # outputs are easy to find:
  # - stats: each session is epoched around the face presentations and a GLM
  #   fitted with one regressor per face type. It reads the latest data the
  #   stages before it wrote for the session: the sign-flipped parcel time
  #   courses. The events are found again on the stim channel that the
  #   parcellated data carries. The epochs keep only the parcel channels,
  #   baseline-corrected over -0.2 to 0 s.
  # - groupstats: a GLM over the sessions with one regressor per subject, and
  #   a max-statistic permutation test of the mean response between 50 and
  #   300 ms.
  config = """
    - meta:
        event_codes:
          famous/first: 5
          famous/immediate: 6
          famous/last: 7
          unfamiliar/first: 13
          unfamiliar/immediate: 14
          unfamiliar/last: 15
          scrambled/first: 17
          scrambled/immediate: 18
          scrambled/last: 19
    - preproc:
        name: stats
        steps:
          - find_events: {min_duration: 0.005}
          - epochs: {tmin: -0.2, tmax: 0.3}
          - glm_add_regressor: {name: famous, rtype: Categorical, codes: [5 6 7]}
          - glm_add_regressor: {name: unfamiliar, rtype: Categorical, codes: [13 14 15]}
          - glm_add_regressor: {name: scrambled, rtype: Categorical, codes: [17 18 19]}
          - glm_add_contrast: {name: Mean, values: {famous: 1/3, unfamiliar: 1/3, scrambled: 1/3}}
          - glm_add_contrast: {name: Faces-Scrambled, values: {famous: 1, unfamiliar: 1, scrambled: -2}}
          - glm_fit: {method: epochs}
    - group:
        name: groupstats
        steps:
          - glm_add_regressor: {name: Subject, rtype: Categorical, key: subject, codes: unique}
          - glm_add_contrast: {name: Mean, values: unique, key: subject}
          - glm_fit: {method: epochs}
          - glm_permutations: {method: epochs, type: max, contrast: Mean, nperms: 1000,
              threshold: 99, tmin: 0.05, tmax: 0.3}
    """

  # The sessions, with the subject the group GLM needs
  sessions = [
    {"id": f"sub{i:03d}-run{j:02d}", "subject": f"sub{i:03d}"}
    for i in range(1, 20)
    for j in range(1, 7)
  ]

  # The first-level GLMs go to processed/stats/<id>/<id>_glm.pkl, the group
  # results and their figures to processed/groupstats/
  run_batch(
    config,
    sessions,
    proc_dir,
    n_workers=6,
  )
