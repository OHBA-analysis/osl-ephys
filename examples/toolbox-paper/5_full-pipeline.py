import os

from osl_ephys.pipeline import run_batch
from osl_ephys.io import Study
from osl_ephys.rhino import setup_fsl

# FSL needs to be installed (setup_fsl does not expand "~", hence expanduser)
setup_fsl(os.path.expanduser("~/fsl"))

if __name__ == "__main__":
  basedir = "/Users/matsvanes/Data/wakeman_henson"

  # The whole analysis of scripts 1-4 as one config: a list of stages that run
  # in order. Each session runs the preprocessing, coregistration, source
  # reconstruction and parcellation; then the sign flip runs on all sessions
  # together; then each session's first-level GLM (the stage named stats);
  # then the group GLM (groupstats). The QC report covers all of it.
  #
  # Unlike 1_preprocessing.py, the ICA components that the ECG (CTPS) and EOG
  # (correlation) detection flags are removed straight away.
  # The ICA is fitted with Picard and a fixed random_state, unlike the paper
  # (FastICA with a random start): FastICA did not converge for about a third
  # of the sessions, and its result then changed from run to run even with
  # the same data and seed. Picard converges, and gives the same components
  # every time, so that the analysis (and any list of components labelled
  # by hand) can be reproduced.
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
      - find_events: {min_duration: 0.005}
      - set_channel_types: {EEG061: eog, EEG062: eog, EEG063: ecg}
      - filter: {l_freq: 0.5, h_freq: 125, method: iir, iir_params: {order: 5, ftype: butter}}
      - notch_filter: {freqs: 50 100}
      - resample: {sfreq: 250}
      - bad_segments: {segment_len: 500, picks: mag}
      - bad_segments: {segment_len: 500, picks: grad}
      - bad_segments: {segment_len: 500, picks: mag, mode: diff}
      - bad_segments: {segment_len: 500, picks: grad, mode: diff}
      - bad_channels: {picks: mag, significance_level: 0.1}
      - bad_channels: {picks: grad, significance_level: 0.1}
      - ica_raw: {picks: meg, n_components: 40, method: picard, random_state: 42}
      - ica_autoreject: {picks: meg, ecgmethod: ctps, eogmethod: correlation, eogthreshold: 0.35}
      - interpolate_bads: {reset_bads: False}
    - coreg:
      - extract_surfaces: {include_nose: False}
      - extract_fiducials_and_headshape: {}
      - remove_stray_headshape_points: {nose: True, neck: False, far: False}
      - coregister: {use_nose: False, use_headshape: True}
    - source_recon:
      - forward_model: {model: Single Layer}
      - beamform: {chantypes: [mag, grad], rank: {meg: 60}, frequency_range: [1, 45]}
    - parcellation:
      - parcellate:
          parcellation_file: atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz
          orthogonalisation: symmetric
    - group:
      - sign_flip: {n_embeddings: 15, standardize: True}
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

  # The recordings and the structural MRI of each subject
  raw = Study(os.path.join(basedir, "sub{sub_id}/MEG/run_{run_id}_raw.fif"))
  smri = Study(os.path.join(basedir, "sub{sub_id}/anatomy/highres001.nii.gz"))

  # Sessions whose ICA components were labelled by hand (see the README) keep
  # that cleaned data: their preproc_file is the preprocessed data of
  # 1_preprocessing.py after the review, which the preprocessing then skips
  # because it exists. Leave the list empty to clean every session
  # automatically. (Do not pass overwrite=True with this list: it would
  # preprocess these sessions again into those files.)
  reviewed = ["sub001-run04", "sub008-run03", "sub019-run01", "sub019-run03", "sub019-run05", "sub019-run06"]
  stepwise_dir = os.path.join(basedir, "processed")

  sessions = []
  for i in range(1, 20):
    for j in range(1, 7):
      id_ = f"sub{i:03d}-run{j:02d}"
      session = {
        "id": id_,
        "subject": f"sub{i:03d}",
        "raw_file": raw.get(sub_id=f"{i:03d}", run_id=f"{j:02d}")[0],
        "smri_file": smri.get(sub_id=f"{i:03d}")[0],
      }
      if id_ in reviewed:
        session["preproc_file"] = os.path.join(stepwise_dir, "preproc", id_, f"{id_}_preproc-raw.fif")
      sessions.append(session)

  # An output directory of its own: in processed/, the stages of scripts 1-4
  # are already recorded, with other steps. Each stage writes to its own
  # folder in it (processed_full/preproc/<id>/, .../parcellation/<id>/,
  # .../stats/<id>/, .../groupstats/), and the QC report is
  # processed_full/qc/report.html
  outdir = os.path.join(basedir, "processed_full")

  run_batch(
    config,
    sessions,
    outdir,
    n_workers=4,
    random_seed=2280431064,
  )
