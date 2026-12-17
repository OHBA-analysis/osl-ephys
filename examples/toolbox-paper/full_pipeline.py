"""Scripts 1 to 5 as one config, run in one go.

Each session is preprocessed, coregistered, source reconstructed and
parcellated; then the sign flip runs on all the sessions together, then each
session's GLM (stats), then the group GLM (groupstats). It writes to a
directory of its own, data_full, with one report of the whole analysis in
data_full/qc/report.html.

The labeled ICA components are removed straight away, without a check. For
the sessions in reviewed, the preprocessed data of 1_preprocess.py is used
instead, after you have refined their labels and removed the components.
sub-07_run-03 needs this: an EOG channel is noisy, and most of its components
are labeled.
"""

from osl_ephys.pipeline import run_batch
from sessions import sessions

# E.g. ["sub-07_run-03"]
reviewed = []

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
    - interpolate_bads: {reset_bads: false}
- coreg:
    - extract_surfaces: {include_nose: false}
    - extract_fiducials_and_headshape: {}
    - remove_stray_headshape_points: {nose: true, neck: false, far: false}
    - coregister: {use_nose: false, use_headshape: true}
- source_recon:
    - forward_model: {model: Single Layer}
    - beamform: {chantypes: [mag, grad], rank: {meg: 60}, frequency_range: [1, 45]}
- parcellation:
    - parcellate:
        parcellation_file: atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz
        orthogonalization: symmetric
- group:
    - sign_flip: {n_embeddings: 15, standardize: true}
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
      - glm_permutations: {method: epochs, type: max, contrast: Mean, nperms: 1000, threshold: 99, tmin: 0.05, tmax: 0.3}
"""

if __name__ == "__main__":
    for session in sessions:
        if session["id"] in reviewed:
            # The preprocessing is skipped, as its output exists already (so do
            # not run this with overwrite=True)
            session["preproc_file"] = "data/preproc/{id}/{id}_preproc-raw.fif".format(
                **session
            )
    run_batch(config, sessions, "data_full", n_workers=16)
