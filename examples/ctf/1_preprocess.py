"""Preprocess the recordings."""

from osl_ephys.pipeline import run_batch
from sessions import sessions

# The EOG and ECG channel names differ between sites (these are those of the
# MNI recordings in OMEGA): set yours here
config = """
preproc:
  - set_channel_types: {ECG: ecg, VEOG: eog, HEOG: eog}
  - filter: {l_freq: 0.5, h_freq: 125, method: iir, iir_params: {order: 5, ftype: butter}}
  - notch_filter: {freqs: 50 100 150}
  - resample: {sfreq: 250}
  - bad_segments: {segment_len: 500, picks: mag, ref_meg: false}
  - bad_segments: {segment_len: 500, picks: mag, ref_meg: false, mode: diff}
  - bad_channels: {picks: mag, ref_meg: false}
  - ica_raw: {picks: mag, n_components: 40, method: picard,
              fit_params: {ortho: false, extended: true}, random_state: 42}
  - ica_autoreject: {apply: false}
"""

if __name__ == "__main__":
    run_batch(config, sessions, "data", n_workers=4)
