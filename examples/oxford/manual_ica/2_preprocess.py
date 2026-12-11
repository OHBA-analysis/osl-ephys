"""Preprocess the maxfiltered recordings.

The sessions run in parallel, n_workers at a time; use fewer than half the
CPUs of the computer. Each session's log is in data/logs/maxfilter (named
after the first stage of the run), the preprocessed data in
data/preproc/<id>, and the QC report in data/qc/report.html. The ICA
components are labelled but not removed; 3_review_ica.py does that.
"""

from osl_ephys.pipeline import run_batch
from sessions import sessions

config = """
maxfilter:
  - maxfilter: {maxpath: /neuro/bin/util/maxfilter, scanner: Neo, mode: multistage, tsss: true, headpos: true, movecomp: true}
preproc:
  - filter: {l_freq: 0.5, h_freq: 125, method: iir, iir_params: {order: 5, ftype: butter}}
  - notch_filter: {freqs: 50 100}
  - resample: {sfreq: 250}
  - bad_segments: {segment_len: 500, picks: mag}
  - bad_segments: {segment_len: 500, picks: grad}
  - bad_segments: {segment_len: 500, picks: mag, mode: diff}
  - bad_segments: {segment_len: 500, picks: grad, mode: diff}
  - bad_channels: {picks: mag}
  - bad_channels: {picks: grad}
  - ica_raw: {picks: meg, n_components: 40}
  - ica_autoreject: {ecgmethod: correlation, eogthreshold: auto, apply: false}
  - interpolate_bads: {}
"""

if __name__ == "__main__":
    # The maxfilter section is skipped for sessions whose maxfiltered file exists
    run_batch(config, sessions, "data", n_workers=4)
