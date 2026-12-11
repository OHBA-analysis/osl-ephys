import os

from osl_ephys.pipeline import run_batch
from osl_ephys.io import Study

if __name__ == "__main__": 
  basedir = "/Users/matsvanes/Data/wakeman_henson"

  # The ICA is fitted with Picard and a fixed random_state, unlike the paper
  # (FastICA with a random start): FastICA did not converge for about a third
  # of the sessions, and its result then changed from run to run even with
  # the same data and seed. Picard converges, and gives the same components
  # every time, so that the analysis (and any list of components labelled
  # by hand) can be reproduced.
  config = """
    meta:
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
    preproc:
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
      - ica_autoreject: {picks: meg, ecgmethod: ctps, eogmethod: correlation,
            eogthreshold: 0.35, apply: False}
      - interpolate_bads: {reset_bads: False}
      """

  # Study utils enables selection of existing paths using various wild cards
  study = Study(os.path.join(basedir, "sub{sub_id}/MEG/run_{run_id}_raw.fif"))

  # The sessions: 6 runs of subjects 1-19, each a dict with an id and its raw file
  sessions = [
    {"id": f"sub{i:03d}-run{j:02d}", "raw_file": study.get(sub_id=f"{i:03d}", run_id=f"{j:02d}")[0]}
    for i in range(1, 20)
    for j in range(1, 7)
  ]
  print("Found {} sessions:".format(len(sessions)))

  # The output directory. Each stage writes to its own folder in it: the
  # preprocessed data, ICA and events to processed/preproc/<id>/, the logs to
  # processed/logs/preproc/ and the QC report to processed/qc/report.html
  outdir = os.path.join(basedir, "processed")

  run_batch(
    config,
    sessions,
    outdir,
    n_workers=6,
    random_seed=2280431064,
  )