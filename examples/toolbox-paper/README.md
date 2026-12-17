# The analysis of the osl-ephys toolbox paper

The analysis of the osl-ephys toolbox paper (van Es et al., 2025,
https://doi.org/10.3389/fnins.2025.1522675) on the face recognition dataset
of Wakeman and Henson: 16 subjects and 6 runs each, from OpenNeuro ds000117
(https://openneuro.org/datasets/ds000117/versions/1.1.0). `sessions.py`
downloads the authors' MaxFiltered recordings and the structural MRIs with
`osl_ephys.datasets` the first time it runs (about 85 GB, to
`OSL_EPHYS_DATA` or `~/osl_ephys_data`). Install FSL. The scripts run in the
order they appear in the paper:

1. `1_preprocess.py`: events, filtering, downsampling, bad segments and
   channels, and an ICA whose components are labeled by the EOG
   (correlation) and the ECG (cross-trial phase statistics) but not yet
   removed. Check the labels in the QC report,
   refine them by hand where needed (`osl-ephys ica review data <id>`),
   then remove them with `osl-ephys ica apply data`. `sub-07_run-03` needs
   it: its horizontal EOG is noisy, so most of its components are labeled.
2. `2_coregister.py`: surfaces and coregistration.
3. `3_source_reconstruct.py`: the forward model, beamforming and
   parcellation with the 52-parcel Glasser atlas.
4. `4_sign_flip.py`: the dipole sign ambiguity across sessions.
5. `5_stats.py`: a GLM per session on the epoched parcel time courses
   (famous, unfamiliar and scrambled faces) and a group GLM with a
   max-statistic permutation test of the mean response, as two named
   stages (`stats` and `groupstats`) in the same output directory.

`full_pipeline.py` has the same steps as one config, run in one go into
`data_full`. It removes the labeled ICA components without a check, except in
the sessions you list as reviewed, whose data it takes from `data`.

Scripts 1 to 5 write to `data`, each stage to its own folder: e.g. the
preprocessed data in `data/preproc/<id>/`, the parcel time courses in
`data/parcellation/<id>/`, the first-level GLMs in `data/stats/<id>/` and
the group GLM in `data/groupstats/`. The QC report is
`data/qc/report.html`.

`2_coregister_freesurfer.py` and `3_source_reconstruct_freesurfer.py`
are the surface-based alternative to steps 2 and 3: FreeSurfer's
recon-all and watershed BEM, MNE-Python's coregistration, then a surface
forward model, minimum norm and the aparc parcellation. They need FreeSurfer,
and recon-all takes hours per subject. Their stages are named (`fscoreg`,
`fssource`, `fsparc`), so both routes can be run into the same `data`;
`4_sign_flip.py` and `5_stats.py` use whichever parcellation ran last.

These scripts do not reproduce the paper's results exactly:

- The paper used the 19 subjects of the older openfMRI release of the dataset
  (numbered differently, and without MaxFilter), and refined the ICA labels
  by hand in eight sessions.
- The paper fitted the ICA with FastICA, which did not converge for about a
  third of its sessions and then gave different components in each run. Picard
  converges, and gives the same components every time.
- The paper found the heart components by their correlation with the ECG. With
  an automatic threshold this also removed components that barely correlated
  with it.
- osl-ephys 3 chooses the template of the sign flipping differently, and some
  steps have other defaults.

The scripts the paper was made with, for osl-ephys 2.4, are in
[version 2.4.0](https://github.com/OHBA-analysis/osl-ephys/tree/v2.4.0/examples/toolbox-paper).
