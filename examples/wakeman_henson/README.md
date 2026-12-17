# Wakeman-Henson face recognition dataset

The analysis of the osl-ephys toolbox paper (van Es et al., 2025,
https://doi.org/10.3389/fnins.2025.1522675) on the face recognition dataset
of Wakeman and Henson: 16 subjects and 6 runs each, from OpenNeuro ds000117
(https://openneuro.org/datasets/ds000117/versions/1.1.0). `sessions.py`
downloads the authors' MaxFiltered recordings and the structural MRIs with
`osl_ephys.datasets` the first time it runs (about 85 GB, to
`OSL_EPHYS_DATA` or `~/osl_ephys_data`). Install FSL. The scripts run in the
order they appear in the paper:

1. `1_preprocess.py`: events, filtering, downsampling, bad segments and
   channels, and an ICA whose components are labeled by the EOG and ECG
   correlation but not yet removed. Check the labels in the QC report,
   refine them by hand where needed (`osl-ephys ica review data <id>`),
   then remove them with `osl-ephys ica apply data`.
2. `2_coregister.py`: surfaces and coregistration.
3. `3_source_reconstruct.py`: the forward model, beamforming and
   parcellation with the 52-parcel Glasser atlas.
4. `4_sign_flip.py`: the dipole sign ambiguity across sessions.
5. `5_stats.py`: a GLM per session on the epoched parcel time courses
   (famous, unfamiliar and scrambled faces) and a group GLM with a
   max-statistic permutation test of the mean response, as two named
   stages (`stats` and `groupstats`) in the same output directory.

Every script writes to `data`, each stage to its own folder: e.g. the
preprocessed data in `data/preproc/<id>/`, the parcel time courses in
`data/parcellation/<id>/`, the first-level GLMs in `data/stats/<id>/` and
the group GLM in `data/groupstats/`. The QC report is
`data/qc/report.html`.

`2_coregister_freesurfer.py` and `3_source_reconstruct_freesurfer.py`
are the surface-based alternative to steps 2 and 3: FreeSurfer's
recon-all and watershed BEM, MNE-Python's coregistration, then a surface forward
model, minimum norm and the aparc parcellation. They need FreeSurfer, and
recon-all takes hours per subject. Their stages are named (`fscoreg`,
`fssource`, `fsparc`), so both routes can be run into the same `data`;
`4_sign_flip.py` and `5_stats.py` use whichever parcellation ran last.

The paper used the 19 subjects of the older openfMRI release of the dataset
(numbered differently, and without MaxFilter), osl-ephys 2.4 and ICA labels
refined by hand in eight sessions, so these scripts do not reproduce its
results exactly. Its scripts and environment are in the git history of
osl-ephys 2.4 (`examples/toolbox-paper`), and the random seeds of its runs
in the log files on OSF (https://osf.io/2rnyg/).
