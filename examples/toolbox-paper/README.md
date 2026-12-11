# OSL Toolbox Paper

The scripts for the toolbox paper (van Es et al., 2025, https://doi.org/10.3389/fnins.2025.1522675), in the order they appear in the manuscript, for osl-ephys 3. You can download the data from [OpenfMRI](https://openfmri.org/s3-browser/?prefix=ds000117/ds000117_R0.1.1/compressed/). Extract the `tar.gz` files in one folder and set `basedir` in the scripts to it. You also need to [install FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/#/install/index), and make sure that `setup_fsl()` in `2_source-reconstruct.py` points to the right directory.

1. `1_preprocessing.py`: events, filtering, downsampling, bad segments and channels, and an ICA whose components are labelled by the EOG and ECG correlation but not yet removed.
2. `2_source-reconstruct.py`: surfaces, coregistration, the forward model, beamforming and parcellation with the 52-parcel Glasser atlas.
3. `3_sign-flip.py`: the dipole sign ambiguity across sessions.
4. `4_stats.py`: a GLM per session on the epoched parcel time courses and a group GLM with a max-statistic permutation test of the mean response.
5. `5_full-pipeline.py`: scripts 1-4 as one config, run in one go into `processed_full/`. The ICA components are removed automatically, except in the sessions labelled by hand, whose cleaned data from `processed/` it reuses (see the list in the script).

All scripts write to `processed/` in `basedir`, each stage to its own folder: e.g. the preprocessed data in `processed/preproc/<id>/`, the parcel time courses in `processed/parcellation/<id>/`, the first-level GLMs in `processed/stats/<id>/` and the group GLM in `processed/groupstats/`. The QC report of the whole pipeline is `processed/qc/report.html`.

The ICA is fitted with Picard and a fixed `random_state` instead of the paper's FastICA: FastICA did not converge for about a third of the sessions, and then gave different components from run to run, while Picard converges and gives the same components every time. Lists of components labelled by hand (see below) go with one ICA fit.

The heart components of the ICA are detected with MNE's cross-trial phase statistic (`ecgmethod: ctps`), where the paper used the correlation with the ECG channel: with an automatic threshold, the correlation method also rejected components that barely correlated with the ECG.

The paper was made with osl-ephys 2.4; the scripts and the environment it used (`osl-toolbox-paper.yml`) are in the git history of that version. To reproduce the paper exactly, use that version and set `random_seed` according to the seeds in the log files on [OSF](https://osf.io/2rnyg/). osl-ephys 3 does not give identical results: the sign flipping uses a different template choice and search, and the defaults of some steps changed.

## Manual preprocessing

In the toolbox paper, automatically labelled ICA components were manually refined for the following sessions:
- sub008-run03
- sub019-run01
- sub019-run02
- sub019-run03
- sub019-run04
- sub019-run05
- sub019-run06
- sub010-run05

This is done with the following command, which opens the labelling GUI for each session in turn and removes the labelled components afterwards:

`osl-ephys ica review processed sub008-run03 sub019-run01 sub019-run02 sub019-run03 sub019-run04 sub019-run05 sub019-run06 sub010-run05 --reject all`

The automatically labelled components of the other sessions are then removed from the preprocessed data with

`osl-ephys ica apply processed`

where `processed` is the output directory of `1_preprocessing.py`. Without session ids this goes over every session with an ICA, the reviewed ones included; removing the same components a second time leaves their data unchanged.
