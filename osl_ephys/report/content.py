"""What the report shows for each kind of stage: the numbers in its table,
when a number needs attention, its tabs of plots, and what each plot shows
and what to look for in it.

Everything here is plain data, so that it can be adjusted without touching
the code that builds the report.
"""

from __future__ import annotations

# ---- Colors ------------------------------------------------------------------

# Fixed colors for the usual groupings, so that a lane has the same color
# in every report. "all" is the lane of the group stages on all sessions;
# "group" the lane of a stage by a column named group (e.g. patients and
# controls). Any other grouping gets a color from OTHER_COLORS.
LANE_COLORS = {
    "session": "#4e79a7",
    "subject": "#59a14f",
    "visit": "#76b7b2",
    "task": "#b07aa1",
    "condition": "#b07aa1",
    "group": "#e15759",
    "all": "#f28e2b",
}
OTHER_COLORS = ["#9c755f", "#edc948", "#bab0ac", "#ff9da7"]

# ---- What a stage does ---------------------------------------------------------

STAGE_TEXT = {
    "maxfilter": "MaxFilter on each recording.",
    "preproc": "Processing of each recording.",
    "coreg": "Alignment of each recording's head shape and fiducials to its subject's MRI.",
    "surfaces": "Surfaces from each subject's structural MRI, and its registration to "
    "MNI space. Once per subject, shared by its sessions.",
    "source_recon": "The forward model and the beamformer (or minimum norm) of each recording.",
    "parcellation": "Parcel time courses of each recording.",
    "group": "Steps on all sessions together.",
    "unit": "Steps on the sessions of each {by} together.",
}

# ---- Numbers, and when they need attention --------------------------------------

# A number in a stage's table. ``dir`` is the side that is a problem (high,
# low or both; None: never flagged). ``abs`` is a limit that is a problem
# whatever the other sessions do (a pair for a range). With ``rel``, a value
# is also flagged when it is unusual among the sessions (more than
# RELATIVE_THRESHOLD robust standard deviations from the median) and differs
# from the median by at least ``min_diff``, so that tiny differences in a
# tight distribution are not flagged. ``tab`` is the tab with the evidence,
# ``what`` the words for the reason.
RELATIVE_THRESHOLD = 3.5


def metric(
    label, dir=None, abs=None, tab=None, what=None, unit="", rel=True, min_diff=0
):
    return {
        "label": label,
        "dir": dir,
        "abs": abs,
        "tab": tab,
        "what": what or label.lower(),
        "unit": unit,
        "rel": rel,
        "min_diff": min_diff,
    }


METRICS = {
    # preproc
    "duration": metric("Duration (s)"),
    "bad_percent": metric(
        "Bad segments (%)", "high", 20, "Bad segments & channels", "bad segments", "%"
    ),
    "bad_mag": metric("Bad mag (%)"),
    "bad_grad": metric("Bad grad (%)"),
    "bad_eeg": metric("Bad EEG (%)"),
    "n_bad_channels": metric(
        "Bad channels",
        "high",
        None,
        "Bad segments & channels",
        "bad channels",
        min_diff=5,
    ),
    "ica_total": metric(
        "ICA rejected", "high", None, "Artifacts", "rejected components", min_diff=3
    ),
    "ica_ecg": metric("ICA heart"),
    "ica_eog": metric(
        "ICA eye", "high", None, "Artifacts", "eye components", min_diff=3
    ),
    "heart_rate": metric(
        "Heart rate (bpm)",
        "both",
        [40, 120],
        "Artifacts",
        "heart rate from the ECG",
        " bpm",
        rel=False,
    ),
    "blink_rate": metric(
        "Blinks / min", "low", 2, "Artifacts", "blinks detected", "/min", rel=False
    ),
    "head_movement": metric(
        "Head movement (mm)", "high", 5, "Artifacts", "head movement", " mm", min_diff=2
    ),
    "n_epochs": metric("Epochs"),
    "min_condition": metric(
        "Fewest in a condition",
        "low",
        20,
        "Epochs",
        "epochs in the smallest condition",
        rel=False,
    ),
    "dropped_pct": metric(
        "Dropped (%)", "high", 30, "Epochs", "epochs dropped", "%", rel=False
    ),
    # coreg and surfaces
    "coreg_rms": metric(
        "Head shape distance, mean (mm)",
        "high",
        5,
        "Coregistration",
        "head shape distance",
        " mm",
        min_diff=1,
    ),
    "coreg_max": metric("Head shape distance, max (mm)"),
    "sessions": metric("Sessions"),
    "registration": metric("MNI registration"),
    "mni_overlap": metric(
        "MNI overlap",
        "low",
        0.9,
        "MNI registration",
        "overlap with the MNI template",
        rel=False,
    ),
    "mni_mi": metric("MNI MI"),
    # source_recon
    "rank_used": metric("Rank used"),
    "rank_estimated": metric("Rank of the data"),
    "rank_excess": metric(
        "Rank above the data's",
        "high",
        0,
        "Rank",
        "rank used above the data's",
        rel=False,
    ),
    "n_dipoles": metric("Dipoles"),
    # parcellation
    "min_dipoles": metric(
        "Fewest dipoles in a parcel",
        "low",
        5,
        "Parcel spectra",
        "dipoles in the smallest parcel",
        rel=False,
    ),
    "empty_parcels": metric(
        "Empty parcels", "high", 0, "Parcel spectra", "empty parcels", rel=False
    ),
    # sign flipping
    "flip_before": metric("Match before flipping"),
    "flip_after": metric(
        "Match after flipping",
        "low",
        None,
        "Sign flipping",
        "match with the template after flipping",
        min_diff=0.05,
    ),
}

# The numbers of a preproc stage that its steps make. A stage shows the numbers
# of the steps it ran (a stage whose steps are not known shows them all)
STEP_METRICS = {
    "bad_segments": ["bad_percent", "bad_mag", "bad_grad", "bad_eeg"],
    "bad_channels": ["n_bad_channels"],
    "ica_raw": ["ica_total", "ica_ecg", "ica_eog", "heart_rate", "blink_rate"],
    "ica_autoreject": ["ica_total", "ica_ecg", "ica_eog", "heart_rate", "blink_rate"],
    "ica_label": ["ica_total", "ica_ecg", "ica_eog", "heart_rate", "blink_rate"],
    "apply_manual_ica": ["ica_total", "ica_ecg", "ica_eog"],
    "epochs": ["n_epochs", "min_condition", "dropped_pct"],
}
FIRST_PREPROC_METRICS = ["duration", "head_movement"]

# ---- Tabs ------------------------------------------------------------------------

# The tabs of a stage: a name, a panel of facts (card) and plots. A plot's
# path uses {folder} (the stage's QC folder), {id}, {subject} and
# {head_model}; plots no session saved and tabs left empty are not shown
# (except those with a card).
PREPROC_TABS = [
    ("Summary", "preproc", ["{folder}/{id}/events.webp"]),
    (
        "Bad segments & channels",
        None,
        [
            "{folder}/{id}/data_overview.webp",
            "{folder}/{id}/sum_square.webp",
            "{folder}/{id}/sum_square_exclude_bads.webp",
            "{folder}/{id}/channel_stds.webp",
            "{folder}/{id}/sensors.webp",
        ],
    ),
    (
        "Spectra",
        None,
        [
            "{folder}/{id}/psd.webp",
            "{folder}/{id}/psd_full.webp",
            "{folder}/{id}/frequency_bands.webp",
        ],
    ),
    (
        "Artifacts",
        "ica",
        [
            "{folder}/{id}/ica_scores.webp",
            "{folder}/{id}/ica.webp",
            "{folder}/{id}/eog.webp",
            "{folder}/{id}/ecg.webp",
            "{folder}/{id}/head_movement.webp",
        ],
    ),
    ("Epochs", None, ["{folder}/{id}/evoked.webp"]),
    (
        "Head shape",
        None,
        ["{folder}/{id}/digitization.webp", "{folder}/{id}/digitisation.webp"],
    ),
    ("Log", "log", []),
]
COREG_TABS = [
    ("Coregistration", None, ["coreg/{head_model}/coreg.webp"]),
    (
        "Head shape",
        None,
        ["preproc/{id}/digitization.webp", "preproc/{id}/digitisation.webp"],
    ),
    ("Log", "log", []),
]
SURFACES_TABS = [
    ("Surfaces", None, ["surfaces/{subject}/surfaces.webp"]),
    ("MNI registration", None, ["surfaces/{subject}/mni_registration.webp"]),
]
PARCELLATION_TABS = [
    (
        "Parcel spectra",
        "parc",
        ["{folder}/{id}/psd_topo.webp", "{folder}/{id}/power_maps.webp"],
    ),
    ("Log", "log", []),
]
SOURCE_RECON_TABS = [
    ("Rank", None, ["{folder}/{id}/rank.webp"]),
    ("Covariance", None, ["{folder}/{id}/covariance.webp"]),
    ("Sources", None, ["{folder}/{id}/sources.webp"]),
    ("Log", "log", []),
]

# The tab of a group step's figures (the GLM steps share one)
GROUP_TABS = {
    "sign_flip": "Sign flipping",
    "glm_permutations": "Statistics",
    "glm_fit": "Design checks",
    "glm_": "Statistics",
}

# ---- What each plot shows, and what to look for -----------------------------------

# By the name of the plot's file (without the extension), or, for a group
# step's figure, by the end of its name
PLOTS = {
    "events": (
        "Events over time",
        "When each trigger code occurred.",
        "Gaps in the triggers, or codes that should not be there.",
    ),
    "data_overview": (
        "Data over time",
        "Every channel (rows) over the recording, colored by the size of its signal per second (log scale), per sensor type. The strip on top marks the bad segments; red ticks mark the bad channels.",
        "Blank stretches (data nulled, e.g. by MaxFilter), channels that stand out over the whole recording (missed bad channels), and stripes across all channels (artifacts, e.g. blinks in the EEG) outside the bad segments.",
    ),
    "sum_square": (
        "Signal power over time",
        "The summed squared signal of each channel type over the recording (1 s moving average), with every channel. Red: the bad segments.",
        "Large peaks outside the red segments (artifacts that were missed), or long red stretches (much data lost).",
    ),
    "sum_square_exclude_bads": (
        "Signal power over time, without the bad channels",
        "As above, leaving out the channels marked bad, with the signal in the bad segments (red) set to the mean of the rest, so that the scale shows the data that is kept.",
        "Peaks that remain once the bad channels are left out come from the brain, or from artifacts that affect all channels.",
    ),
    "channel_stds": (
        "Spread of the channels' signal",
        "A histogram of the standard deviation of each channel (outside the bad segments), per channel type. Red dashed lines: the channels marked bad; each title says how many. A type with none marked may not have been checked: the bad_channels step only checks the channel types it is given.",
        "Channels far from the rest that are not marked (missed bad channels), marked channels in the middle of the distribution, or a channel type that was not checked.",
    ),
    "sensors": (
        "Bad channels on the sensor layout",
        "Where the channels marked bad are.",
        "Bad channels clustered in one place can mean a problem with the sensors or a nearby source of noise.",
    ),
    "psd": (
        "Power spectra",
        "The power spectrum of each channel, per channel type, after processing.",
        "A general 1/f shape (power falling with frequency), an alpha peak around 10 Hz and possibly a beta bump around 20 Hz. No line noise left (50 or 60 Hz and harmonics). A channel far above or below the others is suspect.",
    ),
    "psd_full": (
        "Power spectra, full range",
        "As above, up to the Nyquist frequency.",
        "Noise at high frequencies, and whether the low-pass filter worked.",
    ),
    "frequency_bands": (
        "Power in the frequency bands",
        "The power in the standard frequency bands across the head, per channel type.",
        "Alpha strongest at the back of the head; a single channel standing out in every band is suspect.",
    ),
    "ica_scores": (
        "Correlation of every component with the ECG and EOG",
        "For each ICA component, its correlation with the ECG and EOG channels, with the rejection threshold.",
        "Components just below the threshold that look like artifacts, and rejected components only just above it.",
    ),
    "ica": (
        "Rejected ICA components",
        "Each component that was removed: its topography, power spectrum and time course. The reasons are listed above.",
        "Eye components: frontal topography, slow large deflections (blinks). Heart components: regular spikes about once a second. A component that looks like brain activity (e.g. an alpha peak) should not have been removed.",
    ),
    "eog": (
        "EOG channels and detected blinks",
        "Each EOG channel over the recording (in µV) with the detected blinks (red ticks), and a 10 s close-up.",
        "A tick on every blink: blinks without a tick (e.g. small ones) mean the detection, and the rejection of eye components that relies on it, misses them. A flat or very noisy EOG makes both unreliable.",
    ),
    "ecg": (
        "ECG channel and detected heartbeats",
        "The ECG channel over the recording (in µV) with the detected heartbeats (red ticks), and a 10 s close-up.",
        "A tick on every heartbeat, about 50-100 per minute; gaps in the ticks are beats the detection missed. A poor ECG makes the heart-component detection unreliable.",
    ),
    "head_movement": (
        "Head movement",
        "The position of the head in the scanner over the recording.",
        "Movements of more than a few millimeters, and sudden jumps.",
    ),
    "evoked": (
        "Evoked responses",
        "The average over the epochs of each condition.",
        "A clear response after the stimulus, and a flat baseline before it.",
    ),
    "digitization": (
        "Head shape and fiducials",
        "The digitized head shape points, fiducials (nasion, left and right ear) and HPI coils.",
        "Points away from the head surface (they mislead the coregistration); missing fiducials.",
    ),
    # The same plot, saved under its old name by a run before version 3
    "digitisation": (
        "Head shape and fiducials",
        "The digitized head shape points, fiducials (nasion, left and right ear) and HPI coils.",
        "Points away from the head surface (they mislead the coregistration); missing fiducials.",
    ),
    "coreg": (
        "Coregistration",
        "The sensors, the digitized head shape and the scalp from the MRI, after coregistration.",
        "The head shape points on the scalp, and the sensors around the head, not inside it.",
    ),
    "surfaces": (
        "Surfaces from the structural MRI",
        "The brain (yellow), inner skull (cyan) and scalp (magenta) extracted from the subject's MRI.",
        "Each surface following its boundary and lying inside the next.",
    ),
    "mni_registration": (
        "Registration to MNI space",
        "The subject's MRI with the edges of the MNI152 template (red) after registration.",
        "The red edges following the anatomy; a poor match puts the parcels in the wrong places.",
    ),
    "rank": (
        "Rank of the data",
        "The eigenvalues of the data covariance the beamformer was made from (channel types scaled to a common size), with the rank the beamformer used and the rank estimated for the data.",
        "The rank used at or below the rank of the data: above it, the beamformer inverts noise. After MaxFilter the data has far fewer dimensions than channels (about 64).",
    ),
    "covariance": (
        "Data and noise covariance",
        "The covariances the beamformer was made with, per channel type. Left: the data covariance. Right: the noise covariance, which whitens the data and the lead fields; by default it is diagonal, each channel type's mean variance (red), drawn over the data's variance per channel (gray). A noise covariance that was given (e.g. from an empty-room recording) is drawn as a matrix.",
        "A data covariance dominated by a few channels (stripes: bad channels that were missed), or a noise covariance far from the data's variances.",
    ),
    "sources": (
        "Dipoles and beamformed power",
        "Top: the dipole grid (black) inside the inner skull (gray) from three sides. Bottom: the beamformed power of each dipole (log scale).",
        "Dipoles filling the inner skull without any outside it; power highest inside the brain, not concentrated at its edge or in one spot (which can point to a bad coregistration or an artifact).",
    ),
    "psd_topo": (
        "Power spectra of the parcels",
        "The power spectrum of each parcel, colored by the parcel's position (see the inset brain).",
        "An alpha peak in the occipital (back) parcels; parcels far above the others can point to leakage or a bad coregistration.",
    ),
    "power_maps": (
        "Power in the frequency bands, per parcel",
        "Glass brains (from the side, the front and the top) of each parcel's relative power in the canonical bands: the band's share of the power from 1 to 45 Hz, each band with its own color scale.",
        "Alpha strongest at the back and beta around the central sulcus; one parcel standing out in every band is suspect.",
    ),
    "sign_flip": (
        "Sign flipping",
        "How well each session's embedded covariance matches the template session's, before and after flipping.",
        "After above before for every session; a session that stays low does not match the others well.",
    ),
    "glmdesign_summary": (
        "Design",
        "Top: the design matrix, one column per regressor (a group of regressors, e.g. one per subject, as one label) and one row per observation. Bottom: the contrasts and their weights on the regressors.",
        "Each observation loading on the regressors it should (e.g. each session on its own subject only), and contrasts weighting the regressors as intended.",
    ),
    "glmdesign_efficiency": (
        "Correlation between the regressors",
        "How much the regressors correlate. High correlations make their estimates uncertain.",
        "Off-diagonal values near zero.",
    ),
    "glmdesign_leverage": (
        "Leverage of each observation",
        "How much each observation can pull the fit on its own.",
        "No observation far above the others.",
    ),
    "glm_perm": (
        "Significant effects",
        "The group-level t-statistics, with the significant time points and channels or parcels of the permutation test.",
        "Where and when the effect is significant; anything significant before the stimulus deserves a look.",
    ),
}

# The manifest columns the pipeline reads; any other column of a session is
# shown in the table of the first preproc stage as it is (e.g. notes taken
# at the scanner)
MANIFEST_COLUMNS = {
    "id",
    "subject",
    "head_model_id",
    "raw_file",
    "smri_file",
    "preproc_file",
    "epoch_file",
    "pos_file",
    "elc_file",
    "localizer_file",
}
