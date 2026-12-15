"""semp --- Simultaneous EEG-fMRI Preprocessing Toolbox (merged into osl-ephys).

Layout
------
- top level (this package) --- the preprocessing steps that slot into
  an osl-ephys config (``epoch_aas``, ``epoch_obs``, ``slice_reject`` ...),
  run by :func:`osl_ephys.pipeline.run_chain` and
  :func:`osl_ephys.pipeline.run_batch`, plus ``metric`` (EEGTracer / psd
  bands).
- ``vis`` --- user-facing plotting you call directly: ``psd_plot`` /
  ``temp_plot`` / ``temp_plot_diff`` / ``pcs_plot``.
- ``utils`` --- the internal support layer the wrappers stand on, split by
  concern: ``util`` (config / dataset schema), ``io`` (pickle + raw loaders),
  ``signal`` (``correct_trigger`` / ``mne_epoch2raw`` / ``pearson_corr``),
  and re-exports of ``metric`` / ``log_or_print``.

Every wrapper is registered as a step of the ``preproc`` section (see
``osl_ephys.preproc.steps``), so a config names them like any other step
and :func:`osl_ephys.pipeline.run_batch` runs them.

Group-level / source-space figure and statistics code (the old ``visualize``
subpackage: power maps, GLM cluster stats, parcel PSD, and the ``parcel_plot``
nibabel/nilearn surface helpers) no longer lives here --- it is project-level
analysis code, not part of the preprocessing package, and pulled heavy deps
(seaborn / glmtools / nilearn) into every ``import semp``.

"""

from . import utils

# --- User-facing plotting ---
from .vis import psd_plot, temp_plot, temp_plot_diff, pcs_plot

# --- Support layer re-exports (live under utils; surfaced here for convenience) ---
from .utils import (
    pearson_corr,
    correct_trigger,
    mne_epoch2raw,
    SingletonEEG,
)
from .metric import EEGTracer, psd_band_ratio, psd_band_stat, mean_psd_in_band

# The project ``initialize`` extra_func is NOT provided by semp -- copy the
# template from the semp EEG-fMRI tutorial and adapt it to your acquisition.

# The preprocessing wrappers, resolved by name through the step registry
# (``apply_ica`` now lives in osl_ephys.preproc.ica.manual -- it belongs
# with the manual ICA review pipeline, not the automatic semp path.)
from .wrappers import (
    voltage_correction,
    cleanup,
    mid_crop,
    init_tracer,
    summary,
    ckpt_report,
    crop_TR,
    crop_by_epoch,
    create_epoch,
    create_TR_epoch,
    create_He_epoch,
    simulate_epoch,
    epoch_ssp,
    epoch_aas,
    epoch_obs,
    slice_reject,
    start_timer,
    end_timer,
)

__all__ = [
    "utils",
]
