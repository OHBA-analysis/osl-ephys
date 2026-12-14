"""Manual ICA review for osl-ephys preprocessing pipelines.

This subpackage adds the ``manual_ica`` preprocessing wrapper, which fits
an ICA decomposition and writes a per-subject HTML review page. The page
lets the user click through ICs and label them ``good`` / ``bad`` /
``unsure`` (plus mark bad time segments) entirely in a browser; results
are written back to the labels and bad-segments files by the bundled
review server (``osl-ephys ica review``) and applied with ``osl-ephys ica
apply``.

Because ``manual_ica`` is resolved through osl-ephys's
step registry (``manual_ica`` in ``preproc/steps.py``), an
osl-ephys config can use it directly without passing it via
``extra_funcs``::

    config = {'preproc': [
        ...,
        {'manual_ica': {'n_components': 0.999, 'picks': 'eeg',
                        'outdir': '/path/to/ica_review'}},
    ]}

In a pipeline run ``subject`` is the session id, the review pages go to
``outdir/qc/ica_review/<id>/`` and the labels are kept next to the
session's ICA (``outdir/preproc/<id>/<id>_ica-labels.txt`` and
``<id>_bad-segments.txt``); ``dataset['subject']`` and
``dataset['target_pth']`` can also be set by an extra_func.

To review the results, serve the pages of the run and open
``http://localhost:8000/<id>/single_ic.html``::

    osl-ephys ica review outdir --browser

To apply the review decisions::

    osl-ephys ica apply outdir
"""

from .ica import manual_ica, apply_ica
from .io import parse_label_txt, parse_bads_txt
from .apply import apply_one as apply_manual_ica

__all__ = [
    "manual_ica",
    "apply_ica",
    "parse_label_txt",
    "parse_bads_txt",
    "apply_manual_ica",
]
