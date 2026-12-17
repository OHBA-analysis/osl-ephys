"""The 16 subjects and 6 runs of the Wakeman-Henson dataset.

The authors' MaxFiltered recordings and the structural MRIs, downloaded from
OpenNeuro ds000117 by osl_ephys.datasets the first time (about 85 GB, to
OSL_EPHYS_DATA or ~/osl_ephys_data). The ids are ``sub-01_run-01`` to
``sub-16_run-06``; the surfaces are extracted once per subject.
"""

from osl_ephys.datasets import wakeman_henson

sessions = wakeman_henson(subjects="all", runs="all")
