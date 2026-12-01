"""med2s: natural direct and indirect effects in staggered-adoption DiD.

Python implementation of the Stata package med2s (Ted Matherly). The
first-stage solver is adapted from did2s by Kyle Butts (MIT).
"""
from .bootstrap import Med2sCI, med2s_ci
from .diag import Med2sDiag, med2s_diag
from .estimate import Med2sError, Med2sResult, med2s
from .firststage import first_stage
from .sens import Med2sSens, med2s_report, med2s_sens

__version__ = "1.0.0"
__all__ = ["med2s", "med2s_ci", "med2s_diag", "med2s_sens", "med2s_report", "Med2sResult", "Med2sCI",
           "Med2sDiag", "Med2sSens", "Med2sError", "first_stage", "__version__"]
