"""med2s: natural direct and indirect effects in staggered-adoption DiD.

Python implementation of the Stata package med2s (Ted Matherly). The
first-stage solver is adapted from did2s by Kyle Butts (MIT).

1.1.0, in development (as Stata and R 1.1.0; numbers move only at a tagged
release, and each change is dated):
2026-12-14: weights= (constant within unit).
2026-12-16: compact output (an estimation-table header, one short table,
one-line notes shown only when they apply; every value stays in the
results). Bootstrap reps whose resampled d <= 0 are undefined, not failures;
the draws carry `rc`; med2s_ci adds nfail and nundef.
2026-12-27: no RuntimeWarning when the placebo refit keeps no rows (pl_n 0),
and that case's note reads "no placebo rows left". String outcome, mediator,
treatment, absorb, unitvar, timevar, x, covars, covarsm or weights columns are
refused, as in Stata, not coerced to NaN with their rows dropped; cluster may
be a string.
"""
from .bootstrap import Med2sCI, med2s_ci
from .diag import Med2sDiag, med2s_diag
from .estimate import Med2sError, Med2sResult, med2s
from .firststage import first_stage
from .sens import Med2sReport, Med2sSens, med2s_report, med2s_sens

__version__ = "1.1.0"
__all__ = ["med2s", "med2s_ci", "med2s_diag", "med2s_sens", "med2s_report", "Med2sResult", "Med2sCI",
           "Med2sDiag", "Med2sSens", "Med2sReport", "Med2sError", "first_stage", "__version__"]
