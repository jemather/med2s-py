# <img src="https://raw.githubusercontent.com/jemather/med2s/main/docs/med2s.svg" alt="" width="36" height="36"> med2s for Python

[![tests](https://github.com/jemather/med2s-py/actions/workflows/tests.yml/badge.svg)](https://github.com/jemather/med2s-py/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-jemather.github.io%2Fmed2s-1b4332.svg)](https://jemather.github.io/med2s/python/)

**Mediation (natural direct and indirect effects) in staggered-adoption
difference-in-differences.** A Python implementation of the Stata package
[med2s](https://github.com/jemather/med2s), built on the two-stage DiD first
stage of Gardner (2021).

## Install

```bash
pip install "git+https://github.com/jemather/med2s-py"
```

Python 3.10+, with numpy, scipy and pandas.

## Use

```python
import pandas as pd
from med2s import med2s, med2s_ci

df = pd.read_csv("med2s_example.csv")   # shipped in examples/
res = med2s(df, outcome="y", mediator="m", absorb=["unit", "year"],
            treatment="d", cluster="state")
print(res.summary())

ci = med2s_ci(df, outcome="y", mediator="m", absorb=["unit", "year"],
              treatment="d", cluster="state", reps=1000, seed=20261130)
print(ci.summary())
```

On the bundled example this prints (the bootstrap with `seed=20261130`):

```text
Mediation, two-stage DiD                        Number of obs     =      2,400
Outcome:   y                                    Treated rows      =        900
Mediator:  m                                    Clusters          =         40
Treatment: d
------------------------------------------------------------------------------
             |   Estimate
-------------+----------------------------------------------------------------
       Total |   1.400677
         NIE |   .8279422
         NDE |   .5727349
      a-path |   1.088936
      b-path |   .7603222
------------------------------------------------------------------------------
Placebo-adjusted b (gap 1, k 3). t_d = 7.20. Inference: med2s_ci.
Fewer than 100 clusters: t_d is liberal; check med2s_ci's bound for d.
Placebo refit: 30 singleton row(s) dropped, 90 placebo row(s) lost.

Mediation, cluster bootstrap                    Number of obs     =      2,400
Outcome:   y                                    Clusters          =         40
Mediator:  m                                    Replications      =      1,000
Treatment: d
------------------------------------------------------------------------------
             |   Estimate    Boot SE [95% percentile CI]   Valid reps
-------------+----------------------------------------------------------------
       Total |   1.400677   .0858716   1.227656   1.560128      1,000
         NIE |   .8279422   .1108943   .6410286   1.061061      1,000
         NDE |   .5727349   .1246651   .3061378   .8109737      1,000
      a-path |   1.088936   .0797367   .9217242   1.235546      1,000
      b-path |   .7603222   .0855768    .620553   .9649794      1,000
-------------+----------------------------------------------------------------
    signal d |   1.103153   .1598089   .8042901    1.44454      1,000
------------------------------------------------------------------------------
Placebo-adjusted b (gap 1, k 3). t_d = 7.20; 5% bootstrap bound for d = .854.
```

The output is compact: a header, one table, and one-line notes that appear
only when they apply. Every value it leaves out stays in the results
(`res.r`, `ci.table`, `ci.signal`). In the bootstrap, a rep whose resampled
signal d = v1 - v0 is <= 0 runs with b, NIE and NDE undefined; that is not a
failure, and the b, NIE and NDE intervals use only the reps where b is
defined (`ci.nundef` counts the others). A rep in which med2s raises an error
fails (`ci.nfail`, the messages in `ci.failures`); its row in the draws has
`rc = 1` and every statistic missing. `progress=True` prints one dot per 10
reps, x for a batch with a failed rep. `med2s_report(...)` returns a
DataFrame; `.summary()` prints the compact results table.

Options, defaults and returned names follow the Stata package: `res["sig_t"]`
is Stata's `r(sig_t)`. Cluster at the level where treatment is assigned.

Weights (1.1.0): `weights="pop"` names a column of nonnegative weights, constant
within each unit (Stata's `[pweight]`/`[aweight]`). Total, a, NIE and NDE are
then weighted averages over treated rows; `med2s_ci` passes the weights to
every replicate. `med2s_diag` takes the same argument.

## Status

Every command is ported: `med2s()`, `med2s_ci()`, `med2s_diag()`,
`med2s_sens()`, `med2s_report()` and `first_stage()`.

## Agreement with Stata

`pytest` compares every returned scalar with Stata med2s on 5 panels ×
12 option sets (largest relative difference 5e-14), and replays Stata's own
bootstrap draws (every replicate within 2e-13). The same checks with weights,
against Stata 1.1.0, agree to 4e-14 and 3e-13. The reference values and the
Stata do-files that regenerate them are in `tests/`.

```bash
pip install -e ".[test]"
pytest
```

## Documentation and citation

Method, workflow, diagnostics and reporting guidance:
[jemather.github.io/med2s](https://jemather.github.io/med2s/). Please cite as
described in [CITATION.cff](CITATION.cff).

The first-stage solver is adapted from did2s by Kyle Butts (MIT; see
[NOTICE](NOTICE)). MIT License.
