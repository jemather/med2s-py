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

Options, defaults and returned names follow the Stata package: `res["sig_t"]`
is Stata's `r(sig_t)`. Cluster at the level where treatment is assigned.

## Status

`med2s()`, `med2s_ci()` and `first_stage()` are complete. `med2s_diag`,
`med2s_sens` and `med2s_report` are not yet ported.

## Agreement with Stata

`pytest` compares every returned scalar with Stata med2s 1.0.0 on 5 panels ×
12 option sets (largest relative difference 5e-14), and replays Stata's own
bootstrap draws (every replicate within 2e-13). The reference values and the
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
