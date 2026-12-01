"""Every r() scalar of Stata med2s 1.0.0 reproduced, on 5 panels x 12 option sets.

Reference values come from tests/stata/stata_reference.do (Stata 18 MP).
Panel 5 is disconnected: the identification screen must drop the same rows.
"""
import numpy as np
import pandas as pd
import pytest

from med2s import med2s

SPECS = [dict(cluster="unit"), dict(cluster="state"),
         dict(adjust="none", version="both", cluster="state"),
         dict(anticipation=1, adjk=2, cluster="state"), dict(x=["xc"], cluster="state"),
         dict(covars=["xc"], cluster="state"), dict(),
         dict(sigcrit="off", minsignal=0.3, cluster="state"), dict(lean=True, cluster="state"),
         dict(cluster="cl_str"), dict(x=["xc"], adjust="none", version="both", cluster="state"),
         dict(x=["xc"])]


@pytest.fixture(scope="module")
def stata():
    from pathlib import Path
    return pd.read_csv(Path(__file__).parent / "data" / "stata_r.csv", na_values=["."], skipinitialspace=True)


@pytest.mark.parametrize("panel", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("spec", range(1, len(SPECS) + 1))
def test_matches_stata(panel, spec, stata, data_dir):
    df = pd.read_csv(data_dir / f"p{panel}.csv")
    r = med2s(df, outcome="Y", mediator="M", absorb=["unit", "time"], treatment="D",
              **SPECS[spec - 1]).r
    ref = stata[(stata.panel == panel) & (stata.spec == spec)]
    assert len(ref) > 40
    for _, row in ref.iterrows():
        name, v = row["name"], row["value"]
        assert name in r, f"{name} not returned"
        pv = r[name]
        if np.isnan(v):
            assert np.isnan(pv), f"{name}: Stata missing, Python {pv}"
        else:
            assert abs(pv - v) <= 1e-9 * max(1.0, abs(v)), f"{name}: Stata {v}, Python {pv}"
