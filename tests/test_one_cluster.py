"""One treated cluster (r1, 2026-12-27): every r() scalar of Stata med2s 1.1.0.

A bootstrap draw that picks a single treated cluster is med2s on a panel with
one treated cluster. Here: the example panel cut to state 1 (treated) and the
never-treated states 31-40. Clustered SEs with G = 1 are 0, as in Stata
(b_pl_se, b_lev_se); sig_se is missing and the estimate is flagged.
Reference values: tests/stata/stata_g1_reference.do (Stata 18 MP).
"""
import numpy as np
import pandas as pd
import pytest

from med2s import med2s

SPECS = [dict(cluster="state"), dict(adjust="none", version="both", cluster="state")]


@pytest.mark.parametrize("spec", [1, 2])
def test_one_treated_cluster_matches_stata(spec, data_dir):
    df = pd.read_csv(data_dir / "med2s_example.csv")
    df = df[(df.state == 1) | (df.state >= 31)]
    assert len(df) == 660
    r = med2s(df, outcome="y", mediator="m", absorb=["unit", "year"], treatment="d",
              **SPECS[spec - 1]).r
    st = pd.read_csv(data_dir / "stata_g1.csv", na_values=["."], skipinitialspace=True)
    ref = st[st.spec == spec]
    assert len(ref) > 40
    for _, row in ref.iterrows():
        name, v = row["name"], row["value"]
        assert name in r, f"{name} not returned"
        pv = r[name]
        if np.isnan(v):
            assert np.isnan(pv), f"{name}: Stata missing, Python {pv}"
        else:
            assert abs(pv - v) <= 1e-9 * max(1.0, abs(v)), f"{name}: Stata {v}, Python {pv}"
    if spec == 1:
        assert r["b_pl_se"] == 0.0 and np.isnan(r["sig_se"]) and r["lowsignal"] == 1
    else:
        assert r["b_lev_se"] == 0.0
