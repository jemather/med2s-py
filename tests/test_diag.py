"""med2s_diag against Stata 1.0.0: every returned scalar and the placebo grid,
on 5 panels x 7 option sets (tests/stata/stata_diag_reference.do)."""
import numpy as np
import pandas as pd
import pytest

from med2s import med2s_diag

SPECS = [dict(cluster="state"), dict(cluster="unit"), dict(cluster="state", anticipation=1),
         dict(cluster="state", covars=["xc"]), dict(cluster="state", x=["xc"]),
         dict(cluster="state", keep_singletons=True),
         dict(cluster="cl_str", antk=3, gap=(0, 2), k=(2, 3))]


def _close(v, pv, tol=1e-9):
    if np.isnan(v):
        return np.isnan(pv)
    return abs(pv - v) <= tol * max(1.0, abs(v))


@pytest.fixture(scope="module")
def ref(data_dir):
    return (pd.read_csv(data_dir / "stata_diag.csv", na_values=["."], skipinitialspace=True),
            pd.read_csv(data_dir / "stata_diag_placebo.csv", na_values=["."], skipinitialspace=True))


@pytest.mark.parametrize("panel", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("spec", range(1, len(SPECS) + 1))
def test_diag_matches_stata(panel, spec, ref, data_dir):
    st, pl = ref
    df = pd.read_csv(data_dir / f"p{panel}.csv")
    r = med2s_diag(df, "Y", "M", ["unit", "time"], "D", **SPECS[spec - 1])
    rows = st[(st.panel == panel) & (st.spec == spec)]
    assert len(rows) > 40
    for _, row in rows.iterrows():
        assert row["name"] in r.r, row["name"]
        assert _close(row.value, r.r[row["name"]]), (row["name"], row.value, r.r[row["name"]])
    P = r.placebo.to_numpy(float)
    for _, row in pl[(pl.panel == panel) & (pl.spec == spec)].iterrows():
        assert _close(row.value, P[int(row.row) - 1, int(row.col) - 1]), (row.row, row.col)
