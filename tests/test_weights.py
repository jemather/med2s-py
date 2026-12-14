"""Weights (1.1.0): Stata equivalence, isolation tests and error paths.

Reference values come from tests/stata/stata_weights_reference.do (Stata 18 MP,
med2s 1.1.0), with weight wt = 1 + 0.75 * (unit mod 4), constant within unit.
"""
import numpy as np
import pandas as pd
import pytest

from med2s import Med2sError, med2s, med2s_ci, med2s_diag, med2s_sens
from test_diag import SPECS as DSPECS
from test_stata_equivalence import SPECS


def _wt(df):
    df = df.copy()
    df["wt"] = 1 + 0.75 * np.mod(df["unit"], 4)
    return df


@pytest.fixture(scope="module")
def stata_w():
    from pathlib import Path
    return pd.read_csv(Path(__file__).parent / "data" / "stata_w.csv", na_values=["."], skipinitialspace=True)


@pytest.mark.parametrize("panel", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("spec", range(1, len(SPECS) + 1))
def test_weighted_matches_stata(panel, spec, stata_w, data_dir):
    df = _wt(pd.read_csv(data_dir / f"p{panel}.csv"))
    r = med2s(df, outcome="Y", mediator="M", absorb=["unit", "time"], treatment="D",
              weights="wt", **SPECS[spec - 1]).r
    ref = stata_w[(stata_w.panel == panel) & (stata_w.spec == spec)]
    assert len(ref) > 40
    for _, row in ref.iterrows():
        name, v = row["name"], row["value"]
        pv = r[name]
        if np.isnan(v):
            assert np.isnan(pv), f"{name}: Stata missing, Python {pv}"
        else:
            assert abs(pv - v) <= 1e-9 * max(1.0, abs(v)), f"{name}: Stata {v}, Python {pv}"


def test_weighted_replays_stata_draws(data_dir):
    dr = pd.read_csv(data_dir / "bs_w_draws.csv")
    st = pd.read_csv(data_dir / "bs_w_stats.csv", na_values=["."], skipinitialspace=True)
    draws = [g.sort_values("k").state.to_numpy() for _, g in dr.groupby("rep")]
    df = _wt(pd.read_csv(data_dir / "p4.csv"))
    ci = med2s_ci(df, "Y", "M", ["unit", "time"], "D", cluster="state", cluster_draws=draws, weights="wt")
    assert len(ci.draws) == 25
    for _, row in st.iterrows():
        pv = ci.draws.loc[row.rep - 1, row["name"]]
        if np.isnan(row.value):
            assert np.isnan(pv)
        else:
            assert abs(pv - row.value) <= 1e-9 * max(1, abs(row.value)), (row.rep, row["name"])


def _close(r1, r2, tol):
    for k, v in r1.items():
        w = r2[k]
        if np.isnan(v):
            assert np.isnan(w), k
        else:
            assert abs(v - w) <= tol * max(1.0, abs(v)), (k, v, w)


@pytest.mark.parametrize("spec", [dict(cluster="state"), dict(x=["xc"], cluster="state"),
                                  dict(adjust="none", version="both", cluster="state")])
def test_unit_weights_and_scale_invariance(spec, data_dir):
    df = pd.read_csv(data_dir / "p2.csv")
    df["one"], df["c"] = 1.0, 2.5
    args = (df, "Y", "M", ["unit", "time"], "D")
    r0 = med2s(*args, **spec).r
    r1 = med2s(*args, weights="one", **spec).r
    rc = med2s(*args, weights="c", **spec).r
    _close(r0, r1, 1e-10)
    _close(r1, rc, 1e-10)


def test_integer_weights_equal_copied_units(data_dir):
    """Isolation test: integer weights = each unit copied w times (own unit and cluster)."""
    df = pd.read_csv(data_dir / "p1.csv")
    df["w"] = 1 + np.mod(df["unit"], 3)
    rw = med2s(df, "Y", "M", ["unit", "time"], "D", cluster="unit", weights="w").r
    rep = df.loc[df.index.repeat(df["w"])].copy()
    rep["copy"] = rep.groupby(["unit", "time"]).cumcount()
    rep["unit2"] = rep.groupby(["unit", "copy"]).ngroup() + 1
    rc = med2s(rep, "Y", "M", ["unit2", "time"], "D", cluster="unit2").r
    keys = ("total a a_raw b_dev b_dev_unadj dev_nie dev_nde mom_c1 mom_v1 mom_c0 mom_v0 sshare sig_d "
            "b_pl pl_total pl_a pl_adopt_idx real_adopt_idx pl_npre real_npre").split()
    _close({k: rw[k] for k in keys}, rc, 1e-8)


def test_weight_zero_units_left_out(data_dir):
    df = pd.read_csv(data_dir / "p2.csv")
    df["w"] = np.where(df["state"] <= 2, 0.0, 1 + np.mod(df["unit"], 3))
    r0 = med2s(df, "Y", "M", ["unit", "time"], "D", cluster="state", weights="w").r
    r1 = med2s(df[df["state"] > 2], "Y", "M", ["unit", "time"], "D", cluster="state", weights="w").r
    _close(r0, r1, 1e-12)


def test_weight_errors(data_dir):
    df = pd.read_csv(data_dir / "p2.csv")
    df["wv"] = 1.0 + (df["time"] > 5)
    with pytest.raises(Med2sError, match="constant within each unit"):
        med2s(df, "Y", "M", ["unit", "time"], "D", cluster="state", weights="wv")
    df["wn"] = np.where(df["unit"] == df["unit"].iloc[0], -1.0, 1.0)
    with pytest.raises(Med2sError, match="nonnegative"):
        med2s(df, "Y", "M", ["unit", "time"], "D", cluster="state", weights="wn")


def test_weighted_bootstrap_and_draws_meta(data_dir, tmp_path):
    df = _wt(pd.read_csv(data_dir / "p2.csv"))
    df["one"] = 1.0
    args = (df, "Y", "M", ["unit", "time"], "D")
    u = med2s_ci(*args, cluster="state", reps=15, seed=3)
    o = med2s_ci(*args, cluster="state", reps=15, seed=3, weights="one")
    w = med2s_ci(*args, cluster="state", reps=15, seed=3, weights="wt")
    for c in ("total", "a", "b_dev", "dev_nie"):
        np.testing.assert_allclose(o.draws[c], u.draws[c], rtol=1e-10, atol=1e-12)
    assert np.all(np.abs(w.draws["b_dev"] - u.draws["b_dev"]) > 1e-10)
    path = tmp_path / "draws.csv"
    w.save_draws(path)
    assert pd.read_csv(path)["meta_weights"].iloc[0] == "wt"
    s = med2s_sens(path)
    assert s.weights == "wt"


# ---------------------------------------------------------------- med2s_diag

@pytest.fixture(scope="module")
def stata_wd(data_dir):
    return (pd.read_csv(data_dir / "stata_w_diag.csv", na_values=["."], skipinitialspace=True),
            pd.read_csv(data_dir / "stata_w_diag_placebo.csv", na_values=["."], skipinitialspace=True))


def _eq(v, pv, tol=1e-9):
    if np.isnan(v):
        return np.isnan(pv)
    return abs(pv - v) <= tol * max(1.0, abs(v))


@pytest.mark.parametrize("panel", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("spec", range(1, len(DSPECS) + 1))
def test_weighted_diag_matches_stata(panel, spec, stata_wd, data_dir):
    st, pl = stata_wd
    df = _wt(pd.read_csv(data_dir / f"p{panel}.csv"))
    r = med2s_diag(df, "Y", "M", ["unit", "time"], "D", weights="wt", **DSPECS[spec - 1])
    rows = st[(st.panel == panel) & (st.spec == spec)]
    assert len(rows) > 40
    for _, row in rows.iterrows():
        assert _eq(row.value, r.r[row["name"]]), (row["name"], row.value, r.r[row["name"]])
    P = r.placebo.to_numpy(float)
    for _, row in pl[(pl.panel == panel) & (pl.spec == spec)].iterrows():
        assert _eq(row.value, P[int(row.row) - 1, int(row.col) - 1]), (row.row, row.col)


def test_weighted_diag_equals_copies_within_cluster(data_dir):
    """Isolation test: copying each unit w times inside its own cluster leaves
    every cluster sum unchanged, so point values AND corrected SEs must match."""
    df = pd.read_csv(data_dir / "p2.csv")
    df["w"] = 1 + np.mod(df["unit"], 3)
    rw = med2s_diag(df, "Y", "M", ["unit", "time"], "D", cluster="state", weights="w")
    rep = df.loc[df.index.repeat(df["w"])].copy()
    rep["copy"] = rep.groupby(["unit", "time"]).cumcount()
    rep["unit2"] = rep.groupby(["unit", "copy"]).ngroup() + 1
    rc = med2s_diag(rep, "Y", "M", ["unit2", "time"], "D", cluster="state")
    for k in ("ant_total ant_total_se ant_a ant_a_se trend_slope trend_corr growth_ne growth_a_slope "
              "growth_a_se growth_nde_slope growth_nde_se growth_b_se growth_nde_bcov cl_G cl_G_eff").split():
        assert _eq(rc.r[k], rw.r[k], 1e-8), k
    cols = [c for c in rw.placebo.columns if c != "N"]
    np.testing.assert_allclose(rw.placebo[cols].to_numpy(float), rc.placebo[cols].to_numpy(float),
                               rtol=1e-8, atol=1e-12)
    assert rw.r["growth_bdiff"] < 1e-12 and rw.r["growth_esdiff"] < 1e-12
