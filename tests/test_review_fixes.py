"""Fixes found by the 2026-12-28 review of the multi-mediator ports (1.1.0, not tagged).

1. An x() column constant within unit is absorbed by the unit effect: Stata's areg
   omits it, so it must not count in N - K (b_dev_se under adjust='none').
2. Rows with a missing unit id are outside the point estimate; med2s_ci must leave them
   out of the resampling (with cluster above the unit they all became unit 0).
"""
import numpy as np
import pandas as pd

from med2s import med2s, med2s_ci


def _p4x(data_dir):
    df = pd.read_csv(data_dir / "p4.csv")
    df["xti"] = df.groupby("unit")["xc"].transform("first")
    return df


def test_time_constant_x_matches_areg(data_dir):
    df = _p4x(data_dir)
    kw = dict(x=["xti"], adjust="none")
    a = med2s(df, "Y", "M", ["unit", "time"], "D", cluster="state", **kw)
    b = med2s(df, "Y", "M", ["unit", "time"], "D", **kw)
    # Stata 18, med2s 1.1.0 (stata main a3bc59e), 2026-12-28, on this panel
    assert abs(a.r["b_dev"] - 0.609428055432115756) < 1e-12
    assert abs(a.r["b_dev_se"] - 0.0248753701012630994) < 1e-13
    assert abs(b.r["b_dev_se"] - 0.0237759593948649005) < 1e-13


def test_time_constant_x_leaves_the_within_b(data_dir):
    """The unit effect absorbs it, so the within b-paths equal the run without x(). (The
    a-path is a pooled regression, where it is not absorbed: a and the NIE may differ.)"""
    df = _p4x(data_dir)
    for adj in ("none", "placebo"):
        a = med2s(df, "Y", "M", ["unit", "time"], "D", cluster="state", x=["xti"], adjust=adj)
        b = med2s(df, "Y", "M", ["unit", "time"], "D", cluster="state", adjust=adj)
        for k in ("b_dev", "b_dev_unadj", "b_dev_se"):
            x, y = a.r.get(k), b.r.get(k)
            if x is None or (isinstance(x, float) and np.isnan(x)):
                continue
            assert abs(x - y) <= 1e-10 * max(1, abs(y)), (adj, k)


def test_bootstrap_leaves_out_missing_unit_ids(data_dir):
    """With cluster above the unit, the identity draw equals the point estimate even when
    some rows have no unit id."""
    df = pd.read_csv(data_dir / "p4.csv")
    df["unit"] = df["unit"].astype(float)
    df.loc[df.index[[5, 60, 200, 333]], "unit"] = np.nan
    states = np.sort(df["state"].unique())
    ci = med2s_ci(df, "Y", "M", ["unit", "time"], "D", cluster="state",
                  keep_singletons=True, cluster_draws=[states])
    d = ci.draws.iloc[0]
    for k in ("total", "a", "b_dev", "dev_nie"):
        assert abs(d[k] - ci.point.r[k]) <= 1e-11 * max(1, abs(ci.point.r[k])), k
