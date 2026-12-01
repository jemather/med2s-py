"""Isolation test of the cluster resampler: Stata's own bsample draws, replayed.

tests/stata/stata_bootstrap_draws.do records, for 25 replicates, which
cluster each resampled copy came from and Stata's lean med2s estimates on that
replicate. Replaying the same draws must reproduce every estimate.
"""
import numpy as np
import pandas as pd

from med2s import med2s_ci
from med2s.bootstrap import stata_pctile


def test_replays_stata_draws(data_dir):
    dr = pd.read_csv(data_dir / "bs_draws.csv")
    st = pd.read_csv(data_dir / "bs_stats.csv", na_values=["."], skipinitialspace=True)
    draws = [g.sort_values("k").state.to_numpy() for _, g in dr.groupby("rep")]
    df = pd.read_csv(data_dir / "p4.csv")
    ci = med2s_ci(df, "Y", "M", ["unit", "time"], "D", cluster="state", cluster_draws=draws)
    assert len(ci.draws) == 25
    for _, row in st.iterrows():
        pv = ci.draws.loc[row.rep - 1, row["name"]]
        if np.isnan(row.value):
            assert np.isnan(pv)
        else:
            assert abs(pv - row.value) <= 1e-9 * max(1, abs(row.value)), (row.rep, row["name"])


def test_seed_reproducible(data_dir):
    df = pd.read_csv(data_dir / "p2.csv")
    a = med2s_ci(df, "Y", "M", ["unit", "time"], "D", cluster="state", reps=20, seed=7)
    b = med2s_ci(df, "Y", "M", ["unit", "time"], "D", cluster="state", reps=20, seed=7)
    pd.testing.assert_frame_equal(a.draws, b.draws)
    assert set(a.table.index) >= {"total", "a", "b_dev", "dev_nie", "dev_nde"}


def test_stata_pctile_definition():
    x = np.arange(1, 11, dtype=float)       # n = 10
    assert stata_pctile(x, 50) == 5.5       # n p / 100 = 5, integer: average x5, x6
    assert stata_pctile(x, 2.5) == 1.0      # 0.25 -> x1
    assert stata_pctile(x, 97.5) == 10.0    # 9.75 -> x10
    assert stata_pctile(x, 33) == 4.0       # 3.3 -> x4
