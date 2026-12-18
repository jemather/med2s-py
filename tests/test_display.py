"""1.1.1: per-rep status in the bootstrap (rc, nundef, nfail) and the compact
displays. A rep whose resampled d <= 0 runs with b undefined (not a failure);
a rep in which med2s raises an error fails (rc = 1, every statistic missing)."""
import numpy as np
import pandas as pd
import pytest

from med2s import med2s, med2s_ci, med2s_diag, med2s_report, med2s_sens

O = dict(outcome="y", mediator="m", absorb=["unit", "year"], treatment="d", cluster="state")


@pytest.fixture(scope="module")
def ex(data_dir):
    return pd.read_csv(data_dir / "med2s_example.csv")


@pytest.fixture(scope="module")
def ci_ex(ex):
    return med2s_ci(ex, **O, reps=40, seed=3)


def test_status_on_example(ci_ex, tmp_path):
    d = ci_ex.draws
    assert ci_ex.nfail == 0 and (d.rc == 0).all()
    assert ci_ex.nundef == int(((d.rc == 0) & d.b_dev.isna()).sum())
    assert ci_ex.nvalid == 40
    path = tmp_path / "draws.csv"
    ci_ex.save_draws(path)
    cols = list(pd.read_csv(path).columns)
    assert cols[cols.index("lowsignal") + 1:cols.index("lowsignal") + 3] == ["rc", "rep"]


def _two_treated_clusters(seed=77):
    """40 clusters of 5 units x 12 years; only 2 clusters treated (years 7, 8)."""
    rng = np.random.default_rng(seed)
    rows = [(st, st * 10 + j, yr, int(st <= 2 and yr >= 6 + st))
            for st in range(1, 41) for j in range(1, 6) for yr in range(1, 13)]
    df = pd.DataFrame(rows, columns=["state", "unit", "year", "d"])
    df["m"] = df.d * (1 + rng.normal(size=len(df))) + rng.normal(size=len(df))
    df["y"] = 0.8 * df.m + 0.5 * df.d + rng.normal(size=len(df))
    return df


def test_failed_reps():
    reps = 100
    ci = med2s_ci(_two_treated_clusters(), **O, reps=reps, seed=4242)
    d = ci.draws
    assert ci.nfail > 0 and ci.nfail == int((d.rc != 0).sum())
    assert d.loc[d.rc != 0].drop(columns="rc").isna().all().all()
    assert ci.nvalid == reps - ci.nfail
    assert sum(ci.failures.values()) == ci.nfail
    s = ci.summary()
    assert "rep(s) failed and were dropped" in s


def test_weak_signal_undefined_reps():
    """Treatment adds little mediator variance: many reps have d <= 0."""
    rng = np.random.default_rng(123)
    rows = []
    for u in range(1, 52):
        adopt = 14 + int(rng.random() * 12) if u <= 12 else 99
        rows += [(u, 200 + q, int(q >= adopt)) for q in range(1, 29)]
    df = pd.DataFrame(rows, columns=["unit", "year", "d"])
    n = len(df)
    df["m"] = 0.3 * df.d * rng.normal(1, 1, n) + rng.normal(size=n) + 0.1 * df.unit / 51
    df["y"] = -0.5 * df.m + 0.2 * df.d + rng.normal(size=n)
    ci = med2s_ci(df, **{**O, "cluster": "unit"}, anticipation=1, reps=60, seed=5)
    d = ci.draws
    assert ci.nfail == 0
    assert ci.nundef > 0 and ci.nundef == int(((d.rc == 0) & d.b_dev.isna()).sum())
    assert ci.table.loc["b_dev", "nvalid"] == 60 - ci.nundef
    assert f"undefined (d <= 0) in {ci.nundef} of 60 reps" in ci.summary()


def test_summaries(ex, ci_ex):
    texts = [med2s(ex, **O).summary(), med2s(ex, **O, adjust="none", version="both").summary(),
             ci_ex.summary(), med2s_diag(ex, **O).summary(), med2s_sens(ci_ex).summary(),
             med2s_report([ci_ex]).summary()]
    for t in texts:
        assert max(len(x) for x in t.splitlines()) <= 78
    assert "Total" in texts[0] and "b levels" in texts[1]
    assert "Valid reps" in texts[2] and "signal d" in texts[2]
    assert "Breakdown share" in texts[4] and "Breakdown" in texts[5]


def test_draws_without_rc(data_dir):
    """Readers accept draws files with or without rc."""
    df = pd.read_csv(data_dir / "draws_ex.csv")
    a = med2s_sens(df)
    b = med2s_sens(df.drop(columns="rc"))
    pd.testing.assert_frame_equal(a.table, b.table)
