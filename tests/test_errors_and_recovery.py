import numpy as np
import pandas as pd
import pytest

from med2s import Med2sError, med2s


def panel(seed, N=200, T=12, sdeta=1.0):
    """M = aM + lamM + eM + S, S = D(1 + sdeta eta); Y = ... + .5 D + .8 S + .2 eM + e."""
    rng = np.random.default_rng(seed)
    first = np.where(rng.random(N) < .25, np.inf, 5 + rng.integers(0, T - 7, N))
    unit = np.repeat(np.arange(1, N + 1), T)
    time = np.tile(np.arange(1, T + 1), N)
    D = (time >= first[unit - 1]).astype(int)
    aM = rng.standard_normal(N)[unit - 1]
    aY = rng.standard_normal(N)[unit - 1] + .5 * aM
    lM, lY = rng.standard_normal(T)[time - 1], rng.standard_normal(T)[time - 1]
    eM = rng.standard_normal(N * T)
    S = D * (1 + sdeta * rng.standard_normal(N * T))
    M = aM + lM + eM + S
    Y = aY + lY + .5 * D + .8 * S + .2 * eM + rng.standard_normal(N * T)
    return pd.DataFrame(dict(unit=unit, time=time, D=D, Y=Y, M=M))


def test_recovery_averaged_over_panels():
    est = np.array([[r.total, r.a, r.b, r.nie, r.nde, r["b_dev_unadj"]]
                    for r in (med2s(panel(s), "Y", "M", ["unit", "time"], "D", cluster="unit")
                              for s in range(20))])
    mean, mcse = est.mean(0), est.std(0, ddof=1) / np.sqrt(len(est))
    truth = np.array([1.3, 1.0, 0.8, 0.8, 0.5])
    assert np.all(np.abs(mean[:5] - truth) < 4 * mcse[:5])
    assert np.all(np.abs(mean[:5] - truth) < 0.06)
    assert mean[5] < 0.6          # unadjusted b is pulled toward the ordinary slope


def test_low_signal_flag_and_sigF():
    r = med2s(panel(1, sdeta=0.0), "Y", "M", ["unit", "time"], "D", cluster="unit")
    assert r["sig_F"] == pytest.approx(r["sig_t"] ** 2)
    assert r["sig_F"] >= 0


def test_errors():
    df = panel(0, N=60, T=10)
    bad = df.copy()
    bad.loc[0, "D"] = 2
    with pytest.raises(Med2sError, match="0/1"):
        med2s(bad, "Y", "M", ["unit", "time"], "D")
    with pytest.raises(Med2sError, match="pseudo-treated"):
        med2s(df, "Y", "M", ["unit", "time"], "D", adjgap=30)
    nonabs = df.copy()
    idx = nonabs.index[(nonabs.D == 1) & (nonabs.time % 2 == 0)]
    nonabs.loc[idx, "D"] = 0
    with pytest.raises(Med2sError, match="absorbing"):
        med2s(nonabs, "Y", "M", ["unit", "time"], "D")


def test_no_placebo_rows_left_is_silent():
    """Every treated unit has 4 pre-periods: the default window (gap 1, k 3)
    leaves one untreated row per unit in the placebo refit, a singleton, so
    every placebo row is lost (pl_n 0). Stata returns missing readouts with no
    message; Python before 2026-12-27 raised RuntimeWarning 'Mean of empty slice'."""
    import warnings
    rng = np.random.default_rng(1)
    N, T = 60, 9
    unit = np.repeat(np.arange(N), T)
    time = np.tile(np.arange(1, T + 1), N)
    D = ((unit < 30) & (time >= 5)).astype(int)
    M = rng.standard_normal(N)[unit] + .1 * time + D + rng.standard_normal(N * T)
    Y = .2 * time + .5 * M + D + rng.standard_normal(N * T)
    df = pd.DataFrame(dict(unit=unit, time=time, D=D, Y=Y, M=M, w=1 + unit % 3))
    for wt in (None, "w"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r = med2s(df, "Y", "M", ["unit", "time"], "D", cluster="unit", weights=wt)
        assert r["pl_n"] == 0 and r["pl_sing_lost"] == 90 and r["lowsignal"] == 1
        for k in ("pl_total", "pl_a", "pl_adopt_idx", "pl_npre", "b_pl", "sig_t", "b_dev", "dev_nie"):
            assert np.isnan(r[k]), k
        assert np.isfinite(r["total"]) and np.isfinite(r["a"])
        assert "no placebo rows left" in r.summary() and "<= 0" not in r.summary()
