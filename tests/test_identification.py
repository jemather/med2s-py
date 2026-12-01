"""Identification screen: disconnected untreated rows (unit and period in
different connected components) must be dropped, not estimated under an
arbitrary normalization."""
import numpy as np
import pandas as pd

from med2s import med2s
from med2s.firststage import first_stage


def disconnected():
    rows = []
    rng = np.random.default_rng(3)
    for u in range(1, 81):
        blk = 1 if u <= 30 else 2
        first = 6 if blk == 1 else (9 + u % 4 if u <= 55 else np.inf)
        for t in range(1, 11):
            tt = t + (0 if blk == 1 else 5)
            rows.append((u, tt, blk, int(tt >= first), rng.standard_normal()))
    return pd.DataFrame(rows, columns=["unit", "time", "block", "D", "y"])


def test_flags_exactly_cross_component_rows():
    df = disconnected()
    u, info = first_stage(df.y.to_numpy(), [df.unit.to_numpy(), df.time.to_numpy()],
                          df.D.to_numpy(), np.ones(len(df), bool))
    cross = ((df.block == 1) & (df.D == 1)).to_numpy()
    assert info["n_unident"] == cross.sum() == 150
    assert np.array_equal(np.isnan(u), cross)


def test_connected_panel_drops_nothing():
    rng = np.random.default_rng(0)
    N, T = 500, 15
    unit = np.repeat(np.arange(N), T)
    time = np.tile(np.arange(T), N)
    first = rng.integers(4, 20, N)
    D = (time >= first[unit]).astype(int)
    _, info = first_stage(rng.standard_normal(N * T), [unit, time], D, np.ones(N * T, bool))
    assert info["n_unident"] == 0


def test_estimates_invariant_to_normalization():
    """After the screen, Total equals the identified rows' mean of an
    explicit-dummy first stage, whatever the base levels."""
    df = disconnected()
    rng = np.random.default_rng(4)
    df["m"] = rng.standard_normal(len(df)) + df.D
    df["Y"] = df.y + 0.5 * df.m
    r = med2s(df, "Y", "m", ["unit", "time"], "D", cluster="unit")
    assert r["unid_n"] == 150
    unt = df[df.D == 0]
    for base in (1, 6):
        X = pd.get_dummies(df[["unit", "time"]].astype(str), drop_first=False).astype(float)
        X = X.drop(columns=["unit_1", f"time_{base}"])
        X["const"] = 1.0
        beta, *_ = np.linalg.lstsq(X.loc[unt.index].to_numpy(), unt.Y.to_numpy(), rcond=None)
        uy = df.Y.to_numpy() - X.to_numpy() @ beta
        keep = ((df.D == 1) & (df.block == 2)).to_numpy()
        assert abs(r.total - uy[keep].mean()) < 1e-8
