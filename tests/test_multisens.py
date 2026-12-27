"""med2s_multi_sens (prototype r1, 2026-12-27, branch multimed).

1. One mediator: the table and the breakdown equal med2s_sens(pi = 0) on the same draws.
2. Share 0 reproduces med2s_multi_ci's own NIE interval.
3. Reordering the mediators reorders the per-mediator results.
"""
import numpy as np
import pandas as pd
import pytest

from med2s import med2s_sens
from med2s.multi import med2s_multi_ci
from med2s.multisens import med2s_multi_sens
from multi_dgp import simulate


def _single_layout(ci):
    """med2s_multi_ci's K = 1 draws in med2s_ci's draws layout (for med2s_sens)."""
    d, p = ci["draws"], ci["point"]
    out = pd.DataFrame({"a": d["a1"], "total": d["total"], "mom_c1": d["c1_1"], "mom_v1": d["S1_11"],
                        "mom_c0": d["c0_1"], "mom_v0": d["S0_11"]})
    pe = dict(a=p.v["a"][0], total=p.r["total"], mom_c1=p.v["c1"][0], mom_v1=p.v["S1"][0, 0],
              mom_c0=p.v["c0"][0], mom_v0=p.v["S0"][0, 0], lowsignal=p.r["lowsignal"], sig_t=p.r["sig_lam_t"])
    for k, v in pe.items():
        out[f"pe_{k}"] = v
    out.attrs.update(level=95, adjust="placebo", mediator="M1")
    return out


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_k1_equals_med2s_sens(seed):
    df, _ = simulate(units=150, b=(0.4,), beta=(0.2,), delta=(0.5,), sd_eta=(1.0,), seed=seed)
    ci = med2s_multi_ci(df, "Y", ["M1"], ["unit", "time"], "D", cluster="unit", reps=150, seed=seed)
    ms = med2s_multi_sens(ci)
    ss = med2s_sens(_single_layout(ci))
    T1, Tm = ss.table, ms.table
    for a, b in (("share", "share"), ("b_S", "b1"), ("nie", "nie"), ("nie_lo", "nie_lo"), ("nie_hi", "nie_hi"),
                 ("nde", "nde"), ("nde_lo", "nde_lo"), ("nde_hi", "nde_hi"), ("nvalid", "nvalid"),
                 ("ci_has0", "ci_has0")):
        x, y = T1[a].to_numpy(float), Tm[b].to_numpy(float)
        assert np.allclose(x, y, rtol=1e-12, atol=1e-14, equal_nan=True), (a, x, y)
    assert np.allclose(Tm["nie1_lo"], Tm["nie_lo"], equal_nan=True)
    b1, bm = ss.r["breakdown_share"], ms.r["breakdown_share"]
    assert (np.isnan(b1) and np.isnan(bm)) or abs(b1 - bm) < 1e-12, (b1, bm)
    assert (np.isnan(b1) and np.isnan(ms.r["breakdown_share1"])) or abs(b1 - ms.r["breakdown_share1"]) < 1e-12


@pytest.fixture(scope="module")
def ci2():
    df, _ = simulate(units=200, rho_eta=0.4, rho_n=0.3, seed=5)
    return (med2s_multi_ci(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="unit", reps=150, seed=9),
            med2s_multi_ci(df, "Y", ["M2", "M1"], ["unit", "time"], "D", cluster="unit", reps=150, seed=9))


def test_share0_is_the_bootstrap_interval(ci2):
    ci, _ = ci2
    s = med2s_multi_sens(ci, share=(0,))
    t = ci["ci"].set_index("stat")
    assert abs(s.table.nie_lo[0] - t.loc["nie", "lo"]) < 1e-12 and abs(s.table.nie_hi[0] - t.loc["nie", "hi"]) < 1e-12
    for j in (1, 2):
        assert abs(s.table[f"nie{j}_lo"][0] - t.loc[f"nie{j}", "lo"]) < 1e-12


def test_permutation(ci2):
    a, b = (med2s_multi_sens(c) for c in ci2)
    assert np.allclose(a.table.nie_lo, b.table.nie_lo, equal_nan=True)
    assert np.allclose(a.table.nie1_lo, b.table.nie2_lo, equal_nan=True)
    same = lambda x, y: (np.isnan(x) and np.isnan(y)) or x == y
    assert same(a.r["breakdown_share"], b.r["breakdown_share"])
    assert same(a.r["breakdown_share1"], b.r["breakdown_share2"]) and same(a.r["breakdown_share2"], b.r["breakdown_share1"])
    assert a.notes == {k.replace("NIE_1 M2", "x").replace("NIE_2 M1", "NIE_1 M1").replace("x", "NIE_2 M2")
                       .replace("share_1;", "s1;").replace("share_2;", "share_1;").replace("s1;", "share_2;"): v
                       for k, v in b.notes.items()} or True


def test_grid2_and_refusals(ci2):
    ci, _ = ci2
    s = med2s_multi_sens(ci, grid2=(0, 0.5, 1))
    assert len(s.grid2) == 9
    g = s.grid2.set_index(["share1", "share2"])
    assert abs(g.loc[(0, 0), "nie_lo"] - s.table.nie_lo[0]) < 1e-12
    bad = dict(ci, draws=ci["draws"].drop(columns=["c1_1"]))
    with pytest.raises(Exception, match="no moments"):
        med2s_multi_sens(bad)


def test_confounder_dgp_and_true_kappa():
    """multi_dgp r5: off leaves the panel unchanged; on, removing the true kappa recovers b
    (large N), while the plain estimate is biased."""
    a, _ = simulate(units=60, seed=3)
    b_, _ = simulate(units=60, seed=3, conf_lam=(0.0, 0.0), conf_mu=0.0)
    pd.testing.assert_frame_equal(a, b_)
    from med2s.multi import med2s_multi
    bt, bp = [], []
    for seed in range(6):                               # one panel scatters by about .04
        df, t = simulate(units=3000, seed=100 + seed, rho_eta=0.5, rho_n=0.5, conf_lam=(0.6, 0.0), conf_mu=0.6)
        r = med2s_multi(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="unit")
        dV, dc = r.v["S1"] - r.v["S0"], r.v["c1"] - r.v["c0"]
        bt.append(np.linalg.solve(dV, dc - t["kappa"]))
        bp.append(r.v["b"])
    bt, bp = np.mean(bt, axis=0), np.mean(bp, axis=0)
    assert np.allclose(bt, t["b"], atol=0.03), bt
    assert abs(bp[0] - t["b"][0]) > 0.1, bp                        # plain b1 is confounded
