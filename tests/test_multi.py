"""Multi-mediator prototype (med2s_multi), r1 2026-12-16, branch multimed.

1. K = 1 equals med2s() 1.1.0 on the reference panels, every spec, weighted and not.
2. Reordering the mediators reorders every per-mediator result and changes nothing else.
3. Integer weights equal copied units.
4. Two mediators, large N: the adjusted joint b recovers the truth; the unadjusted is biased.
5. An exactly collinear pair (M2 = 2 M1 + c) is flagged and not inverted.
"""
import numpy as np
import pandas as pd
import pytest

from med2s import med2s
from med2s.multi import med2s_multi
from multi_dgp import simulate

SPECS = [dict(cluster="unit"), dict(cluster="state"), dict(adjust="none", cluster="state"),
         dict(anticipation=1, adjk=2, cluster="state"), dict(x=["xc"], cluster="state"),
         dict(covars=["xc"], cluster="state"), dict(), dict(cluster="cl_str"),
         dict(x=["xc"], adjust="none", cluster="state"), dict(sigcrit=None, cluster="state")]

# med2s r() name -> (med2s_multi container, key)
PAIRS = {"total": ("r", "total"), "a": ("v", "a"), "b_dev": ("v", "b"), "dev_nie": ("r", "nie"),
         "dev_nde": ("r", "nde"), "b_dev_unadj": ("v", "b_unadj"), "dev_nie_unadj": ("r", "nie_unadj"),
         "N": ("r", "N"), "ntreat": ("r", "ntreat"), "pl_n": ("r", "pl_n"), "sshare": ("v", "sshare"),
         "sig_t": ("v", "sig_t"), "lowsignal": ("r", "lowsignal"), "sig_G": ("r", "sig_G"),
         "mom_c1": ("v", "c1"), "mom_v1": ("v", "S1"), "mom_c0": ("v", "c0"), "mom_v0": ("v", "S0")}


def _get(res, where, key):
    v = res.r[key] if where == "r" else res.v.get(key, np.array([np.nan]))
    return float(np.ravel(v)[0])


def _same(x, y, tol=1e-12):
    if np.isnan(x) or np.isnan(y):
        return np.isnan(x) and np.isnan(y)
    return abs(x - y) <= tol * max(1.0, abs(x))


@pytest.mark.parametrize("panel", [1, 2, 4])
@pytest.mark.parametrize("spec", range(len(SPECS)))
@pytest.mark.parametrize("weighted", [False, True])
def test_k1_equals_med2s(panel, spec, weighted, data_dir):
    df = pd.read_csv(data_dir / f"p{panel}.csv")
    df["wt"] = 1 + 0.75 * np.mod(df["unit"], 4)
    s = dict(SPECS[spec])
    w = "wt" if weighted else None
    r1 = med2s(df, "Y", "M", ["unit", "time"], "D", weights=w, **s).r
    rm = med2s_multi(df, "Y", ["M"], ["unit", "time"], "D", weights=w, **s)
    if rm.adjust == "none":
        keys = ["total", "a", "b_dev", "dev_nie", "dev_nde", "N", "ntreat"]
    else:
        keys = list(PAIRS)
    bad = [k for k in keys if not _same(r1[k], _get(rm, *PAIRS[k]))]
    # the joint-eigenvalue t equals the per-mediator t with K = 1
    if rm.adjust == "placebo":
        if not _same(rm.r["sig_lam_t"], r1["sig_t"]):
            bad.append("sig_lam_t")
    assert not bad, {k: (r1[k], _get(rm, *PAIRS[k])) for k in bad}


@pytest.fixture(scope="module")
def two():
    return simulate(units=300, seed=11, rho_eta=0.4, rho_n=0.3, h=0.3)


def test_permutation(two):
    df, _ = two
    r12 = med2s_multi(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="unit")
    r21 = med2s_multi(df, "Y", ["M2", "M1"], ["unit", "time"], "D", cluster="unit")
    for k in ("a", "b", "nie", "b_unadj", "sig_t", "sshare"):
        assert np.allclose(r12.v[k], r21.v[k][::-1], rtol=1e-10, atol=0), k
    for k in ("total", "nie", "nde", "sig_lam", "sig_lam_t", "nie_unadj"):
        assert _same(r12.r[k], r21.r[k], 1e-10), k


def test_integer_weights_equal_copies(two):
    df, _ = two
    df = df.copy()
    df["w"] = 1 + np.mod(df["unit"], 3)
    big = df.loc[df.index.repeat(df["w"])].copy()
    big["copy"] = big.groupby(level=0).cumcount()
    big["unit"] = big["unit"] * 10 + big["copy"]
    big["cl"] = big["unit"] // 10      # copies stay in their original cluster
    df["cl"] = df["unit"]
    rw = med2s_multi(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="cl", weights="w")
    rc = med2s_multi(big, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="cl")
    for k in ("a", "b", "nie", "b_unadj", "sig_t"):
        assert np.allclose(rw.v[k], rc.v[k], rtol=1e-9, atol=0), k
    for k in ("total", "nie", "nde", "sig_lam", "sig_lam_t"):
        assert _same(rw.r[k], rc.r[k], 1e-9), k


def test_recovery_large_n():
    df, truth = simulate(units=4000, seed=3, rho_eta=0.5, rho_n=0.5)
    r = med2s_multi(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="unit")
    assert np.allclose(r.v["b"], truth["b"], atol=0.03), r.v["b"]
    assert abs(r.r["nie"] - truth["nie"]) < 0.03
    assert abs(r.r["nde"] - truth["nde"]) < 0.03
    # unadjusted: pulled toward beta (ordinary-variation slopes)
    assert np.all(np.abs(r.v["b_unadj"] - truth["b"]) > 0.1), r.v["b_unadj"]
    assert r.r["lowsignal"] == 0 and np.all(r.v["lowsignal"] == 0)


def test_collinear_pair_not_inverted(two):
    df, _ = two
    df = df.copy()
    df["M3"] = 2 * df["M1"] + 1
    r = med2s_multi(df, "Y", ["M1", "M3"], ["unit", "time"], "D", cluster="unit")
    assert r.r["pd"] == 0 and r.r["lowsignal"] == 1
    assert np.all(np.isnan(r.v["b"])) and np.isnan(r.r["nie"])
