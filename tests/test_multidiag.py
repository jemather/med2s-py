"""med2s_multi_diag (prototype r1, 2026-12-27, branch multimed).

1. One mediator: every number equals med2s_diag() under the mapped names, on the reference
   panels, every diag spec, unweighted and weighted.
2. Two mediators: the joint b's influence reproduces b (growth_bdiff), the event-study
   slopes match the profile slopes (growth_esdiff), and reordering mediators reorders the
   per-mediator results.
"""
import numpy as np
import pandas as pd
import pytest

from med2s import med2s_diag
from med2s.multidiag import med2s_multi_diag
from multi_dgp import simulate

SPECS = [dict(cluster="state"), dict(cluster="unit"), dict(cluster="state", anticipation=1),
         dict(cluster="state", covars=["xc"]), dict(cluster="state", x=["xc"]),
         dict(cluster="state", keep_singletons=True),
         dict(cluster="cl_str", antk=3, gap=(0, 2), k=(2, 3))]


def _map(key):
    """med2s_diag name -> med2s_multi_diag name with one mediator."""
    for old, new in (("ant_a", "ant_a1"), ("trend_m_", "trend_m1_"), ("growth_a_", "growth_a1_")):
        if key.startswith(old):
            return new + key[len(old):]
    return {"trend_corr": "trend_corr1", "trend_slope": "trend_slope1", "growth_dir": "growth_dir1",
            "growth_b_se": "growth_b1_se", "growth_nde_bcov": "growth_nde_bcov1"}.get(key, key)


def _same(x, y, tol=1e-10):
    if not (np.isfinite(x) and np.isfinite(y)):
        return np.isnan(x) and np.isnan(y)
    return abs(x - y) <= tol * max(1.0, abs(x))


@pytest.mark.parametrize("panel", [1, 2, 4])
@pytest.mark.parametrize("spec", range(len(SPECS)))
@pytest.mark.parametrize("weighted", [False, True])
def test_k1_equals_med2s_diag(panel, spec, weighted, data_dir):
    df = pd.read_csv(data_dir / f"p{panel}.csv")
    df["wt"] = 1 + 0.75 * np.mod(df["unit"], 4)
    s = dict(SPECS[spec])
    w = "wt" if weighted else None
    d1 = med2s_diag(df, "Y", "M", ["unit", "time"], "D", weights=w, **s)
    dm = med2s_multi_diag(df, "Y", ["M"], ["unit", "time"], "D", weights=w, **s)
    bad = {k: (v, dm.r.get(_map(k), "missing")) for k, v in d1.r.items()
           if _map(k) not in dm.r or not _same(v, dm.r[_map(k)])}
    assert not bad, bad
    p1, pm = d1.placebo, dm.placebo
    for a, b_ in (("N", "N"), ("b_adj", "b1"), ("nie", "nie"), ("t_d", "t_lam")):
        assert all(_same(x, y) for x, y in zip(p1[a], pm[b_])), a


@pytest.fixture(scope="module")
def two():
    return simulate(units=300, seed=11, rho_eta=0.4, rho_n=0.3, gdelta2=0.05, gtau=0.05)


def test_two_mediators_internal_checks(two):
    df, _ = two
    d = med2s_multi_diag(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="unit")
    assert d.r["growth_bdiff"] < 1e-10 and d.r["growth_esdiff"] < 1e-10
    for kname in ("ant_a1_p", "ant_a2_p", "trend_m1_p", "trend_m2_p", "growth_a1_p", "growth_a2_p",
                  "growth_nde_p", "growth_b1_se", "growth_b2_se"):
        assert np.isfinite(d.r[kname]), kname


def test_two_mediators_permutation(two):
    df, _ = two
    a = med2s_multi_diag(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="unit")
    b = med2s_multi_diag(df, "Y", ["M2", "M1"], ["unit", "time"], "D", cluster="unit")
    for k in ("ant_a{}", "ant_a{}_p", "trend_m{}_p", "trend_slope{}", "growth_a{}_slope", "growth_a{}_se",
              "growth_b{}_se", "growth_flag{}"):
        assert _same(a.r[k.format(1)], b.r[k.format(2)], 1e-9) and _same(a.r[k.format(2)], b.r[k.format(1)], 1e-9), k
    for k in ("ant_total", "growth_nde_slope", "growth_nde_se", "trend_y_p"):
        assert _same(a.r[k], b.r[k], 1e-9), k
