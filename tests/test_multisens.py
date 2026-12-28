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
    # notes keyed by mediator name (the positions swap); this assert ended in "or True"
    # before the 2026-12-28 review, so it could not fail
    byname = lambda n: {(k.split()[1] if k.startswith("NIE_") else k): v for k, v in n.items()}
    assert byname(a.notes) == byname(b.notes) and len(a.notes) == 3
    assert list(a.breakdown.nonmonotone[1:]) == list(b.breakdown.nonmonotone[1:][::-1])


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


# ---------------------------------------------------------------- results table (r2)

from med2s import med2s_report  # noqa: E402
from med2s.multisens import med2s_multi_report  # noqa: E402


def _report_layout(ci):
    out = _single_layout(ci)
    d, p = ci["draws"], ci["point"]
    out["dev_nie"], out["dev_nde"] = d["nie"].to_numpy(), d["nde"].to_numpy()
    out["pe_dev_nie"], out["pe_dev_nde"] = p.r["nie"], p.r["nde"]
    out["pe_sshare"] = p.v["sshare"][0]
    return out


@pytest.mark.parametrize("seed", [1, 2])
def test_report_k1_equals_med2s_report(seed):
    df, _ = simulate(units=150, b=(0.4,), beta=(0.2,), delta=(0.5,), sd_eta=(1.0,), seed=seed)
    ci = med2s_multi_ci(df, "Y", ["M1"], ["unit", "time"], "D", cluster="unit", reps=150, seed=seed)
    r1 = med2s_report([_report_layout(ci)], labels=["m"]).iloc[0]
    rm = med2s_multi_report([ci], labels=["m"]).loc[("m", "(joint)")]
    for a, b in (("total", "total"), ("total_lo", "total_lo"), ("total_hi", "total_hi"), ("nie", "nie"),
                 ("nie_lo", "nie_lo"), ("nie_hi", "nie_hi"), ("nde", "nde"), ("nde_lo", "nde_lo"),
                 ("nde_hi", "nde_hi"), ("sshare", "sshare"), ("breakdown", "breakdown"),
                 ("identified", "identified"), ("t_d", "t")):
        x, y = float(r1[a]), float(rm[b])
        assert (np.isnan(x) and np.isnan(y)) or abs(x - y) <= 1e-12 * max(1, abs(x)), (a, x, y)


def test_report_two_mediators(ci2):
    ci, _ = ci2
    T = med2s_multi_report([ci], labels=["joint model"])
    assert list(T.index.get_level_values("row")) == ["(joint)", "M1", "M2"]
    t = ci["ci"].set_index("stat")
    j = T.loc[("joint model", "(joint)")]
    assert abs(j.nie_lo - t.loc["nie", "lo"]) < 1e-12 and abs(j.total_hi - t.loc["total", "hi"]) < 1e-12
    s = med2s_multi_sens(ci, share=(0,))
    assert (np.isnan(j.breakdown) and np.isnan(s.r["breakdown_share"])) or j.breakdown == s.r["breakdown_share"]
    m2 = T.loc[("joint model", "M2")]
    assert abs(m2.nie_hi - t.loc["nie2", "hi"]) < 1e-12 and m2.t == ci["point"].v["sig_t"][1]
    assert "joint model" in T.summary()


def test_report_not_identified(ci2):
    ci, _ = ci2
    p = ci["point"]
    r_low = dict(p.r, lowsignal=1.0)
    v_low = dict(p.v, lowsignal=np.array([0.0, 1.0]))
    from med2s.multi import Med2sMultiResult
    flagged = dict(ci, point=Med2sMultiResult(mediators=p.mediators, r=r_low, v=p.v, adjust="placebo"))
    T = med2s_multi_report([flagged])
    assert T.identified.sum() == 0 and T.nie.isna().all() and np.isfinite(T.total.iloc[0])
    one = dict(ci, point=Med2sMultiResult(mediators=p.mediators, r=p.r, v=v_low, adjust="placebo"))
    T = med2s_multi_report([one])
    assert list(T.identified) == [1, 1, 0] and np.isnan(T.nie.iloc[2]) and "drop, re-estimate" in T.summary()
    T = med2s_multi_report([flagged], force=True)
    assert T.identified.sum() == 3 and np.isfinite(T.nie.iloc[0])


# ---------------------------------------------------------------- review fixes (r3, 2026-12-28)

def test_scan_search_nonmonotone():
    """nonmonotone: the interval excludes 0 again on the point estimate's side above the
    breakdown. Crossing 0 (excluding it on the other side) is not flagged."""
    from med2s.multisens import _scan_search

    def band(lo, hi, after):                      # contains 0 on [lo, hi); side `after` above
        return lambda s: (1.0, 0.0) if lo <= s < hi else ((0.0, 1.0) if s < lo else (0.0, after))
    bd, note, nm = _scan_search(band(0.305, 0.6, 1.0), 0.0005, sign0=1.0)
    assert abs(bd - 0.305) < 0.0006 and note == "" and nm == 1      # back above 0
    bd, note, nm = _scan_search(band(0.305, 0.6, -1.0), 0.0005, sign0=1.0)
    assert abs(bd - 0.305) < 0.0006 and nm == 0                     # crossed 0: not flagged
    bd, note, nm = _scan_search(band(0.0, 2, 1.0), 0.0005, sign0=1.0)
    assert bd == 0 and nm == 0
    bd, note, nm = _scan_search(band(5, 6, 1.0), 0.0005, sign0=1.0)
    assert np.isnan(bd) and "every share" in note
    # a missing value after the first bracket does not make it undefined; before it does
    f = lambda s: float("nan") if s > 0.8 else float(s >= 0.3)
    assert abs(_scan_search(f, 0.0005)[0] - 0.3) < 0.0006
    f = lambda s: float("nan") if s < 0.1 else float(s >= 0.3)
    assert "undefined" in _scan_search(f, 0.0005)[1]


def test_fixture_draws_cross_zero_not_nonmonotone(data_dir):
    """On Stata's replayed draws every per-mediator interval goes + -> contains 0 -> -
    (b_k crosses 0 before share_k = 1): a crossing, so nonmonotone stays 0."""
    from test_multi import stata_replay
    for pfx in ("mm", "mm2w"):
        s = med2s_multi_sens(stata_replay(data_dir, pfx))
        assert (s.breakdown.nonmonotone == 0).all()


def test_point_without_moments_is_an_error(ci2):
    """No moments at the point estimate: a Med2sError (was a KeyError), so
    med2s_multi_report(force=True) reports the model instead of crashing."""
    import copy
    from med2s.estimate import Med2sError
    from med2s.multisens import med2s_multi_report
    ci, _ = ci2
    bad = dict(ci)
    bad["point"] = copy.deepcopy(ci["point"])
    for k in ("S1", "S0", "c1", "c0"):
        bad["point"].v.pop(k, None)
    bad["point"].r["pd"] = float("nan")
    with pytest.raises(Med2sError, match="undefined"):
        med2s_multi_sens(bad)
    T = med2s_multi_report([bad], force=True)
    assert np.isnan(T["breakdown"].iloc[0])
