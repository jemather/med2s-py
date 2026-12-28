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
    # r5: the unadjusted per-mediator slopes are not identified either: missing
    assert np.all(np.isnan(r.v["b_unadj"])) and np.all(np.isnan(r.v["b_unadj_se"]))
    assert np.isnan(r.r["nie_unadj"]) and np.isnan(r.r["nde_unadj"])
    rn = med2s_multi(df, "Y", ["M1", "M3"], ["unit", "time"], "D", cluster="unit", adjust="none")
    assert np.all(np.isnan(rn.v["b"])) and np.isnan(rn.r["nie"]) and np.isfinite(rn.r["total"])


# ---------------------------------------------------------------- bootstrap isolation (r2)

from med2s.multi import med2s_multi_ci  # noqa: E402


def test_boot_identity_draw_equals_point(two):
    """A draw that takes every cluster once, in order, reproduces the point estimate."""
    df, _ = two
    G = df["unit"].nunique()
    out = med2s_multi_ci(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="unit",
                         _picks=[np.arange(G), np.arange(G)[::-1]])
    p = out["point"]
    for _, d in out["draws"].iterrows():
        assert _same(d["total"], p.r["total"], 1e-11) and _same(d["nie"], p.r["nie"], 1e-11)
        for j in range(2):
            assert _same(d[f"b{j+1}"], p.v["b"][j], 1e-11)
            assert _same(d[f"a{j+1}"], p.v["a"][j], 1e-11)


def test_boot_duplicates_equal_integer_weights(two):
    """A draw with repeats gives the point estimates of the original data weighted by each
    cluster's count (weights = copies; checks that copies become separate units)."""
    df, _ = two
    df = df.copy()
    G = df["unit"].nunique()
    rng = np.random.default_rng(7)
    pick = rng.integers(0, G, G)
    cnt = np.bincount(pick, minlength=G)
    codes = pd.factorize(df["unit"])[0]
    df["w"] = cnt[codes].astype(float)
    out = med2s_multi_ci(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="unit", _picks=[pick])
    d = out["draws"].iloc[0]
    rw = med2s_multi(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="unit", weights="w")
    assert _same(d["total"], rw.r["total"], 1e-9) and _same(d["nie"], rw.r["nie"], 1e-9)
    for j in range(2):
        assert _same(d[f"b{j+1}"], rw.v["b"][j], 1e-9), (d[f"b{j+1}"], rw.v["b"][j])
        assert _same(d[f"a{j+1}"], rw.v["a"][j], 1e-9)


def test_boot_random_reps_run(two):
    df, _ = two
    out = med2s_multi_ci(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="unit", reps=20, seed=3)
    assert len(out["draws"]) == 20 and "error" not in out["draws"]
    ci = out["ci"].set_index("stat")
    assert np.all(ci["lo"] <= ci["hi"])


# ---------------------------------------------------------------- clusters above units (r3)

from multi_dgp import simulate_clustered  # noqa: E402


@pytest.fixture(scope="module")
def clus():
    return simulate_clustered(clusters=12, per_cluster=6, seed=21)


def test_boot_clustered_identity(clus):
    """Clusters above units: drawing every cluster once reproduces the point estimate."""
    df, _ = clus
    G = df["cl"].nunique()
    out = med2s_multi_ci(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="cl",
                         _picks=[np.arange(G)])
    d, p = out["draws"].iloc[0], out["point"]
    assert _same(d["total"], p.r["total"], 1e-11) and _same(d["nie"], p.r["nie"], 1e-11)
    for j in range(2):
        assert _same(d[f"b{j+1}"], p.v["b"][j], 1e-11)


def test_boot_clustered_duplicates_equal_weights(clus):
    """Clusters above units: a draw with repeated clusters equals the estimate with each unit
    weighted by its cluster's count; every unit of a repeated cluster becomes its own unit."""
    df, _ = clus
    df = df.copy()
    G = df["cl"].nunique()
    pick = np.random.default_rng(4).integers(0, G, G)
    cnt = np.bincount(pick, minlength=G)
    codes = pd.factorize(df["cl"])[0]
    df["w"] = cnt[codes].astype(float)
    out = med2s_multi_ci(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="cl", _picks=[pick])
    d = out["draws"].iloc[0]
    rw = med2s_multi(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="cl", weights="w")
    assert _same(d["total"], rw.r["total"], 1e-9) and _same(d["nie"], rw.r["nie"], 1e-9)
    for j in range(2):
        assert _same(d[f"b{j+1}"], rw.v["b"][j], 1e-9) and _same(d[f"a{j+1}"], rw.v["a"][j], 1e-9)


def test_clustered_dgp_shape():
    df, _ = simulate_clustered(clusters=50, per_cluster=1, periods=28, n_treated=18, cohorts=(8, 24), seed=2)
    assert df["unit"].nunique() == 50 and df.groupby("cl")["D"].max().sum() == 18
    assert (df.groupby("cl")["unit"].nunique() == 1).all()
    dk, _ = simulate_clustered(clusters=50, sizes="skewed", seed=3)
    s = dk.groupby("cl")["unit"].nunique()
    assert s.min() >= 1 and s.max() > 5 * s.median()
    # adoption is by cluster: every unit of a cluster shares the first treated period
    first = dk[dk.D == 1].groupby("unit")["time"].min().rename("f").reset_index().merge(
        dk[["unit", "cl"]].drop_duplicates(), on="unit")
    assert (first.groupby("cl")["f"].nunique() == 1).all()


def test_string_columns_refused(two):
    """As med2s() since 1.1.4: a string column is refused, not coerced to NaN."""
    df, _ = two
    df = df.copy()
    df["M2s"] = df["M2"].astype(str)
    df.loc[df.index[:5], "M2s"] = "n/a"
    with pytest.raises(Exception, match="M2s is not numeric"):
        med2s_multi(df, "Y", ["M1", "M2s"], ["unit", "time"], "D", cluster="unit")
    df["cls"] = "c" + df["unit"].astype(str)          # a string cluster is still fine
    r = med2s_multi(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="cls")
    assert np.isfinite(r.r["nie"])


def test_dgp_problems_off_is_unchanged():
    """multi_dgp r4: with every MM6 problem at 0 the panel and truths are identical to r3's."""
    a, ta = simulate(units=60, seed=9, rho_eta=0.3, h=0.2)
    b_, tb = simulate(units=60, seed=9, rho_eta=0.3, h=0.2, trend2=0.0, antic2=0.0, gdelta2=0.0,
                      gtau=0.0, kappa=0.0)
    pd.testing.assert_frame_equal(a, b_)
    assert ta["nie"] == tb["nie"] and ta["nde"] == tb["nde"]


def test_dgp_growth_truth():
    """With growth, a2 and the NDE truths are the treated-row means of the shift and the direct effect."""
    df, t = simulate(units=3000, seed=4, gdelta2=0.1, gtau=0.15, sd_eta=(0.0, 0.0), sd_n=0.0)
    first = df[df.D == 1].groupby("unit")["time"].transform("min")
    ev = (df.loc[df.D == 1, "time"] - first).mean()
    assert df.notna().all().all()
    assert abs(t["a"][1] - (0.6 + 0.1 * ev)) < 1e-12 and abs(t["nde"] - (0.5 + 0.15 * ev)) < 1e-12


# ---------------------------------------------------------------- Stata's med2s_ci (r5)

STATA_RUNS = {"mm": ("mm3", ["M1", "M2", "M3"], None), "mm2w": ("mm2", ["M1", "M2"], "wt")}


def stata_replay(data_dir, pfx):
    """med2s_multi_ci on the bsample draws of Stata's med2s_ci run `pfx`
    (stata_multi_bootstrap_draws.do)."""
    panel, meds, w = STATA_RUNS[pfx]
    df = pd.read_csv(data_dir / f"{panel}.csv")
    dr = pd.read_csv(data_dir / f"{pfx}_stata_bs_draws.csv")
    codes, labels = pd.factorize(df["state"])
    pos = {int(lab): i for i, lab in enumerate(labels)}
    picks = [np.array([pos[int(s)] for s in g.sort_values("k")["state"]])
             for _, g in dr.groupby("rep")]
    return med2s_multi_ci(df, "Y", meds, ["unit", "time"], "D", cluster="state", weights=w,
                          _picks=picks)


@pytest.mark.parametrize("pfx", list(STATA_RUNS))
def test_stata_med2s_ci_replay(data_dir, pfx):
    """Stata's med2s_ci with several mediators (stata_multi_bootstrap_draws.do; mm3, and mm2
    weighted): replaying its bsample draws gives the same draws, intervals and SEs."""
    st = pd.read_csv(data_dir / f"{pfx}_stata_bs_stats.csv")
    ci = pd.read_csv(data_dir / f"{pfx}_stata_bs_ci.csv").set_index("name")
    out = stata_replay(data_dir, pfx)
    name = {"dev_nie": "nie", "dev_nde": "nde"}
    for k in (1, 2, 3):
        name.update({f"a_{k}": f"a{k}", f"b_dev_{k}": f"b{k}", f"dev_nie_{k}": f"nie{k}",
                     f"lowsignal_{k}": f"lowsignal{k}"})
    bad = []
    for _, row in st[st["name"] != "rc"].iterrows():
        py = float(out["draws"].iloc[int(row["rep"]) - 1][name.get(row["name"], row["name"])])
        if not _same(float(row["value"]), py, 1e-10):
            bad.append((row["rep"], row["name"], row["value"], py))
    assert not bad, bad[:10]
    pci = out["ci"].set_index("stat")
    for s, r in ci.iterrows():
        p = pci.loc[name.get(s, s)]
        for a, b in (("lo", "lo"), ("hi", "hi"), ("bse", "se"), ("nv", "reps")):
            assert _same(float(r[a]), float(p[b]), 1e-10), (s, a, r[a], p[b])


# ---------------------------------------------------------------- review fixes (r6, 2026-12-28)

def test_time_invariant_x_is_omitted_not_fatal(data_dir):
    """An x() column constant within unit is absorbed by the unit effect: areg omits it.
    It must not make the unadjusted b missing (it did before r6); with one mediator the
    values equal med2s(); with two, adding it changes nothing (it is omitted)."""
    df = pd.read_csv(data_dir / "mm2.csv")
    df["xti"] = df.groupby("unit")["xc"].transform("first")
    kw = dict(absorb=["unit", "time"], treatment="D", cluster="state", adjust="none")
    r1 = med2s(df, "Y", "M1", x=["xti"], **kw)
    m1 = med2s_multi(df, "Y", ["M1"], x=["xti"], **kw)
    assert _same(m1.v["b_unadj"][0], r1.r["b_dev_unadj"]) and _same(m1.r["nie"], r1.r["dev_nie"])
    m2 = med2s_multi(df, "Y", ["M1", "M2"], x=["xti"], **kw)
    m2n = med2s_multi(df, "Y", ["M1", "M2"], **kw)
    assert np.all(np.isfinite(m2.v["b_unadj"])) and np.isfinite(m2.r["nie"])
    for s in ("b_unadj", "b_unadj_se"):
        assert np.allclose(m2.v[s], m2n.v[s], rtol=1e-12, atol=0)
    # Stata 18 areg on this panel (stata-multimed, 2026-12-28): K = 1 b_dev_se and
    # K = 2 b_dev_unadj_se_k with x(xti) adjust(none). med2s() gives the same since the
    # 1.1.0 fix on main (49d99dd; it counted the absorbed column: 0.0312808729).
    assert abs(m1.v["b_unadj_se"][0] - 0.0312576933365495968) < 1e-13
    assert abs(r1.r["b_dev_se"] - 0.0312576933365495968) < 1e-13
    assert np.allclose(m2.v["b_unadj_se"], [0.0344428406151829972, 0.0397479012084318018], rtol=1e-12)


def test_boot_missing_unit_ids_left_out(clus):
    """Rows with a missing unit id are outside the estimate; the bootstrap must leave them
    out too (they were resampled into a fake unit). The identity draw equals the point."""
    df, _ = clus
    df = df.copy()
    df["unit"] = df["unit"].astype(float)
    df.loc[df.index[[3, 40, 77]], "unit"] = np.nan
    G = df["cl"].nunique()
    out = med2s_multi_ci(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="cl",
                         keep_singletons=True, _picks=[np.arange(G)])
    d, p = out["draws"].iloc[0], out["point"]
    assert _same(d["total"], p.r["total"], 1e-11) and _same(d["nie"], p.r["nie"], 1e-11)


def test_boot_any_error_is_a_failed_rep(two, monkeypatch):
    """Any exception in a replicate is a failed rep (nfail), not an abort, and failed reps
    are not counted as undefined."""
    import med2s.multi as mm
    df, _ = two
    G = df["unit"].nunique()
    real, calls = mm.med2s_multi, {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 3:                       # the second replicate
            raise ValueError("boom")
        return real(*a, **k)
    monkeypatch.setattr(mm, "med2s_multi", flaky)
    out = mm.med2s_multi_ci(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="unit",
                            _picks=[np.arange(G)] * 3)
    assert out["nfail"] == 1 and out["undefined"] == 0
    assert out["draws"]["error"].notna().sum() == 1 and "boom" in out["draws"]["error"].dropna().iloc[0]
    assert (out["ci"]["reps"] == 2).all()
