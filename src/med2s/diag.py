"""med2s_diag: anticipation check, placebo grid, unit-trend and joint-growth tests, clusters.

A port of the Stata package's med2s_diag.ado (1.0.0) and the Mata behind it
(_med2s_att, _med2s_growthes). Every returned scalar keeps its Stata r() name.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .estimate import Med2sError, _group_index, _unit_min, _pmom, med2s
from .firststage import first_stage, hdfe_scores

NAN = float("nan")


def _reldif(a, b):
    """Stata reldif(): |a - b| / (|b| + 1)."""
    if not (np.isfinite(a) and np.isfinite(b)):
        return NAN
    return abs(a - b) / (abs(b) + 1)


def _csum(cl, s):
    _, inv = np.unique(cl, return_inverse=True)
    if s.ndim == 1:
        return np.bincount(inv, weights=s)
    return np.column_stack([np.bincount(inv, weights=s[:, j]) for j in range(s.shape[1])])


@dataclass
class Med2sDiag:
    r: dict = field(default_factory=dict)
    placebo: pd.DataFrame | None = None
    tests: tuple = ()

    def __getitem__(self, k):
        return self.r[k]

    def summary(self) -> str:
        r = self.r
        f = lambda v, w=10, d=4: (" " * (w - 1) + ".") if not np.isfinite(v) else f"{v:{w}.{d}f}"
        L = ["-" * 78, "med2s_diag -- tests: " + " ".join(self.tests), "-" * 78]
        if "anticipation" in self.tests:
            L += [f"ANTICIPATION: pre-adoption ATTs over {r['ant_k']:.0f} period(s) ({r['ant_n']:.0f} rows)",
                  f"  Y  ATT {f(r['ant_total'])}  se {f(r['ant_total_se'])}  p {f(r['ant_total_p'])}",
                  f"  M  ATT {f(r['ant_a'])}  se {f(r['ant_a_se'])}  p {f(r['ant_a_p'])}",
                  "  -> ANTICIPATION (either p < 0.025): raise anticipation." if r["ant_flag"] == 1 else
                  "  -> no pre-adoption shift detected (weak evidence when only M anticipates)."]
        if "placebo" in self.tests and self.placebo is not None:
            L += ["PLACEBO GRID (b_adj should be stable across windows)",
                  self.placebo.to_string(index=False, float_format=lambda v: f"{v:.4f}")]
        if "trend" in self.tests:
            L += ["UNIT TRENDS: unit-specific trends in untreated first-stage residuals",
                  f"  M (gate) F {f(r['trend_m_f'], 8, 3)}  t {f(r['trend_m_t'], 7, 2)}  p {f(r['trend_m_p'])}",
                  f"  Y        F {f(r['trend_y_f'], 8, 3)}  t {f(r['trend_y_t'], 7, 2)}  p {f(r['trend_y_p'])}",
                  f"  unit trend slopes Y on M: beta {f(r['trend_slope'])}, corr {f(r['trend_corr'], 6, 3)}",
                  "  -> UNIT TRENDS IN M (p < 0.05): report as a limitation." if r["trend_flag"] == 1 else
                  "  -> no unit trends detected in M.",
                  f"JOINT GROWTH: event-time slopes over {r['growth_ne']:.0f} event times",
                  f"  a-path         slope {f(r['growth_a_slope'])}  se {f(r['growth_a_se'])}  p {f(r['growth_a_p'])}",
                  f"  direct effect  slope {f(r['growth_nde_slope'])}  se {f(r['growth_nde_se'])}  p {f(r['growth_nde_p'])}",
                  ("  -> JOINT GROWTH (both p < 0.05); predicted b bias "
                   + ("UPWARD" if r["growth_dir"] > 0 else "DOWNWARD") + ".") if r["growth_flag"] == 1 else
                  "  -> no joint growth detected." if r["growth_flag"] == 0 else
                  "  -> joint-growth test not computed."]
        if "clusters" in self.tests:
            L += [f"CLUSTERS: G {r['cl_G']:.0f}, with treated rows {r['cl_G_treated']:.0f}, "
                  f"units {r['cl_units']:.0f}, effective G {r['cl_G_eff']:.1f}"
                  + ("" if r["cl_nested"] == 1 else "  (units NOT nested in clusters)")]
        L.append("-" * 78)
        return "\n".join(L)

    def __repr__(self):
        return self.summary()


# ------------------------------------------------------------ pieces

def _pseudo(T, D, unit_codes, nunits, touse, gap, k):
    tix = _group_index(T, touse)
    aix = _unit_min(unit_codes, tix, touse & (D == 1), nunits)
    if np.any(touse & (D == 0) & np.isfinite(aix) & (tix > aix)):
        raise Med2sError("placebo requires absorbing treatment")
    lag = aix - tix
    Dp = D.copy()
    Dp[touse & (D == 0) & np.isfinite(aix) & (lag >= gap + 1) & (lag <= gap + k)] = 1
    return Dp


def _patt(y, fes, Dp, rows, covars, cl, keep_singletons):
    """_med2s_patt: placebo ATT = mean first-stage residual over pseudo-treated
    rows, with the did2s first-stage-corrected cluster SE."""
    u, info = first_stage(y, fes, Dp, rows, covars, keep_singletons=keep_singletons,
                          return_design=True)
    des, idx, uk, tk = info["design"], info["idx"], info["u_k"], info["treat_k"]
    Dk = tk.astype(float)
    b = float(Dk @ uk / (Dk @ Dk))
    u2 = uk - b * Dk
    S = hdfe_scores(des, Dk[:, None], u2, uk * (1 - Dk))
    A = _csum(cl[idx], S[:, 0])
    se = math.sqrt(float(A @ A)) / float(Dk @ Dk)
    return b, se


def _trend_test(uY, uM, T, unit_codes, cl, urows):
    out = {k: NAN for k in "trend_m_share trend_y_share trend_m_f trend_y_f trend_m_p trend_y_p trend_m_q trend_m_dfr "
           "trend_corr trend_slope trend_nunits trend_G trend_m_t trend_y_t".split()}
    out["trend_ref"] = 0
    u = unit_codes[urows]
    _, inv = np.unique(u, return_inverse=True)
    nu = inv.max() + 1
    cnt = np.bincount(inv, minlength=nu)
    t = T[urows].astype(float)
    tbar = np.bincount(inv, weights=t, minlength=nu) / cnt
    dt = t - tbar[inv]
    sxx = np.bincount(inv, weights=dt ** 2, minlength=nu)
    tag = sxx > 0
    # a unit's cluster: its first untreated row's cluster (units nest in clusters)
    first_row = np.full(nu, -1)
    for j in range(len(inv) - 1, -1, -1):
        first_row[inv[j]] = j
    ucl = cl[urows][first_row]
    nur = int(urows.sum())
    slopes = {}
    for lv, rv in (("m", uM), ("y", uY)):
        r = rv[urows]
        rbar = np.bincount(inv, weights=r, minlength=nu) / cnt
        dr = r - rbar[inv]
        sxy = np.bincount(inv, weights=dt * dr, minlength=nu)
        sl = np.where(tag, sxy / np.where(tag, sxx, 1), np.nan)
        sse = np.where(tag, sl ** 2 * sxx, np.nan)
        ESS = float(np.nansum(sse))
        q = int(tag.sum())
        TSS = float(dr @ dr)
        slopes[lv] = sl[tag]
        if TSS > 0 and q > 0:
            out[f"trend_{lv}_share"] = ESS / TSS
            dfr = nur - 2 * q
            if dfr > 0 and TSS > ESS:
                F = (ESS / q) / ((TSS - ESS) / dfr)
                out[f"trend_{lv}_f"] = F
                out[f"trend_{lv}_p"] = float(stats.f.sf(F, q, dfr))
                if lv == "m":
                    out["trend_m_q"], out["trend_m_dfr"] = q, dfr
                s2 = (TSS - ESS) / dfr
                z = sse[tag] / s2 - 1
                cg = _csum(ucl[tag], z)
                G = len(cg)
                if 1 < G < q:
                    V = G / (G - 1) * float(((cg - cg.mean()) ** 2).sum())
                    if V > 0:
                        tt = float(cg.sum()) / math.sqrt(V)
                        out[f"trend_{lv}_t"] = tt
                        out[f"trend_{lv}_p"] = float(stats.t.sf(tt, G - 1))
                        out["trend_ref"] = 1
                        out["trend_G"] = G
    out["trend_nunits"] = int(tag.sum())
    if out["trend_nunits"] > 2:
        sm, sy = slopes["m"], slopes["y"]
        out["trend_corr"] = float(np.corrcoef(sm, sy)[0, 1])
        smc = sm - sm.mean()
        out["trend_slope"] = float(smc @ (sy - sy.mean()) / (smc @ smc))
    return out


def _slope(x, y):
    xc = x - x.mean()
    return float(xc @ (y - y.mean()) / (xc @ xc))


# ------------------------------------------------------------ main

def med2s_diag(data: pd.DataFrame, outcome: str, mediator: str, absorb: list[str], treatment: str,
               cluster: str, tests=("anticipation", "placebo", "trend", "clusters"),
               unitvar: str | None = None, timevar: str | None = None, x=None, covars=None,
               covarsm=None, anticipation: int = 0, adjgap: int = 1, adjk: int = 3,
               gap=(0, 1, 2, 3), k=(3,), antk: int = 2, minsupp: float = 0.5,
               sigcrit=1.645, keep_singletons: bool = False) -> Med2sDiag:
    """Diagnostics for med2s (port of Stata med2s_diag). Cheap: no bootstrap."""
    if isinstance(tests, str):
        tests = ("anticipation", "placebo", "trend", "clusters") if tests in ("all", "") else tuple(tests.split())
    for t in tests:
        if t not in ("anticipation", "placebo", "trend", "clusters"):
            raise Med2sError(f"unknown test {t}")
    absorb = list(absorb)
    unitvar = unitvar or absorb[0]
    timevar = timevar or (absorb[1] if len(absorb) > 1 else None)
    if timevar is None:
        raise Med2sError("med2s_diag needs timevar (absorb has no second term)")
    covarsm = covars if covarsm is None else covarsm
    df = data
    num = lambda c: pd.to_numeric(df[c], errors="coerce").to_numpy(float)
    Y, M, D = num(outcome), num(mediator), num(treatment)
    fes = [num(c) for c in absorb]
    U, T = num(unitvar), num(timevar)
    touse0 = np.isfinite(Y) & np.isfinite(M) & np.isfinite(D) & np.isfinite(U) & np.isfinite(T)
    for f in fes:
        touse0 &= np.isfinite(f)
    Xs = np.column_stack([num(c) for c in x]) if x else None
    if Xs is not None:
        touse0 &= np.all(np.isfinite(Xs), axis=1)
    clraw = df[cluster]
    touse0 &= clraw.notna().to_numpy() & (clraw.astype(str).str.len() > 0).to_numpy()
    cl = pd.factorize(clraw)[0]
    if np.any(touse0 & ~np.isin(D, (0, 1))):
        raise Med2sError(f"treatment {treatment} must be coded 0/1")
    D = np.where(np.isfinite(D), D, 0).astype(int)
    unit_codes = np.maximum(pd.factorize(pd.Series(U))[0], 0)
    nunits = unit_codes.max() + 1
    CQ = np.column_stack([num(c) for c in covars]) if covars else None
    CQm = np.column_stack([num(c) for c in covarsm]) if covarsm else None

    touse = touse0.copy()
    antic_n = 0
    if anticipation > 0:
        tix = _group_index(T, touse)
        aix = _unit_min(unit_codes, tix, touse & (D == 1), nunits)
        lag = aix - tix
        drop = touse & (D == 0) & np.isfinite(aix) & (lag >= 1) & (lag <= anticipation)
        antic_n = int(drop.sum())
        touse &= ~drop
    mkw = dict(cluster=cluster, unitvar=unitvar, timevar=timevar, x=x, covars=covars,
               covarsm=covarsm, anticipation=anticipation, sigcrit=sigcrit,
               keep_singletons=keep_singletons)
    sub0 = df.loc[touse0]
    R = {}

    if "anticipation" in tests:
        Dp = _pseudo(T, D, unit_codes, nunits, touse, anticipation, antk)
        ant_n = int((touse & (D == 0) & (Dp == 1)).sum())
        if ant_n == 0:
            raise Med2sError(f"anticipation check: no pre-adoption rows at gap 0, k {antk}")
        rows = touse & (D == 0)
        for v, yv, cq in (("total", Y, CQ), ("a", M, CQm)):
            b, se = _patt(yv, fes, Dp, rows, cq, cl, keep_singletons)
            z = b / se
            R.update({f"ant_{v}": b, f"ant_{v}_se": se, f"ant_{v}_z": z,
                      f"ant_{v}_p": 2 * stats.norm.sf(abs(z))})
        R["ant_flag"] = int(R["ant_total_p"] < 0.025 or R["ant_a_p"] < 0.025)
        R["ant_n"], R["ant_k"] = ant_n, antk

    placebo = None
    if "placebo" in tests:
        rows_out = []
        for g in gap:
            for kk in k:
                try:
                    r = med2s(sub0, outcome, mediator, absorb, treatment, adjust="placebo",
                              adjgap=g, adjk=kk, **mkw).r
                    rows_out.append((g, kk, r["pl_n"], r["b_pl"], r["b_pl_se"], r["sshare"], r["sig_t"],
                                     r["b_dev"], r["dev_nie"], r["pl_adopt_idx"], r["pl_npre"]))
                except Med2sError:
                    rows_out.append((g, kk, 0) + (NAN,) * 8)
        placebo = pd.DataFrame(rows_out, columns="gap k N b_pl b_pl_se signal t_d b_adj nie adopt_idx npre".split())
        if (placebo.N == 0).all():
            raise Med2sError("placebo grid: every (gap, k) window failed")

    if "trend" in tests:
        uY, iY = first_stage(Y, fes, D, touse, CQ, keep_singletons=keep_singletons)
        uM, iM = first_stage(M, fes, D, touse, CQm, keep_singletons=keep_singletons)
        est = touse & np.isfinite(uY) & np.isfinite(uM)
        trrows, urows = est & (D == 1), est & (D == 0)
        R.update(_trend_test(uY, uM, T, unit_codes, cl, urows))
        R["trend_flag"] = int(np.isfinite(R["trend_m_p"]) and R["trend_m_p"] < 0.05)
        b_adj = med2s(sub0, outcome, mediator, absorb, treatment, adjust="placebo",
                      adjgap=adjgap, adjk=adjk, **mkw).r["b_dev"]
        R.update(_growth_test(Y, M, uY, uM, D, T, fes, unit_codes, nunits, cl, touse, est, trrows,
                         urows, b_adj, minsupp, CQ, CQm, Xs, adjgap, adjk, anticipation,
                         keep_singletons))

    if "clusters" in tests:
        c = cl[touse]
        G_ids, ccount = np.unique(c, return_counts=True)
        n = int(touse.sum())
        hhi = float(((ccount / n) ** 2).sum())
        trc = np.unique(c[D[touse] == 1])
        u = unit_codes[touse]
        cmin = pd.Series(c).groupby(u).transform("min").to_numpy()
        cmax = pd.Series(c).groupby(u).transform("max").to_numpy()
        R.update(cl_G=len(G_ids), cl_G_treated=len(trc), cl_units=len(np.unique(u)),
                 cl_hhi=hhi, cl_G_eff=1 / hhi, cl_nested=int(np.all(cmin == cmax)))

    R.update(anticipation=anticipation, antic_n=antic_n)
    return Med2sDiag(r={k: float(v) for k, v in R.items()}, placebo=placebo, tests=tuple(tests))


def _growth_test(Y, M, uY, uM, D, T, fes, unit_codes, nunits, cl, touse, est, trrows, urows, b_adj,
            minsupp, CQ, CQm, Xs, adjgap, adjk, anticipation, keep_singletons):
    out = {k: NAN for k in ("growth_ne growth_a_slope growth_nde_slope growth_a_rate growth_nde_rate growth_a_mean "
                            "growth_nde_mean growth_a_se growth_a_z growth_a_p growth_nde_se growth_nde_z growth_nde_p growth_flag "
                            "growth_dir growth_G growth_esdiff growth_nde_se_fixed growth_b_se growth_nde_bcov growth_bdiff").split()}
    tix = _group_index(T, touse)
    aix = _unit_min(unit_codes, tix, touse & (D == 1), nunits)
    et = np.where(touse & np.isfinite(aix), tix - aix, np.nan)
    uMbar0, uYbar0 = uM[urows].mean(), uY[urows].mean()
    base = trrows & (et >= 0)
    ets = et[base]
    lev_all, nunit_e = np.unique(ets, return_counts=True)        # one row per unit per period
    n0 = nunit_e[lev_all == 0][0] if np.any(lev_all == 0) else NAN
    etk = np.full(len(Y), np.nan)
    if np.isfinite(n0) and n0 > 0 and np.isfinite(b_adj):
        ok_lev = lev_all[nunit_e >= minsupp * n0]
        keep = base & np.isin(et, ok_lev)
        levs = np.unique(et[keep])
        a_e = np.array([uM[keep & (et == e)].mean() for e in levs])
        t_e = np.array([uY[keep & (et == e)].mean() for e in levs])
        out["growth_ne"] = len(levs)
        etk[keep] = et[keep]
        if len(levs) >= 3:
            aa = a_e - uMbar0
            nde = (t_e - uYbar0) - b_adj * aa
            out["growth_a_mean"], out["growth_nde_mean"] = aa.mean(), nde.mean()
            out["growth_a_slope"], out["growth_nde_slope"] = _slope(levs, aa), _slope(levs, nde)
            if abs(out["growth_a_mean"]) > 1e-8:
                out["growth_a_rate"] = out["growth_a_slope"] / abs(out["growth_a_mean"])
            if abs(out["growth_nde_mean"]) > 1e-8:
                out["growth_nde_rate"] = out["growth_nde_slope"] / abs(out["growth_nde_mean"])
    if not (np.isfinite(out["growth_ne"]) and out["growth_ne"] >= 3 and np.isfinite(b_adj)):
        return out

    # influence of the adjusted b on itself (_med2s_bpsi)
    psib = np.zeros(len(Y))
    Dp = _pseudo(T, D, unit_codes, nunits, touse, adjgap + anticipation, adjk)
    pre = touse & (D == 0)
    uYp, _ = first_stage(Y, fes, Dp, pre, CQ, keep_singletons=keep_singletons)
    uMp, _ = first_stage(M, fes, Dp, pre, CQm, keep_singletons=keep_singletons)
    plrows = pre & np.isfinite(uYp) & np.isfinite(uMp) & (Dp == 1)
    m1, rm1 = _pmom(uY, uM, unit_codes, trrows, Xs, nose=True)
    _, ry1 = _pmom(uM, uY, unit_codes, trrows, Xs, nose=True)
    m0, rm0 = _pmom(uYp, uMp, unit_codes, plrows, Xs, nose=True)
    _, ry0 = _pmom(uMp, uYp, unit_codes, plrows, Xs, nose=True)
    df1, df0 = m1["n"] - m1["q"], m0["n"] - m0["q"]
    pxy1, pxx1 = (ry1 * rm1)[trrows], (rm1 ** 2)[trrows]
    pxy0, pxx0 = (ry0 * rm0)[plrows], (rm0 ** 2)[plrows]
    v1, v0 = pxx1.sum() / df1, pxx0.sum() / df0
    d = v1 - v0
    b_rep = NAN
    if df1 > 0 and df0 > 0 and np.isfinite(d) and d > 0:
        b_rep = (pxy1.sum() / df1 - pxy0.sum() / df0) / d
        z1 = pxy1 - b_rep * pxx1
        z0 = pxy0 - b_rep * pxx0
        psib[trrows] = (z1 - z1.mean()) / (df1 * d)
        psib[plrows] = -(z0 - z0.mean()) / (df0 * d)
    out["growth_bdiff"] = _reldif(b_rep, b_adj)

    # event-study scores on the estimation rows (_med2s_growthes)
    estk = est.copy()
    uy, iy = first_stage(Y, fes, D, estk, CQ, screen_ident=False, keep_singletons=True, return_design=True)
    um, im = first_stage(M, fes, D, estk, CQm, screen_ident=False, keep_singletons=True, return_design=True)
    idx = iy["idx"]
    assert np.array_equal(idx, im["idx"])
    e_k = etk[idx]
    lev = np.unique(e_k[np.isfinite(e_k)])
    K = len(lev)
    if K < 3:
        return out
    X2 = np.column_stack([(e_k == L).astype(float) for L in lev])
    bread = np.linalg.inv(X2.T @ X2)
    uyk, umk = iy["u_k"], im["u_k"]
    by, bm = bread @ (X2.T @ uyk), bread @ (X2.T @ umk)
    tk = iy["treat_k"].astype(float)
    SY = hdfe_scores(iy["design"], X2, uyk - X2 @ by, uyk * (1 - tk))
    SM = hdfe_scores(im["design"], X2, umk - X2 @ bm, umk * (1 - tk))
    c = cl[idx]
    AY, AM, pb = _csum(c, SY), _csum(c, SM), _csum(c, psib[idx])
    w = lev - lev.mean()
    w = w / (w @ w)
    bw = bread @ w
    sa = float(w @ bm)
    sn = float(w @ (by - b_adj * bm))
    gnf = (AY - b_adj * AM) @ bw
    ga = AM @ bw
    gn = gnf - sa * pb
    out.update(growth_a_se=math.sqrt(ga @ ga), growth_nde_se=math.sqrt(gn @ gn), growth_G=len(pb),
               growth_nde_se_fixed=math.sqrt(gnf @ gnf), growth_b_se=math.sqrt(pb @ pb),
               growth_nde_bcov=float(gnf @ pb))
    if out["growth_a_se"] > 0 and out["growth_nde_se"] > 0:
        out["growth_a_z"], out["growth_nde_z"] = sa / out["growth_a_se"], sn / out["growth_nde_se"]
        out["growth_a_p"] = 2 * stats.norm.sf(abs(out["growth_a_z"]))
        out["growth_nde_p"] = 2 * stats.norm.sf(abs(out["growth_nde_z"]))
        out["growth_flag"] = int(out["growth_a_p"] < 0.05 and out["growth_nde_p"] < 0.05)
        out["growth_dir"] = float(np.sign(sa * sn))
    out["growth_esdiff"] = max(_reldif(sa, out["growth_a_slope"]), _reldif(sn, out["growth_nde_slope"]))
    return out
