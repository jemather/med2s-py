"""med2s_diag: anticipation check, placebo grid, unit-trend and joint-growth tests, clusters.

A port of the Stata package's med2s_diag.ado (1.1.0) and the Mata behind it
(_med2s_att, _med2s_growthes). Every returned scalar keeps its Stata r() name.

1.1.0 (2026-12-14): weights= (constant within unit), as Stata: did2s-weighted anticipation
ATTs and corrected SEs; the placebo grid re-runs med2s with the weights; the
unit-trend statistic still counts each unit once (its beta and correlation
are weighted); joint-growth profiles, scores and b's influence are weighted;
effective G uses weight shares.
1.1.0 (2026-12-16): compact display (as Stata med2s_diag): header with obs,
clusters, units; one short table per test and a one-line verdict. The placebo
grid shows N, b_pl, t_d, b_adj, NIE (headline window starred); every other
column stays in `placebo`. Results unchanged.
1.1.0 (2026-12-27): string columns are refused (outcome, mediator, treatment,
absorb, unitvar, timevar, x, covars, covarsm, weights), as med2s and Stata;
they were coerced to NaN and their rows dropped silently.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from . import _display as D
from .estimate import Med2sError, _check_weights, _require_numeric, _group_index, _unit_min, _pmom, med2s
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
    info: dict = field(default_factory=dict)     # names and counts for the display

    def __getitem__(self, k):
        return self.r[k]

    def summary(self) -> str:
        """The compact display (1.1.0): one short table per test and a
        one-line verdict. Every value it leaves out is in `r` / `placebo`."""
        r, i = self.r, self.info
        L = ["", D.header("med2s diagnostics", "Number of obs", D.fc(i.get("N"))),
             D.header("Outcome:   " + D.abbrev(i.get("outcome", ""), 32), "Clusters", D.fc(i.get("G"))),
             D.header("Mediator:  " + D.abbrev(i.get("mediator", ""), 32), "Units", D.fc(i.get("units"))),
             D.header("Treatment: " + D.abbrev(i.get("treatment", ""), 32),
                      *(("Weights", D.abbrev(i["weights"], 10)) if i.get("weights") else ()))]
        if "anticipation" in self.tests:
            where = "the anticipation window" if r.get("anticipation", 0) > 0 else "adoption"
            L += ["", f"Anticipation: ATT in the {r['ant_k']:.0f} period(s) before {where} "
                      f"({r['ant_n']:.0f} rows)",
                  D.hline("-"), D.at((14, "|"), (23, "ATT"), (30, "Std err"), (46, "z"), (54, "P>|z|")),
                  D.hline("+"),
                  D.trow("Y", [r["ant_total"], r["ant_total_se"], r["ant_total_z"], r["ant_total_p"]],
                         fmts=["g", "g", "2", "3"]),
                  D.trow("M", [r["ant_a"], r["ant_a_se"], r["ant_a_z"], r["ant_a_p"]],
                         fmts=["g", "g", "2", "3"]),
                  D.hline("-"),
                  "Pre-adoption shift (p < .025): raise anticipation." if r["ant_flag"] == 1 else
                  "No shift detected (flag: p < .025); low power: set anticipation generously."]
        if "placebo" in self.tests and self.placebo is not None:
            L += ["", "Placebo grid: b should be stable across windows", D.hline("-"),
                  f"{'gap':>5}{'k':>5}   |" + "".join(f"{h:>11}" for h in ("N", "b_pl", "t_d", "b_adj", "NIE")),
                  D.hline("+"),
                  f"{'treated':>12} |{'':11}  {D.g(i.get('real_b'))}"]
            for _, p in self.placebo.iterrows():
                star = "*" if (p.gap == i.get("adjgap") and p.k == i.get("adjk")) else ""
                L.append(f"{p.gap:5.0f}{p.k:5.0f}{star:<2} |{D.fc(p.N, 11)}  {D.g(p.b_pl)}  "
                         f"{D.f(p.t_d, 9, 2)}  {D.g(p.b_adj)}  {D.g(p.nie)}")
            L += [D.hline("-"), "* headline window. b_pl: slope on placebo rows (treated: unadjusted b)."]
        if "trend" in self.tests:
            tref = (f"t({r['trend_G'] - 1:.0f}), clustered" if r["trend_ref"] == 1 else
                    f"F({D.f(r['trend_m_q'], 1, 0).strip()}, {D.f(r['trend_m_dfr'], 1, 0).strip()})")
            L += ["", f"Unit trends in untreated residuals ({tref})", D.hline("-"),
                  D.at((14, "|"), (25, "F"), (35, "t"), (42, "P-value")), D.hline("+"),
                  D.trow("M", [r["trend_m_f"], r["trend_m_t"], r["trend_m_p"]], fmts=["2", "2", "3"]),
                  D.trow("Y", [r["trend_y_f"], r["trend_y_t"], r["trend_y_p"]], fmts=["2", "2", "3"]),
                  D.hline("-")]
            if r["trend_flag"] == 1:
                L += [f"Unit trends in M (p < .05): b biased toward {D.g3(r['trend_slope'])} "
                      "(Y-on-M trend slope).", "Report as a limitation."]
            else:
                L.append("No unit trends in M (flag: p < .05).")
            L += ["", f"Joint growth over {D.f(r['growth_ne'], 1, 0).strip()} event times", D.hline("-"),
                  D.at((14, "|"), (21, "Slope"), (30, "Std err"), (42, "P>|z|")), D.hline("+"),
                  D.trow("a-path", [r["growth_a_slope"], r["growth_a_se"], r["growth_a_p"]],
                         fmts=["g", "g", "3"]),
                  D.trow("direct", [r["growth_nde_slope"], r["growth_nde_se"], r["growth_nde_p"]],
                         fmts=["g", "g", "3"]),
                  D.hline("-")]
            if r["growth_flag"] == 1:
                L.append("Joint growth (both p < .05): b biased "
                         + ("upward" if r["growth_dir"] > 0 else "downward") + ". Report as a limitation.")
            elif r["growth_flag"] == 0:
                L.append("No joint growth (flag: both p < .05).")
            else:
                L.append("Not computed: fewer than 3 event times, or b undefined.")
        if "clusters" in self.tests:
            L += ["", f"Clusters: {r['cl_G']:.0f} ({r['cl_G_treated']:.0f} with treated rows); "
                      f"effective {r['cl_G_eff']:.1f}."]
            if r["cl_nested"] != 1:
                L.append("Units are not nested in clusters: some unit is in more than one.")
        return D.fit(L)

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


def _patt(y, fes, Dp, rows, covars, cl, keep_singletons, w=None):
    """_med2s_patt: placebo ATT = (weighted) mean first-stage residual over
    pseudo-treated rows, with the did2s first-stage-corrected cluster SE."""
    u, info = first_stage(y, fes, Dp, rows, covars, keep_singletons=keep_singletons,
                          return_design=True, w=w)
    des, idx, uk, tk, wk = info["design"], info["idx"], info["u_k"], info["treat_k"], info["w_k"]
    Dk = tk.astype(float)
    if wk is None:
        b = float(Dk @ uk / (Dk @ Dk))
        den = float(Dk @ Dk)
    else:
        den = float(Dk @ (wk * Dk))
        b = float(Dk @ (wk * uk)) / den
    u2 = uk - b * Dk
    S = hdfe_scores(des, Dk[:, None], u2, uk * (1 - Dk), w=wk)
    A = _csum(cl[idx], S[:, 0])
    se = math.sqrt(float(A @ A)) / den
    return b, se


def _trend_test(uY, uM, T, unit_codes, cl, urows, w=None):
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
        if w is None:
            out["trend_corr"] = float(np.corrcoef(sm, sy)[0, 1])
            smc = sm - sm.mean()
            out["trend_slope"] = float(smc @ (sy - sy.mean()) / (smc @ smc))
        else:
            # weighted by the unit weights (Stata correlate/regress [aw])
            wu = w[urows][first_row][tag]
            smc = sm - np.sum(wu * sm) / wu.sum()
            syc = sy - np.sum(wu * sy) / wu.sum()
            sxy, sxx, syy = np.sum(wu * smc * syc), np.sum(wu * smc ** 2), np.sum(wu * syc ** 2)
            out["trend_corr"] = float(sxy / math.sqrt(sxx * syy))
            out["trend_slope"] = float(sxy / sxx)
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
               sigcrit=1.645, keep_singletons: bool = False,
               weights: str | None = None) -> Med2sDiag:
    """Diagnostics for med2s (port of Stata med2s_diag). Cheap: no bootstrap.

    `weights` names a column of nonnegative weights, constant within unit, as
    in `med2s`."""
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
    _require_numeric(df, [outcome, mediator, treatment, *absorb, unitvar, timevar,
                          *(x or []), *(covars or []), *(covarsm or []), weights])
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
    Wt = None
    if weights is not None:
        Wt = num(weights)
        touse0 = _check_weights(Wt, touse0, unit_codes, nunits, unitvar)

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
               keep_singletons=keep_singletons, weights=weights)
    sub0 = df.loc[touse0]
    R = {}

    if "anticipation" in tests:
        Dp = _pseudo(T, D, unit_codes, nunits, touse, anticipation, antk)
        ant_n = int((touse & (D == 0) & (Dp == 1)).sum())
        if ant_n == 0:
            raise Med2sError(f"anticipation check: no pre-adoption rows at gap 0, k {antk}")
        rows = touse & (D == 0)
        for v, yv, cq in (("total", Y, CQ), ("a", M, CQm)):
            b, se = _patt(yv, fes, Dp, rows, cq, cl, keep_singletons, w=Wt)
            z = b / se
            R.update({f"ant_{v}": b, f"ant_{v}_se": se, f"ant_{v}_z": z,
                      f"ant_{v}_p": 2 * stats.norm.sf(abs(z))})
        R["ant_flag"] = int(R["ant_total_p"] < 0.025 or R["ant_a_p"] < 0.025)
        R["ant_n"], R["ant_k"] = ant_n, antk

    placebo, real_b = None, NAN
    if "placebo" in tests:
        rows_out, nok = [], 0
        for g in gap:
            for kk in k:
                try:
                    r = med2s(sub0, outcome, mediator, absorb, treatment, adjust="placebo",
                              adjgap=g, adjk=kk, **mkw).r
                    nok += 1
                    if nok == 1:
                        real_b = r["b_dev_unadj"]     # the treated row of the display
                    rows_out.append((g, kk, r["pl_n"], r["b_pl"], r["b_pl_se"], r["sshare"], r["sig_t"],
                                     r["b_dev"], r["dev_nie"], r["pl_adopt_idx"], r["pl_npre"]))
                except Med2sError:
                    rows_out.append((g, kk, 0) + (NAN,) * 8)
        placebo = pd.DataFrame(rows_out, columns="gap k N b_pl b_pl_se signal t_d b_adj nie adopt_idx npre".split())
        if (placebo.N == 0).all():
            raise Med2sError("placebo grid: every (gap, k) window failed")

    if "trend" in tests:
        uY, iY = first_stage(Y, fes, D, touse, CQ, keep_singletons=keep_singletons, w=Wt)
        uM, iM = first_stage(M, fes, D, touse, CQm, keep_singletons=keep_singletons, w=Wt)
        est = touse & np.isfinite(uY) & np.isfinite(uM)
        trrows, urows = est & (D == 1), est & (D == 0)
        R.update(_trend_test(uY, uM, T, unit_codes, cl, urows, w=Wt))
        R["trend_flag"] = int(np.isfinite(R["trend_m_p"]) and R["trend_m_p"] < 0.05)
        b_adj = med2s(sub0, outcome, mediator, absorb, treatment, adjust="placebo",
                      adjgap=adjgap, adjk=adjk, **mkw).r["b_dev"]
        R.update(_growth_test(Y, M, uY, uM, D, T, fes, unit_codes, nunits, cl, touse, est, trrows,
                         urows, b_adj, minsupp, CQ, CQm, Xs, adjgap, adjk, anticipation,
                         keep_singletons, Wt))

    if "clusters" in tests:
        c = cl[touse]
        G_ids, ccount = np.unique(c, return_counts=True)
        if Wt is None:
            n = int(touse.sum())
            hhi = float(((ccount / n) ** 2).sum())
        else:
            # weighted: shares of the total weight
            cw = _csum(c, Wt[touse])
            hhi = float(((cw / cw.sum()) ** 2).sum())
        trc = np.unique(c[D[touse] == 1])
        u = unit_codes[touse]
        cmin = pd.Series(c).groupby(u).transform("min").to_numpy()
        cmax = pd.Series(c).groupby(u).transform("max").to_numpy()
        R.update(cl_G=len(G_ids), cl_G_treated=len(trc), cl_units=len(np.unique(u)),
                 cl_hhi=hhi, cl_G_eff=1 / hhi, cl_nested=int(np.all(cmin == cmax)))

    R.update(anticipation=anticipation, antic_n=antic_n)
    info = dict(N=int(touse.sum()), G=len(np.unique(cl[touse])), units=len(np.unique(unit_codes[touse])),
                outcome=outcome, mediator=mediator, treatment=treatment, weights=weights,
                adjgap=adjgap, adjk=adjk, real_b=real_b)
    return Med2sDiag(r={k: float(v) for k, v in R.items()}, placebo=placebo, tests=tuple(tests),
                     info=info)


def _growth_test(Y, M, uY, uM, D, T, fes, unit_codes, nunits, cl, touse, est, trrows, urows, b_adj,
            minsupp, CQ, CQm, Xs, adjgap, adjk, anticipation, keep_singletons, Wt=None):
    out = {k: NAN for k in ("growth_ne growth_a_slope growth_nde_slope growth_a_rate growth_nde_rate growth_a_mean "
                            "growth_nde_mean growth_a_se growth_a_z growth_a_p growth_nde_se growth_nde_z growth_nde_p growth_flag "
                            "growth_dir growth_G growth_esdiff growth_nde_se_fixed growth_b_se growth_nde_bcov growth_bdiff").split()}
    tix = _group_index(T, touse)
    aix = _unit_min(unit_codes, tix, touse & (D == 1), nunits)
    et = np.where(touse & np.isfinite(aix), tix - aix, np.nan)
    wmean = (lambda v, rows: float(v[rows].mean())) if Wt is None else \
        (lambda v, rows: float(np.sum(Wt[rows] * v[rows]) / np.sum(Wt[rows])))
    uMbar0, uYbar0 = wmean(uM, urows), wmean(uY, urows)
    base = trrows & (et >= 0)
    ets = et[base]
    lev_all, nunit_e = np.unique(ets, return_counts=True)        # one row per unit per period
    n0 = nunit_e[lev_all == 0][0] if np.any(lev_all == 0) else NAN
    etk = np.full(len(Y), np.nan)
    if np.isfinite(n0) and n0 > 0 and np.isfinite(b_adj):
        ok_lev = lev_all[nunit_e >= minsupp * n0]
        keep = base & np.isin(et, ok_lev)
        levs = np.unique(et[keep])
        a_e = np.array([wmean(uM, keep & (et == e)) for e in levs])
        t_e = np.array([wmean(uY, keep & (et == e)) for e in levs])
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
    uYp, _ = first_stage(Y, fes, Dp, pre, CQ, keep_singletons=keep_singletons, w=Wt)
    uMp, _ = first_stage(M, fes, Dp, pre, CQm, keep_singletons=keep_singletons, w=Wt)
    plrows = pre & np.isfinite(uYp) & np.isfinite(uMp) & (Dp == 1)
    m1, rm1 = _pmom(uY, uM, unit_codes, trrows, Xs, nose=True, w=Wt)
    _, ry1 = _pmom(uM, uY, unit_codes, trrows, Xs, nose=True, w=Wt)
    m0, rm0 = _pmom(uYp, uMp, unit_codes, plrows, Xs, nose=True, w=Wt)
    _, ry0 = _pmom(uMp, uYp, unit_codes, plrows, Xs, nose=True, w=Wt)
    df1, df0 = m1["df"], m0["df"]
    w1 = np.ones(int(trrows.sum())) if Wt is None else Wt[trrows]
    w0 = np.ones(int(plrows.sum())) if Wt is None else Wt[plrows]
    pxy1, pxx1 = (ry1 * rm1)[trrows], (rm1 ** 2)[trrows]
    pxy0, pxx0 = (ry0 * rm0)[plrows], (rm0 ** 2)[plrows]
    v1, v0 = (w1 * pxx1).sum() / df1, (w0 * pxx0).sum() / df0
    d = v1 - v0
    b_rep = NAN
    if df1 > 0 and df0 > 0 and np.isfinite(d) and d > 0:
        b_rep = ((w1 * pxy1).sum() / df1 - (w0 * pxy0).sum() / df0) / d
        z1 = pxy1 - b_rep * pxx1
        z0 = pxy0 - b_rep * pxx0
        if Wt is None:
            psib[trrows] = (z1 - z1.mean()) / (df1 * d)
            psib[plrows] = -(z0 - z0.mean()) / (df0 * d)
        else:
            psib[trrows] = w1 * (z1 - np.sum(w1 * z1) / w1.sum()) / (df1 * d)
            psib[plrows] = -w0 * (z0 - np.sum(w0 * z0) / w0.sum()) / (df0 * d)
    out["growth_bdiff"] = _reldif(b_rep, b_adj)

    # event-study scores on the estimation rows (_med2s_growthes)
    estk = est.copy()
    uy, iy = first_stage(Y, fes, D, estk, CQ, screen_ident=False, keep_singletons=True,
                         return_design=True, w=Wt)
    um, im = first_stage(M, fes, D, estk, CQm, screen_ident=False, keep_singletons=True,
                         return_design=True, w=Wt)
    idx = iy["idx"]
    assert np.array_equal(idx, im["idx"])
    e_k = etk[idx]
    lev = np.unique(e_k[np.isfinite(e_k)])
    K = len(lev)
    if K < 3:
        return out
    X2 = np.column_stack([(e_k == L).astype(float) for L in lev])
    wk = iy["w_k"]
    X2w = X2 if wk is None else X2 * wk[:, None]
    bread = np.linalg.inv(X2.T @ X2w)
    uyk, umk = iy["u_k"], im["u_k"]
    by, bm = bread @ (X2w.T @ uyk), bread @ (X2w.T @ umk)
    tk = iy["treat_k"].astype(float)
    SY = hdfe_scores(iy["design"], X2, uyk - X2 @ by, uyk * (1 - tk), w=wk)
    SM = hdfe_scores(im["design"], X2, umk - X2 @ bm, umk * (1 - tk), w=wk)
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
