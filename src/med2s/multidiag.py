"""med2s_multi_diag: med2s_diag for several mediators (PROTOTYPE).

r1, 2026-12-27, chat 1802f1b7 (branch multimed; not part of any release). Design:
/srv/med2s/notes/multimediator_design.md section 18.2 (Ted's decisions 2026-12-27). With one
mediator every number equals med2s_diag() under the names mapped in tests/test_multidiag.py.

Tests (mediator k is 1-based in the names):
  anticipation  pre-adoption ATT of Y once (ant_total*) and of each M_k (ant_a{k}*), did2s-
                corrected SEs; ant_flag{k} for M_k, ant_flag_y for Y, ant_flag = any (p < .025)
  placebo       the joint adjusted b vector, NIE and t_lambda per (gap, k) window
  trend         unit-trend test per mediator (trend_m{k}_*), Y's once (trend_y_*), trend
                slope/corr per mediator; trend_flag{k} (p < .05), trend_flag = any.
                Joint growth per mediator: a_k's event-time slope against the slope of the
                JOINT NDE, NDE_e = total_e - sum_j b_j a_j,e, whose SE includes the joint b's
                sampling error through its influence
                    psi_b = (V1 - V0)^-1 (psi_dc - psi_dV b),
                row by row (V1 - V0)^-1 [r (r_y - r'b) - mean] / df on treated rows, minus the
                same on placebo rows (with one mediator: _med2s_bpsi). growth_flag{k} when
                both slopes have p < .05; growth_flag = any.
  clusters      as med2s_diag
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .diag import _csum, _patt, _pseudo, _reldif, _slope, _trend_test
from .estimate import Med2sError, _check_weights, _group_index, _require_numeric, _unit_min
from .firststage import first_stage, hdfe_scores
from .multi import _mmom, med2s_multi

NAN = float("nan")
TESTS = ("anticipation", "placebo", "trend", "clusters")


@dataclass
class Med2sMultiDiag:
    mediators: list
    r: dict = field(default_factory=dict)
    placebo: pd.DataFrame | None = None
    tests: tuple = ()

    def __getitem__(self, k):
        return self.r[k]

    def summary(self) -> str:
        r, K = self.r, len(self.mediators)
        L = [f"med2s diagnostics, {K} mediators (prototype)"]
        if "anticipation" in self.tests:
            L.append("Anticipation (pre-adoption ATT, flag p < .025):")
            L.append(f"  {'Y':<16} ATT {r['ant_total']:>9.4g}  p {r['ant_total_p']:.3f}")
            for k, m in enumerate(self.mediators, 1):
                L.append(f"  {m:<16} ATT {r[f'ant_a{k}']:>9.4g}  p {r[f'ant_a{k}_p']:.3f}")
            L.append("  -> pre-adoption shift: raise anticipation." if r["ant_flag"] == 1 else
                     "  -> no shift detected (low power: set anticipation generously).")
        if "placebo" in self.tests and self.placebo is not None:
            L.append("Placebo grid (joint adjusted b per window):")
            L.append(self.placebo.round(4).to_string(index=False))
        if "trend" in self.tests:
            L.append("Unit trends in untreated residuals (flag p < .05):")
            L.append(f"  {'Y':<16} p {r['trend_y_p']:.3f}")
            for k, m in enumerate(self.mediators, 1):
                L.append(f"  {m:<16} p {r[f'trend_m{k}_p']:.3f}" + ("  <- trend" if r[f"trend_flag{k}"] == 1 else ""))
            L.append(f"Joint growth (joint NDE slope {r['growth_nde_slope']:.4g}, p {r['growth_nde_p']:.3f}):")
            for k, m in enumerate(self.mediators, 1):
                f = r[f"growth_flag{k}"]
                L.append(f"  {m:<16} a-slope {r[f'growth_a{k}_slope']:>9.4g}  p {r[f'growth_a{k}_p']:.3f}"
                         + ("  <- joint growth" if f == 1 else ""))
        if "clusters" in self.tests:
            L.append(f"Clusters: {r['cl_G']:.0f} ({r['cl_G_treated']:.0f} with treated rows); "
                     f"effective {r['cl_G_eff']:.1f}.")
        return "\n".join(L)

    def __repr__(self):
        return self.summary()


def med2s_multi_diag(data: pd.DataFrame, outcome: str, mediators: list[str], absorb: list[str],
                     treatment: str, cluster: str, tests=TESTS, unitvar: str | None = None,
                     timevar: str | None = None, x=None, covars=None, covarsm=None,
                     anticipation: int = 0, adjgap: int = 1, adjk: int = 3, gap=(0, 1, 2, 3),
                     k=(3,), antk: int = 2, minsupp: float = 0.5, sigcrit=1.645,
                     keep_singletons: bool = False, weights: str | None = None) -> Med2sMultiDiag:
    """Diagnostics for med2s_multi (prototype). Options as med2s_diag; one sample, complete
    on Y and every mediator."""
    if isinstance(tests, str):
        tests = TESTS if tests in ("all", "") else tuple(tests.split())
    for t in tests:
        if t not in TESTS:
            raise Med2sError(f"unknown test {t}")
    mediators = list(mediators)
    K = len(mediators)
    absorb = list(absorb)
    unitvar = unitvar or absorb[0]
    timevar = timevar or (absorb[1] if len(absorb) > 1 else None)
    if timevar is None:
        raise Med2sError("med2s_multi_diag needs timevar (absorb has no second term)")
    covarsm = covars if covarsm is None else covarsm
    df = data
    _require_numeric(df, [outcome, *mediators, treatment, *absorb, unitvar, timevar,
                          *(x or []), *(covars or []), *(covarsm or []), weights])
    num = lambda c: pd.to_numeric(df[c], errors="coerce").to_numpy(float)
    Y, D = num(outcome), num(treatment)
    Ms = [num(m) for m in mediators]
    fes = [num(c) for c in absorb]
    U, T = num(unitvar), num(timevar)
    touse0 = np.isfinite(Y) & np.isfinite(D) & np.isfinite(U) & np.isfinite(T)
    for v in Ms + fes:
        touse0 &= np.isfinite(v)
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
        for v, yv, cq in [("total", Y, CQ)] + [(f"a{j + 1}", Ms[j], CQm) for j in range(K)]:
            b, se = _patt(yv, fes, Dp, rows, cq, cl, keep_singletons, w=Wt)
            z = b / se
            R.update({f"ant_{v}": b, f"ant_{v}_se": se, f"ant_{v}_z": z,
                      f"ant_{v}_p": 2 * stats.norm.sf(abs(z))})
        R["ant_flag_y"] = int(R["ant_total_p"] < 0.025)
        for j in range(1, K + 1):
            R[f"ant_flag{j}"] = int(R[f"ant_a{j}_p"] < 0.025)
        R["ant_flag"] = int(R["ant_flag_y"] == 1 or any(R[f"ant_flag{j}"] == 1 for j in range(1, K + 1)))
        R["ant_n"], R["ant_k"] = ant_n, antk

    placebo = None
    if "placebo" in tests:
        rows_out = []
        for g in gap:
            for kk in k:
                try:
                    r = med2s_multi(sub0, outcome, mediators, absorb, treatment, adjust="placebo",
                                    adjgap=g, adjk=kk, **mkw)
                    rows_out.append(dict(gap=g, k=kk, N=r.r["pl_n"], t_lam=r.r["sig_lam_t"], nie=r.r["nie"],
                                         **{f"b{j + 1}": r.v["b"][j] for j in range(K)}))
                except Med2sError:
                    rows_out.append(dict(gap=g, k=kk, N=0, t_lam=NAN, nie=NAN, **{f"b{j + 1}": NAN for j in range(K)}))
        placebo = pd.DataFrame(rows_out)
        if (placebo.N == 0).all():
            raise Med2sError("placebo grid: every (gap, k) window failed")

    if "trend" in tests:
        fs_kw = dict(keep_singletons=keep_singletons, w=Wt)
        uY, _ = first_stage(Y, fes, D, touse, CQ, **fs_kw)
        UM = np.column_stack([first_stage(M, fes, D, touse, CQm, **fs_kw)[0] for M in Ms])
        est = touse & np.isfinite(uY) & np.all(np.isfinite(UM), axis=1)
        trrows, urows = est & (D == 1), est & (D == 0)
        for j in range(K):
            tr = _trend_test(uY, UM[:, j], T, unit_codes, cl, urows, w=Wt)
            for key, val in tr.items():
                if key.startswith("trend_y_") or key in ("trend_ref", "trend_G", "trend_nunits"):
                    if j == 0:
                        R[key] = val
                    if key in ("trend_ref", "trend_G"):
                        R[f"{key}{j + 1}"] = val
                elif key.startswith("trend_m_"):
                    R[f"trend_m{j + 1}_" + key[len("trend_m_"):]] = val
                else:                                   # trend_corr, trend_slope
                    R[f"{key}{j + 1}"] = val
            R[f"trend_flag{j + 1}"] = int(np.isfinite(R[f"trend_m{j + 1}_p"]) and R[f"trend_m{j + 1}_p"] < 0.05)
        R["trend_flag"] = int(any(R[f"trend_flag{j}"] == 1 for j in range(1, K + 1)))
        pt = med2s_multi(sub0, outcome, mediators, absorb, treatment, adjust="placebo",
                         adjgap=adjgap, adjk=adjk, **mkw)
        R.update(_growth_multi(Y, Ms, uY, UM, D, T, fes, unit_codes, nunits, cl, touse, est, trrows,
                               urows, pt.v["b"], minsupp, CQ, CQm, Xs, adjgap, adjk, anticipation,
                               keep_singletons, Wt))

    if "clusters" in tests:
        c = cl[touse]
        G_ids, ccount = np.unique(c, return_counts=True)
        if Wt is None:
            hhi = float(((ccount / int(touse.sum())) ** 2).sum())
        else:
            cw = _csum(c, Wt[touse])
            hhi = float(((cw / cw.sum()) ** 2).sum())
        trc = np.unique(c[D[touse] == 1])
        u = unit_codes[touse]
        cmin = pd.Series(c).groupby(u).transform("min").to_numpy()
        cmax = pd.Series(c).groupby(u).transform("max").to_numpy()
        R.update(cl_G=len(G_ids), cl_G_treated=len(trc), cl_units=len(np.unique(u)),
                 cl_hhi=hhi, cl_G_eff=1 / hhi, cl_nested=int(np.all(cmin == cmax)))

    R.update(anticipation=anticipation, antic_n=antic_n)
    return Med2sMultiDiag(mediators=mediators, r={kk: float(v) for kk, v in R.items()},
                          placebo=placebo, tests=tuple(tests))


def _growth_multi(Y, Ms, uY, UM, D, T, fes, unit_codes, nunits, cl, touse, est, trrows, urows, b,
                  minsupp, CQ, CQm, Xs, adjgap, adjk, anticipation, keep_singletons, Wt=None):
    """Joint-growth test per mediator against the joint NDE (section 18.2)."""
    K = UM.shape[1]
    names = ["growth_ne", "growth_nde_slope", "growth_nde_rate", "growth_nde_mean", "growth_nde_se",
             "growth_nde_z", "growth_nde_p", "growth_nde_se_fixed", "growth_G", "growth_esdiff",
             "growth_bdiff", "growth_flag"]
    for j in range(1, K + 1):
        names += [f"growth_a{j}_{s}" for s in ("slope", "rate", "mean", "se", "z", "p")]
        names += [f"growth_flag{j}", f"growth_dir{j}", f"growth_b{j}_se", f"growth_nde_bcov{j}"]
    out = {n: NAN for n in names}
    b = np.asarray(b, float)
    tix = _group_index(T, touse)
    aix = _unit_min(unit_codes, tix, touse & (D == 1), nunits)
    et = np.where(touse & np.isfinite(aix), tix - aix, np.nan)
    wmean = (lambda v, rows: float(v[rows].mean())) if Wt is None else \
        (lambda v, rows: float(np.sum(Wt[rows] * v[rows]) / np.sum(Wt[rows])))
    uMbar0 = np.array([wmean(UM[:, j], urows) for j in range(K)])
    uYbar0 = wmean(uY, urows)
    base = trrows & (et >= 0)
    lev_all, nunit_e = np.unique(et[base], return_counts=True)
    n0 = nunit_e[lev_all == 0][0] if np.any(lev_all == 0) else NAN
    etk = np.full(len(Y), np.nan)
    if not (np.isfinite(n0) and n0 > 0 and np.all(np.isfinite(b))):
        return out
    ok_lev = lev_all[nunit_e >= minsupp * n0]
    keep = base & np.isin(et, ok_lev)
    levs = np.unique(et[keep])
    out["growth_ne"] = len(levs)
    if len(levs) < 3:
        return out
    etk[keep] = et[keep]
    t_e = np.array([wmean(uY, keep & (et == e)) for e in levs])
    aa = np.column_stack([[wmean(UM[:, j], keep & (et == e)) for e in levs] for j in range(K)]) - uMbar0
    nde = (t_e - uYbar0) - aa @ b
    out["growth_nde_mean"], out["growth_nde_slope"] = nde.mean(), _slope(levs, nde)
    if abs(out["growth_nde_mean"]) > 1e-8:
        out["growth_nde_rate"] = out["growth_nde_slope"] / abs(out["growth_nde_mean"])
    for j in range(K):
        n_ = j + 1
        out[f"growth_a{n_}_mean"], out[f"growth_a{n_}_slope"] = aa[:, j].mean(), _slope(levs, aa[:, j])
        if abs(out[f"growth_a{n_}_mean"]) > 1e-8:
            out[f"growth_a{n_}_rate"] = out[f"growth_a{n_}_slope"] / abs(out[f"growth_a{n_}_mean"])

    # influence of the joint adjusted b: psi_b = (V1 - V0)^-1 [r (r_y - r'b) - mean] / df
    psib = np.zeros((len(Y), K))
    Dp = _pseudo(T, D, unit_codes, nunits, touse, adjgap + anticipation, adjk)
    pre = touse & (D == 0)
    uYp, _ = first_stage(Y, fes, Dp, pre, CQ, keep_singletons=keep_singletons, w=Wt)
    UMp = np.column_stack([first_stage(M, fes, Dp, pre, CQm, keep_singletons=keep_singletons, w=Wt)[0]
                           for M in Ms])
    plrows = pre & np.isfinite(uYp) & np.all(np.isfinite(UMp), axis=1) & (Dp == 1)
    c1, S1, df1, R1, ry1 = _mmom(uY, UM, unit_codes, trrows, Xs, Wt, return_ry=True)
    c0, S0, df0, R0, ry0 = _mmom(uYp, UMp, unit_codes, plrows, Xs, Wt, return_ry=True)
    b_rep = np.full(K, NAN)
    if S1 is not None and S0 is not None:
        Dm = S1 - S0
        if np.linalg.eigvalsh((Dm + Dm.T) / 2)[0] > 0:
            b_rep = np.linalg.solve(Dm, c1 - c0)
            Dinv = np.linalg.inv(Dm)
            z1 = R1 * (ry1 - R1 @ b_rep)[:, None]
            z0 = R0 * (ry0 - R0 @ b_rep)[:, None]
            if Wt is None:
                z1c, z0c = z1 - z1.mean(axis=0), z0 - z0.mean(axis=0)
            else:
                w1, w0 = Wt[trrows], Wt[plrows]
                z1c = w1[:, None] * (z1 - (w1 @ z1) / w1.sum())
                z0c = w0[:, None] * (z0 - (w0 @ z0) / w0.sum())
            psib[trrows] = z1c @ Dinv / df1
            psib[plrows] = -(z0c @ Dinv) / df0
    out["growth_bdiff"] = max(_reldif(b_rep[j], b[j]) for j in range(K))

    # event-study scores on the estimation rows (as _med2s_growthes), one per variable
    fsk = dict(screen_ident=False, keep_singletons=True, return_design=True, w=Wt)
    uy, iy = first_stage(Y, fes, D, est.copy(), CQ, **fsk)
    ims = [first_stage(M, fes, D, est.copy(), CQm, **fsk)[1] for M in Ms]
    idx = iy["idx"]
    for im in ims:
        assert np.array_equal(idx, im["idx"])
    e_k = etk[idx]
    lev = np.unique(e_k[np.isfinite(e_k)])
    if len(lev) < 3:
        return out
    X2 = np.column_stack([(e_k == L).astype(float) for L in lev])
    wk = iy["w_k"]
    X2w = X2 if wk is None else X2 * wk[:, None]
    bread = np.linalg.inv(X2.T @ X2w)
    tk = iy["treat_k"].astype(float)
    uyk = iy["u_k"]
    by = bread @ (X2w.T @ uyk)
    SY = hdfe_scores(iy["design"], X2, uyk - X2 @ by, uyk * (1 - tk), w=wk)
    bms, AMs = [], []
    for im in ims:
        umk = im["u_k"]
        bm = bread @ (X2w.T @ umk)
        SM = hdfe_scores(im["design"], X2, umk - X2 @ bm, umk * (1 - tk), w=wk)
        bms.append(bm)
        AMs.append(_csum(cl[idx], SM))
    c = cl[idx]
    AY = _csum(c, SY)
    pbs = [_csum(c, psib[idx, j]) for j in range(K)]
    w = lev - lev.mean()
    w = w / (w @ w)
    bw = bread @ w
    sas = [float(w @ bm) for bm in bms]
    sn = float(w @ (by - sum(b[j] * bms[j] for j in range(K))))
    gnf = (AY - sum(b[j] * AMs[j] for j in range(K))) @ bw
    gn = gnf - sum(sas[j] * pbs[j] for j in range(K))
    out["growth_nde_se"], out["growth_nde_se_fixed"], out["growth_G"] = (
        math.sqrt(gn @ gn), math.sqrt(gnf @ gnf), len(pbs[0]))
    if out["growth_nde_se"] > 0:
        out["growth_nde_z"] = sn / out["growth_nde_se"]
        out["growth_nde_p"] = 2 * stats.norm.sf(abs(out["growth_nde_z"]))
    esd = [_reldif(sn, out["growth_nde_slope"])]
    flags = []
    for j in range(K):
        n_ = j + 1
        ga = AMs[j] @ bw
        out[f"growth_a{n_}_se"] = math.sqrt(ga @ ga)
        out[f"growth_b{n_}_se"] = math.sqrt(pbs[j] @ pbs[j])
        out[f"growth_nde_bcov{n_}"] = float(gnf @ pbs[j])
        if out[f"growth_a{n_}_se"] > 0 and out["growth_nde_se"] > 0:
            out[f"growth_a{n_}_z"] = sas[j] / out[f"growth_a{n_}_se"]
            out[f"growth_a{n_}_p"] = 2 * stats.norm.sf(abs(out[f"growth_a{n_}_z"]))
            out[f"growth_flag{n_}"] = int(out[f"growth_a{n_}_p"] < 0.05 and out["growth_nde_p"] < 0.05)
            out[f"growth_dir{n_}"] = float(np.sign(sas[j] * sn))
            flags.append(out[f"growth_flag{n_}"])
        esd.append(_reldif(sas[j], out[f"growth_a{n_}_slope"]))
    if flags:
        out["growth_flag"] = int(any(f == 1 for f in flags))
    out["growth_esdiff"] = max(esd)
    return out
