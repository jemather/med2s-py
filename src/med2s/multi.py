"""med2s with several mediators: a joint, placebo-adjusted b-path (PROTOTYPE).

Prototype r2, 2026-12-18 (branch multimed; not part of any release). Design:
/srv/med2s/notes/multimediator_design.md. With one mediator every number equals
med2s() 1.1.0.
r6 (2026-12-28): review fixes. An x() column that adds no rank to the unadjusted b-path
design (e.g. constant within unit) is omitted, as areg does, instead of making every b
missing; only collinear mediators do. med2s_multi_ci: rows with a missing unit id are left
out of the resampling (they were put into fake units); any error in a replicate counts as
a failed rep (nfail), apart from undefined (S1 - S0 not positive definite) reps.
r5 (2026-12-28): the unadjusted joint b-path is missing (every mediator, and the
unadjusted NIE built on it) when the treated within-unit design is rank-deficient,
e.g. an exactly collinear pair; before, least squares returned an arbitrary split.
Estimates on full-rank designs unchanged.
r4 (2026-12-27): med2s_multi_ci's draws also hold the moments per replicate (c1_k, c0_k,
S1_jl, S0_jl), for med2s_multi_sens. Estimates unchanged.
r3 (2026-12-27): display says "prototype" (no revision). Numeric columns required, as med2s() since 1.1.4: a string column is refused
with an error naming it instead of being coerced to NaN (rows silently dropped).
r2: med2s_multi_ci, a cluster bootstrap with percentile intervals (estimates unchanged).
r1: 2026-12-16, first version.

Estimator (K mediators):
    first stages   one per variable (Y, M1..MK), on untreated rows, as med2s
    total          mean of uY over treated rows
    a_k            mean(uMk | D=1) - mean(uMk | D=0)  (each a total effect)
    b              (S1 - S0)^-1 (c1 - c0): S = KxK within-unit covariance matrix of the
                   uM, c = their within covariances with uY, on treated rows (1) and on
                   placebo rows (0) from the refitted first stages. Defined only when
                   S1 - S0 is positive definite (the scalar rule v1 > v0).
    effects        NIE_k = a_k b_k, NIE = sum, NDE = total - NIE
Signal flags (labels only):
    joint          t_lam = lambda_min(S1 - S0) / se, delta method v'(dD)v
    per mediator   t_k = s_k / se, s_k = 1/[(S1 - S0)^-1]_kk (Schur complement)
Both SEs use the row influence of the moments, clustered as med2s's se(d); with one
mediator both equal sig_t.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .estimate import (Med2sError, _check_weights, _demean_within, _group_index, _isnum, _ols,
                       _require_numeric, _resid_on, _unit_min, _wmean, _cluster_sums)
from .firststage import first_stage

NAN = float("nan")


@dataclass
class Med2sMultiResult:
    """Scalars in `r`; per-mediator vectors in `v` (ordered as `mediators`)."""
    mediators: list
    r: dict
    v: dict
    adjust: str = "placebo"
    weights: str | None = None
    warnings: list = field(default_factory=list)

    def summary(self) -> str:
        K = len(self.mediators)
        L = [f"med2s (multiple mediators, prototype): K = {K}, N = {int(self.r['N'])}, "
             f"treated rows {int(self.r['ntreat'])}, adjust({self.adjust})"
             + (f", weights {self.weights}" if self.weights else "")]
        L.append(f"  total {self.r['total']:.6g}   NIE {self.r['nie']:.6g}   NDE {self.r['nde']:.6g}")
        if self.adjust == "placebo":
            L.append(f"  joint signal: lambda_min {self.r['sig_lam']:.4g}, t {self.r['sig_lam_t']:.3f}"
                     + ("  (low signal)" if self.r["lowsignal"] == 1 else ""))
        L.append(f"  {'mediator':<16}{'a':>11}{'b':>11}{'NIE_k':>11}{'b unadj':>11}{'t_k':>9}")
        for k, m in enumerate(self.mediators):
            L.append(f"  {m:<16}{self.v['a'][k]:>11.5g}{self.v['b'][k]:>11.5g}{self.v['nie'][k]:>11.5g}"
                     f"{self.v['b_unadj'][k]:>11.5g}{self.v['sig_t'][k]:>9.3f}")
        return "\n".join(L + [f"  note: {w}" for w in self.warnings])

    def __repr__(self):
        return self.summary()


def _mmom(uy, UM, unit_codes, rows, Xs=None, w=None, return_ry=False):
    """Within-unit moments of (uy, UM) on `rows`, as _pmom: c = R'W ry/df, S = R'W R/df.
    Returns (c, S, df, R) with R the n x K residualized mediators, or Nones; with
    return_ry also ry, the residualized outcome (for the influence of b)."""
    n = int(rows.sum())
    K = UM.shape[1]
    nx = 0 if Xs is None else Xs.shape[1]
    none = (None, None, NAN, None) + ((None,) if return_ry else ())
    if n == 0:
        return none
    wr = None if w is None else w[rows]
    if Xs is None:
        (ry, R), nunits = _demean_within(unit_codes, rows, uy, UM, w=w)
    else:
        (ry, R, xd), nunits = _demean_within(unit_codes, rows, uy, UM, Xs, w=w)
        ry = _resid_on(ry, xd, wr)
        R = np.column_stack([_resid_on(R[:, k], xd, wr) for k in range(K)])
    dfr = n - nunits - nx
    if wr is None:
        sxy, sxx, dfw = R.T @ ry, R.T @ R, dfr
    else:
        sxy, sxx = R.T @ (wr * ry), R.T @ (R * wr[:, None])
        Wsum = float(np.sum(wr))
        _, inv = np.unique(unit_codes[rows], return_inverse=True)
        unit_w = np.bincount(inv, weights=wr) / np.bincount(inv)
        dfw = Wsum - float(unit_w.sum()) - nx * Wsum / n
    if not (dfr > 0 and dfw > 0):
        return none
    return (sxy / dfw, sxx / dfw, float(dfw), R) + ((ry,) if return_ry else ())


def _rank_cols(X, K, scale, tol=1e-9):
    """Columns of X to keep, in order, as areg's omission rule: a column is kept if it adds
    rank to the ones kept before it, relative to `scale` (each column's norm before the
    within-unit demeaning, so a column the unit effect absorbs, ~1e-16 after it, is
    omitted). None if a mediator column (the first K) adds none."""
    keep, Q = [], np.zeros((X.shape[0], 0))
    for j in range(X.shape[1]):
        x = X[:, j]
        nx = scale[j]
        r = x - Q @ (Q.T @ x) if Q.shape[1] else x
        r = r - Q @ (Q.T @ r) if Q.shape[1] else r
        if nx > 0 and np.linalg.norm(r) > tol * nx:
            keep.append(j)
            Q = np.column_stack([Q, r / np.linalg.norm(r)])
        elif j < K:
            return None
    return keep


def _quad_se(R1, R0, df1, df0, u, w1, w0, c1, c0):
    """Clustered SE of u'(S1 - S0)u from the row influence of each moment, as
    _med2s_sigse: (q - mean q)/df on treated rows, minus the same on placebo rows,
    with q = (u'r)^2; weighted influence w(q - m)/df, m the weighted mean."""
    q1 = (R1 @ u) ** 2
    q0 = (R0 @ u) ** 2
    if w1 is None:
        z = np.concatenate([(q1 - q1.mean()) / df1, -(q0 - q0.mean()) / df0])
    else:
        m1 = float(np.sum(w1 * q1)) / w1.sum()
        m0 = float(np.sum(w0 * q0)) / w0.sum()
        z = np.concatenate([w1 * (q1 - m1) / df1, -w0 * (q0 - m0) / df0])
    zg = _cluster_sums(np.concatenate([c1, c0]), z)
    G = len(zg)
    return (math.sqrt(G / (G - 1) * float(zg @ zg)) if G > 1 else NAN), G


def med2s_multi(data: pd.DataFrame, outcome: str, mediators: list[str], absorb: list[str],
                treatment: str, cluster: str | None = None, x: list[str] | None = None,
                covars: list[str] | None = None, covarsm: list[str] | None = None,
                unitvar: str | None = None, timevar: str | None = None, adjust: str = "placebo",
                adjgap: int = 1, adjk: int = 3, anticipation: int = 0,
                sigcrit: float | None = 1.645, keep_singletons: bool = False,
                screen_ident: bool = True, weights: str | None = None) -> Med2sMultiResult:
    """med2s with K >= 1 mediators (prototype). Options as med2s(); covarsm is shared by
    all mediators; one sample, complete on Y and every mediator."""
    adjust = adjust.lower()
    if adjust not in ("placebo", "none"):
        raise Med2sError("adjust must be 'placebo' or 'none'")
    mediators = list(mediators)
    K = len(mediators)
    if K < 1 or len(set(mediators)) < K or outcome in mediators:
        raise Med2sError("mediators: one or more distinct variables, none of them the outcome")
    sigc = NAN if sigcrit is None else float(sigcrit)
    if anticipation < 0:
        raise Med2sError("anticipation must be >= 0")
    absorb = list(absorb)
    unitvar = unitvar or absorb[0]
    timevar = timevar or (absorb[1] if len(absorb) > 1 else None)
    if (anticipation > 0 or adjust == "placebo") and timevar is None:
        raise Med2sError("adjust='placebo' and anticipation need timevar (absorb has no second term)")
    covarsm = covars if covarsm is None else covarsm
    x = list(x) if x else None
    warnings = []

    df = data
    _require_numeric(df, [outcome, *mediators, treatment, *absorb, unitvar, timevar,
                          *(x or []), *(covars or []), *(covarsm or []), weights])
    num = lambda c: pd.to_numeric(df[c], errors="coerce").to_numpy(float)
    Y, D = num(outcome), num(treatment)
    Ms = [num(m) for m in mediators]
    touse = np.isfinite(Y) & np.isfinite(D)
    for M in Ms:
        touse &= np.isfinite(M)
    fe_arrs = []
    for c in absorb:
        a = num(c)
        touse &= np.isfinite(a)
        fe_arrs.append(a)
    U = num(unitvar)
    touse &= np.isfinite(U)
    Xs = None
    if x:
        Xs = np.column_stack([num(c) for c in x])
        touse &= np.all(np.isfinite(Xs), axis=1)
    cl_codes = None
    if cluster is not None:
        clraw = df[cluster]
        touse &= clraw.notna().to_numpy() & (clraw.astype(str).str.len() > 0).to_numpy()
        cl_codes = pd.factorize(clraw)[0]
    T = num(timevar) if timevar else None
    if T is not None and adjust == "placebo":
        touse &= np.isfinite(T)
    if np.any(touse & ~np.isin(D, (0, 1))):
        raise Med2sError(f"treatment {treatment} must be coded 0/1")
    D = np.where(np.isfinite(D), D, 0).astype(int)
    unit_codes = pd.factorize(pd.Series(U).where(np.isfinite(U), np.nan))[0]
    unit_codes = np.where(unit_codes < 0, 0, unit_codes)
    nunits = unit_codes.max() + 1
    Wt = None
    if weights is not None:
        Wt = num(weights)
        touse = _check_weights(Wt, touse, unit_codes, nunits, unitvar)
    CQ = np.column_stack([num(c) for c in covars]) if covars else None
    CQm = np.column_stack([num(c) for c in covarsm]) if covarsm else None

    antic_n = 0
    if anticipation > 0:
        tix = _group_index(T, touse)
        aix = _unit_min(unit_codes, tix, touse & (D == 1), nunits)
        if np.any(touse & (D == 0) & np.isfinite(aix) & (tix > aix)):
            raise Med2sError("anticipation requires absorbing treatment")
        gap = aix - tix
        drop = touse & (D == 0) & np.isfinite(aix) & (gap >= 1) & (gap <= anticipation)
        antic_n = int(drop.sum())
        touse &= ~drop

    fs_kw = dict(screen_ident=screen_ident, keep_singletons=keep_singletons, w=Wt)
    uY, iY = first_stage(Y, fe_arrs, D, touse, CQ, **fs_kw)
    fsM = [first_stage(M, fe_arrs, D, touse, CQm, **fs_kw) for M in Ms]
    UM = np.column_stack([u for u, _ in fsM])
    infos = [iY] + [i for _, i in fsM]
    unid = max(i["n_unident"] for i in infos)
    if unid:
        warnings.append(f"up to {unid} treated row(s) per first stage dropped: counterfactual not identified")
    est = touse & np.isfinite(uY) & np.all(np.isfinite(UM), axis=1)
    Nest = int(est.sum())
    tr = est & (D == 1)
    ctl = est & (D == 0)
    ntreat = int(tr.sum())
    if ntreat == 0:
        raise Med2sError("no treated rows in the estimation sample")
    wtr = None if Wt is None else Wt[tr]
    wct = None if Wt is None else Wt[ctl]
    if Wt is None:
        TOT = float(uY[tr].mean())
    else:
        TOT = float(np.sum(wtr * uY[tr])) / float(wtr.sum())

    # a-paths
    if Xs is None:
        a = np.array([_wmean(UM[tr, k], wtr) - _wmean(UM[ctl, k], wct) for k in range(K)])
    else:
        Z = np.column_stack([D[est], Xs[est], np.ones(Nest)])
        we = None if Wt is None else Wt[est]
        sw = np.ones(Nest) if we is None else np.sqrt(we)
        a = np.array([float(np.linalg.lstsq(Z * sw[:, None], UM[est, k] * sw, rcond=None)[0][0])
                      for k in range(K)])

    # unadjusted joint within b-path (areg uY on uM1..uMK [x] if treated, absorb(unit))
    clv_tr = cl_codes[tr] if cl_codes is not None else None
    if Xs is None:
        (ry, RM), nu_tr = _demean_within(unit_codes, tr, uY, UM, w=Wt)
        Xw = RM
    else:
        (ry, RM, xd), nu_tr = _demean_within(unit_codes, tr, uY, UM, Xs, w=Wt)
        Xw = np.column_stack([RM, xd])
    # r5: a rank-deficient design (e.g. M2 = 2 M1 + c) does not identify the per-mediator
    # slopes; they are missing, as is everything built on them (Stata's areg would omit a
    # mediator and report 0, least squares a minimum-norm split; Ted, 2026-12-28)
    # r6: only the mediator columns decide; an x() column that adds no rank (constant
    # within unit, so absorbed, or collinear with earlier columns) is left out, as areg
    # omits it (before, it made every b missing)
    raw = UM[tr] if Xs is None else np.column_stack([UM[tr], Xs[tr]])
    keep = _rank_cols(Xw, K, np.linalg.norm(raw, axis=0)) if Xw.shape[0] > 0 else None
    if keep is not None:
        bw, sew = _ols(ry, Xw[:, keep], clv_tr, absorbed=nu_tr, w=wtr)
        b_unadj, b_unadj_se = bw[:K].astype(float), sew[:K].astype(float)
    else:
        b_unadj, b_unadj_se = np.full(K, NAN), np.full(K, NAN)

    r = dict(N=Nest, ntreat=ntreat, total=TOT, anticipation=anticipation, antic_n=antic_n,
             adjgap=adjgap, adjk=adjk, sigcrit=sigc, unid_n=unid,
             nie_unadj=float(a @ b_unadj), sig_lam=NAN, sig_lam_se=NAN, sig_lam_t=NAN, sig_G=NAN,
             lowsignal=NAN, pd=NAN, pl_n=NAN)
    r["nde_unadj"] = TOT - r["nie_unadj"]
    v = dict(a=a, b_unadj=b_unadj, b_unadj_se=b_unadj_se, nie_unadj=a * b_unadj)
    nanK = np.full(K, NAN)
    v.update(sig_s=nanK.copy(), sig_se=nanK.copy(), sig_t=nanK.copy(), lowsignal=nanK.copy(),
             sshare=nanK.copy())
    mats = {}
    b = b_unadj.copy()

    if adjust == "placebo":
        gap = adjgap + anticipation
        if gap < 0 or adjk < 1:
            raise Med2sError("adjgap must be >= 0 and adjk >= 1")
        tix = _group_index(T, touse)
        aix = _unit_min(unit_codes, tix, touse & (D == 1), nunits)
        if np.any(touse & (D == 0) & np.isfinite(aix) & (tix > aix)):
            raise Med2sError("placebo requires absorbing treatment: untreated rows occur after "
                             "their unit's first treated period")
        lag = aix - tix
        Dp = D.copy()
        pseudo = touse & (D == 0) & np.isfinite(aix) & (lag >= gap + 1) & (lag <= gap + adjk)
        Dp[pseudo] = 1
        if not pseudo.any():
            raise Med2sError("adjust='placebo': no pseudo-treated rows (check adjgap/adjk against pre-periods)")
        pre = touse & (D == 0)
        uYp, _ = first_stage(Y, fe_arrs, Dp, pre, CQ, **fs_kw)
        UMp = np.column_stack([first_stage(M, fe_arrs, Dp, pre, CQm, **fs_kw)[0] for M in Ms])
        estp = pre & np.isfinite(uYp) & np.all(np.isfinite(UMp), axis=1)
        plrows = estp & (Dp == 1)
        r["pl_n"] = int(plrows.sum())
        c1, S1, df1, R1 = _mmom(uY, UM, unit_codes, tr, Xs, Wt)
        c0, S0, df0, R0 = _mmom(uYp, UMp, unit_codes, plrows, Xs, Wt)
        b = nanK.copy()
        if S1 is not None and S0 is not None:
            Dm = S1 - S0
            dc = c1 - c0
            mats = dict(S1=S1, S0=S0, c1=c1, c0=c0)
            d1 = np.diag(S1)
            v["sshare"] = np.where(d1 > 0, 1 - np.diag(S0) / np.where(d1 > 0, d1, 1), NAN)
            lam, vec = np.linalg.eigh((Dm + Dm.T) / 2)
            r["sig_lam"] = float(lam[0])
            # the scalar rule (b only when v1 > v0), plus a numerical floor so an exactly
            # singular S1 - S0 (e.g. M2 = 2 M1) is not inverted; with K = 1 the floor is moot
            r["pd"] = int(lam[0] > 1e-10 * max(lam[-1], 0) and lam[0] > 0)
            if r["pd"] == 1:
                b = np.linalg.solve(Dm, dc)
            clv = cl_codes if cl_codes is not None else unit_codes
            w1 = None if Wt is None else Wt[tr]
            w0 = None if Wt is None else Wt[plrows]
            cc1, cc0 = clv[tr], clv[plrows]
            se, G = _quad_se(R1, R0, df1, df0, vec[:, 0], w1, w0, cc1, cc0)
            r["sig_lam_se"], r["sig_G"] = se, G
            if _isnum(se) and se > 0:
                r["sig_lam_t"] = r["sig_lam"] / se
            try:
                Dinv = np.linalg.inv(Dm)
            except np.linalg.LinAlgError:
                Dinv = None
            if Dinv is not None:
                for k in range(K):
                    u = Dinv[:, k]
                    s_k = 1.0 / Dinv[k, k]
                    sek, _ = _quad_se(R1, R0, df1, df0, u, w1, w0, cc1, cc0)
                    sek = s_k ** 2 * sek
                    v["sig_s"][k], v["sig_se"][k] = s_k, sek
                    if _isnum(sek) and sek > 0:
                        v["sig_t"][k] = s_k / sek
        if np.isfinite(sigc):
            # no b without a positive-definite S1 - S0, whatever t says (an exactly singular
            # pair has lambda ~ 0 and se ~ 0, so its t is noise); K = 1: pd = (d > 0)
            ok = r["pd"] == 1
            r["lowsignal"] = int(not (ok and _isnum(r["sig_lam_t"]) and r["sig_lam_t"] >= sigc))
            v["lowsignal"] = np.array([float(not (ok and _isnum(t) and t >= sigc)) for t in v["sig_t"]])
        else:                                    # sigcrit off: as med2s, only an undefined
            r["lowsignal"] = int(not np.all(np.isfinite(v["sshare"])))   # signal share flags
            v["lowsignal"] = np.where(np.isfinite(v["sshare"]), 0.0, 1.0)
    v["b"] = b
    v["nie"] = a * b
    r["nie"] = float(np.sum(v["nie"]))
    r["nde"] = TOT - r["nie"]
    r = {k: float(val) for k, val in r.items()}
    v = {k: np.asarray(val, float) for k, val in v.items()}
    v.update({k: np.asarray(val, float) for k, val in mats.items()})
    return Med2sMultiResult(mediators=mediators, r=r, v=v, adjust=adjust, weights=weights,
                            warnings=warnings)


# ---------------------------------------------------------------- bootstrap (prototype r2)

BOOT_STATS = ("total", "nie", "nde", "lowsignal", "pd")
BOOT_VSTATS = ("a", "b", "nie", "lowsignal")


def _boot_frame(df, cl_codes, unit_codes, groups, pick, unitvar, clname):
    """One resample: the rows of each drawn cluster, in draw order; every drawn copy gets
    its own cluster id (its draw position) and its own unit ids, as med2s_ci."""
    idx = np.concatenate([groups[g] for g in pick])
    k = np.repeat(np.arange(len(pick)), [len(groups[g]) for g in pick])
    out = df.iloc[idx].copy()
    _, inv = np.unique(k * (unit_codes.max() + 1) + unit_codes[idx], return_inverse=True)
    out[unitvar] = inv + 1
    out[clname] = k + 1
    return out


def _boot_row(res):
    row = {s: res.r[s] for s in BOOT_STATS}
    row["total"] = res.r["total"]
    for s in BOOT_VSTATS:
        for j, val in enumerate(res.v[s]):
            row[f"{s}{j + 1}"] = val
    # r4: the moments, for med2s_multi_sens (c1_k, c0_k; S1_jl, S0_jl for j <= l)
    K = len(res.v["a"])
    for nm in ("c1", "c0"):
        v = res.v.get(nm)
        for j in range(K):
            row[f"{nm}_{j + 1}"] = float(v[j]) if v is not None else NAN
    for nm in ("S1", "S0"):
        M = res.v.get(nm)
        for j in range(K):
            for l in range(j, K):
                row[f"{nm}_{j + 1}{l + 1}"] = float(M[j, l]) if M is not None else NAN
    return row


def med2s_multi_ci(data: pd.DataFrame, outcome: str, mediators: list[str], absorb: list[str],
                   treatment: str, cluster: str | None = None, reps: int = 1000, seed: int = 1,
                   level: float = 95, _picks=None, **kw) -> dict:
    """Cluster bootstrap with percentile intervals for med2s_multi (prototype r2).

    Resamples clusters (units if cluster is None) with replacement and re-runs everything
    (every first stage, the placebo refit, the moments). A replicate whose S1 - S0 is not
    positive definite has no b; it is counted (`undefined`) and left out of the b and NIE
    percentiles, as med2s_ci leaves out missing draws. `_picks` (tests only): a list of
    cluster-index arrays to use instead of random draws.
    Returns dict(point=Med2sMultiResult, draws=DataFrame, ci=DataFrame, undefined=int,
    nfail=int).
    """
    from .bootstrap import stata_pctile
    point = med2s_multi(data, outcome, mediators, absorb, treatment, cluster=cluster, **kw)
    unitvar = kw.get("unitvar") or list(absorb)[0]
    clcol = cluster or unitvar
    # r6: rows without a unit (or cluster) id are outside every estimate; left in, they
    # were resampled into a fake unit (factorize gives -1)
    ok = data[unitvar].notna() & data[clcol].notna()
    if not pd.api.types.is_numeric_dtype(data[clcol]):
        ok &= data[clcol].astype(str).str.len() > 0
    df = data[ok].reset_index(drop=True)
    unit_codes = pd.factorize(df[unitvar])[0]
    cl_codes = pd.factorize(df[clcol])[0]
    G = cl_codes.max() + 1
    order = np.argsort(cl_codes, kind="stable")
    bounds = np.searchsorted(cl_codes[order], np.arange(G + 1))
    groups = [order[bounds[g]:bounds[g + 1]] for g in range(G)]
    rng = np.random.default_rng(seed)
    picks = _picks if _picks is not None else (rng.integers(0, G, G) for _ in range(reps))
    clname = "__mm_cl"
    rows = []
    for pick in picks:
        bdf = _boot_frame(df, cl_codes, unit_codes, groups, np.asarray(pick), unitvar, clname)
        try:
            rb = med2s_multi(bdf, outcome, mediators, absorb, treatment, cluster=clname, **kw)
            rows.append(_boot_row(rb))
        except Exception as e:                   # r6: any error is a failed rep, as med2s_ci
            rows.append({"error": f"{type(e).__name__}: {e}"[:200]})
    draws = pd.DataFrame(rows)
    lo, hi = (100 - level) / 2, 100 - (100 - level) / 2
    K = len(mediators)
    names = ["total", "nie", "nde"] + [f"{s}{j}" for s in ("a", "b", "nie") for j in range(1, K + 1)]
    pt = _boot_row(point)
    ci = []
    for nm in names:
        x = draws[nm].to_numpy(float) if nm in draws else np.array([])
        ok = x[np.isfinite(x)]
        many = len(ok) > 1                       # r6: as med2s_ci, an interval needs 2+ draws
        ci.append(dict(stat=nm, estimate=pt[nm], lo=stata_pctile(ok, lo) if many else NAN,
                       hi=stata_pctile(ok, hi) if many else NAN,
                       reps=len(ok), se=float(ok.std(ddof=1)) if len(ok) > 1 else NAN))
    # r6: failed reps (nfail) are counted apart from undefined ones, as med2s_ci and the
    # Stata/R ports (undefined used to include the failures)
    nfail = int(draws["error"].notna().sum()) if "error" in draws else 0
    pdv = draws["pd"] if "pd" in draws else pd.Series(np.nan, index=draws.index)
    failed = draws["error"].notna() if "error" in draws else pd.Series(False, index=draws.index)
    undefined = int((~failed & (pdv != 1)).sum()) if point.adjust == "placebo" else 0
    return dict(point=point, draws=draws, ci=pd.DataFrame(ci), undefined=undefined, nfail=nfail)
