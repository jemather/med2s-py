"""med2s point estimates: a port of med2s.ado and its helpers.

Every returned quantity keeps the Stata r() name, so results can be compared
one-to-one with the Stata package.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .firststage import first_stage

NAN = float("nan")


class Med2sError(ValueError):
    """Invalid input or an estimator that cannot run on this sample."""


@dataclass
class Med2sResult:
    """Point estimates. `r` holds every scalar under its Stata r() name."""

    r: dict = field(default_factory=dict)
    adjust: str = "placebo"
    version: str = "dev"
    warnings: list = field(default_factory=list)

    def __getitem__(self, k):
        return self.r[k]

    @property
    def total(self): return self.r["total"]
    @property
    def nie(self): return self.r["dev_nie"]
    @property
    def nde(self): return self.r["dev_nde"]
    @property
    def a(self): return self.r["a"]
    @property
    def b(self): return self.r["b_dev"]
    @property
    def lowsignal(self): return bool(self.r["lowsignal"] == 1)

    def summary(self) -> str:
        r = self.r
        f = lambda v: "         ." if v is None or not np.isfinite(v) else f"{v:10.4f}"
        lines = ["-" * 72, "med2s: mediation in staggered-adoption DiD (two-stage first stage)",
                 f"  N = {r['N']:.0f}, treated rows {r['ntreat']:.0f}, adjust({self.adjust})",
                 "-" * 72,
                 f"  Total            {f(r['total'])}",
                 f"  NIE (indirect)   {f(r['dev_nie'])}",
                 f"  NDE (direct)     {f(r['dev_nde'])}",
                 f"  a                {f(r['a'])}",
                 f"  b (within{', adjusted' if self.adjust == 'placebo' else ', UNADJUSTED'}) {f(r['b_dev'])}"]
        if self.adjust == "placebo":
            lines += [f"  b (unadjusted)   {f(r['b_dev_unadj'])}",
                      f"  placebo rows {r['pl_n']:.0f}, signal share {f(r['sshare']).strip()}, "
                      f"t_d {f(r['sig_t']).strip()} ({r['sig_G']:.0f} clusters)"]
            if r["lowsignal"] == 1:
                lines.append("  LOW SIGNAL: the adjusted b-path may not be identified (a label; "
                             "report the bootstrap interval unconditionally).")
            lines.append("  Adjusted quantities have no analytic SE: use med2s_ci() for inference.")
        for w in self.warnings:
            lines.append("  warning: " + w)
        lines.append("-" * 72)
        return "\n".join(lines)

    def __repr__(self):
        return self.summary()


# ---------------------------------------------------------------- helpers

def _group_index(t: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """egen group(timevar) if mask: dense rank 1..K on masked rows, NaN elsewhere."""
    out = np.full(len(t), np.nan)
    _, inv = np.unique(t[mask], return_inverse=True)
    out[mask] = inv + 1
    return out


def _unit_min(unit_codes: np.ndarray, vals: np.ndarray, mask: np.ndarray, nunits: int) -> np.ndarray:
    """by unit: egen min(cond(mask, vals, .)) broadcast to rows."""
    m = np.full(nunits, np.inf)
    np.minimum.at(m, unit_codes[mask], vals[mask])
    m[np.isinf(m)] = np.nan
    return m[unit_codes]


def _unit_count(unit_codes, mask, nunits):
    return np.bincount(unit_codes[mask], minlength=nunits)[unit_codes]


def _demean_within(unit_codes, rows, *cols):
    """Subtract unit means over `rows` (FWL for absorb(unit))."""
    u = unit_codes[rows]
    _, inv = np.unique(u, return_inverse=True)
    cnt = np.bincount(inv)
    out = []
    for c in cols:
        v = c[rows]
        if v.ndim == 1:
            out.append(v - (np.bincount(inv, weights=v) / cnt)[inv])
        else:
            means = np.column_stack([np.bincount(inv, weights=v[:, j]) / cnt for j in range(v.shape[1])])
            out.append(v - means[inv])
    return out, len(cnt)


def _resid_on(y, X):
    """OLS residual of y on X (no constant added)."""
    if X is None or X.shape[1] == 0:
        return y
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def _cluster_sums(cl, s):
    _, inv = np.unique(cl, return_inverse=True)
    if s.ndim == 1:
        return np.bincount(inv, weights=s)
    return np.column_stack([np.bincount(inv, weights=s[:, j]) for j in range(s.shape[1])])


def _ols(y, X, cl=None, absorbed=0):
    """Stata reg/areg coefficient vector and SEs.

    X includes any constant. `absorbed` = number of absorbed levels (areg),
    whose df Stata counts in N - K. Cluster: V = G/(G-1) (N-1)/(N-K) sandwich;
    OLS: s^2 (X'X)^-1 with s^2 = RSS/(N-K).
    """
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    e = y - X @ beta
    K = k + absorbed
    if cl is None:
        V = XtX_inv * (e @ e) / (n - K)
    else:
        S = _cluster_sums(cl, X * e[:, None])
        G = S.shape[0]
        V = XtX_inv @ (S.T @ S) @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - K))
    return beta, np.sqrt(np.maximum(np.diag(V), 0))


def _f(x):
    return float(x) if x is not None else NAN


def _isnum(x):
    return x is not None and np.isfinite(x)


# ---------------------------------------------------------------- moments

def _pmom(uy, um, unit_codes, rows, x=None, cl=None, nose=False):
    """_med2s_pmom: partialled moments, within spec. Returns dict + rm (full length)."""
    n = int(rows.sum())
    nx = 0 if x is None else x.shape[1]
    rm_full = np.full(len(uy), np.nan)
    res = dict(slope=NAN, cov=NAN, var=NAN, se=NAN, n=n, q=NAN)
    if n == 0:
        res["q"] = nx
        return res, rm_full
    if x is None:
        (ry, rm), nunits = _demean_within(unit_codes, rows, uy, um)
    else:
        (ry, rm, xd), nunits = _demean_within(unit_codes, rows, uy, um, x)
        ry = _resid_on(ry, xd)
        rm = _resid_on(rm, xd)
    q = nunits + nx
    res["q"] = q
    rm_full[rows] = rm
    sxy = float(ry @ rm)
    sxx = float(rm @ rm)
    dfr = n - q
    if dfr > 0 and sxx > 0:
        res["slope"] = sxy / sxx
        res["cov"] = sxy / dfr
        res["var"] = sxx / dfr
        if not nose:
            e = ry - res["slope"] * rm
            if cl is None:
                res["se"] = math.sqrt((e @ e) / (n - 1) / sxx) if n > 1 else NAN
            else:
                g = _cluster_sums(cl[rows], rm * e)
                G = len(g)
                if G > 1:
                    res["se"] = math.sqrt((g @ g) / sxx ** 2 * G / (G - 1))
    return res, rm_full


def _sigse(rm1, rm0, rows1, rows0, df1, df0, clv):
    """_med2s_sigse: cluster-robust SE of d = v1 - v0."""
    out = dict(se=NAN, G=NAN, d=NAN)
    e1 = rm1[rows1] ** 2
    e0 = rm0[rows0] ** 2
    n1, n0 = len(e1), len(e0)
    if not (n1 > 0 and n0 > 0 and df1 > 0 and df0 > 0 and np.isfinite(df1) and np.isfinite(df0)):
        return out
    out["d"] = e1.sum() / df1 - e0.sum() / df0
    z = np.concatenate([(e1 - e1.mean()) / df1, -(e0 - e0.mean()) / df0])
    c = np.concatenate([clv[rows1], clv[rows0]])
    zg = _cluster_sums(c, z)
    G = len(zg)
    out["G"] = G
    if G > 1:
        out["se"] = math.sqrt(G / (G - 1) * float(zg @ zg))
    return out


# ---------------------------------------------------------------- main

def med2s(data: pd.DataFrame, outcome: str, mediator: str, absorb: list[str], treatment: str,
          cluster: str | None = None, x: list[str] | None = None, covars: list[str] | None = None,
          covarsm: list[str] | None = None, unitvar: str | None = None, timevar: str | None = None,
          adjust: str = "placebo", version: str = "dev", adjgap: int = 1, adjk: int = 3,
          anticipation: int = 0, sigcrit: float | str | None = 1.645, minsignal: float = 0.0,
          lean: bool = False, keep_singletons: bool = False,
          screen_ident: bool = True) -> Med2sResult:
    """Natural indirect and direct effects in staggered-adoption DiD.

    Mirrors Stata's ``med2s`` (same options, same defaults, same r() names).
    `absorb` lists the first-stage fixed effects; the first is the unit and the
    second the period unless `unitvar` / `timevar` are given.
    """
    adjust = adjust.lower()
    version = version.lower()
    if adjust not in ("placebo", "none"):
        raise Med2sError("adjust must be 'placebo' or 'none'")
    if version not in ("dev", "levels", "both"):
        raise Med2sError("version must be 'dev', 'levels' or 'both'")
    if isinstance(sigcrit, str):
        if sigcrit.strip().lower() in (".", "off", "none"):
            sigcrit = None
        else:
            sigcrit = float(sigcrit)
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
    n = len(df)
    num = lambda c: pd.to_numeric(df[c], errors="coerce").to_numpy(float)
    Y, M, D = num(outcome), num(mediator), num(treatment)
    touse = np.isfinite(Y) & np.isfinite(M) & np.isfinite(D)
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
    CQ = np.column_stack([num(c) for c in covars]) if covars else None
    CQm = np.column_stack([num(c) for c in covarsm]) if covarsm else None

    # anticipation: drop untreated rows within p periods before adoption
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

    # first stages (support, singleton and identification screens)
    fs_kw = dict(screen_ident=screen_ident, keep_singletons=keep_singletons)
    uY, iY = first_stage(Y, fe_arrs, D, touse, CQ, **fs_kw)
    uM, iM = first_stage(M, fe_arrs, D, touse, CQm, **fs_kw)
    for nm, info in (("outcome", iY), ("mediator", iM)):
        if info["n_unident"]:
            warnings.append(f"{info['n_unident']} treated row(s) dropped from the {nm} first stage: "
                            "their counterfactual is not identified (unit and period in different "
                            "connected components of the untreated rows)")
    est = touse & np.isfinite(uY) & np.isfinite(uM)
    Nest = int(est.sum())
    tr = est & (D == 1)
    ctl = est & (D == 0)
    R = {}

    # core: total, a, unadjusted within b, levels b
    ntreat = int(tr.sum())
    if ntreat == 0:
        raise Med2sError("no treated rows in the estimation sample")
    TOT = float(uY[tr].mean())
    VTOT = float(uY[tr].var(ddof=1)) / ntreat if ntreat > 1 else NAN
    if Xs is None:
        a = float(uM[tr].mean() - uM[ctl].mean())
        araw = float(M[tr].mean() - M[ctl].mean())
    else:
        Z = np.column_stack([D[est], Xs[est], np.ones(Nest)])
        a = float(np.linalg.lstsq(Z, uM[est], rcond=None)[0][0])
        araw = float(np.linalg.lstsq(Z, M[est], rcond=None)[0][0])
    clv_tr = cl_codes[tr] if cluster is not None else None
    # within (areg absorb(unit)) slope of uY on uM (+x) among treated rows
    if Xs is None:
        (ry, rmv), nu_tr = _demean_within(unit_codes, tr, uY, uM)
        Xw = rmv[:, None]
    else:
        (ry, rmv, xd), nu_tr = _demean_within(unit_codes, tr, uY, uM, Xs)
        Xw = np.column_stack([rmv, xd])
    # areg: K = regressors + constant + (levels - 1)
    bw, sew = _ols(ry, Xw, clv_tr, absorbed=nu_tr)
    bdev = float(bw[0])
    bdevse = NAN if lean else float(sew[0])
    blev = blevse = NAN
    if version != "dev":
        Zl = np.column_stack([M[tr]] + ([Xs[tr]] if Xs is not None else []) + [np.ones(ntreat)])
        bl, sel = _ols(uY[tr], Zl, clv_tr)
        blev = float(bl[0])
        blevse = NAN if lean else float(sel[0])
    NIEd, NIEl = a * bdev, a * blev
    NIEdse, NIElse = abs(a) * bdevse, abs(a) * blevse
    R.update(total=TOT, total_se=math.sqrt(VTOT), a=a, a_raw=araw, composition=araw - a,
             b_dev=bdev, b_dev_se=bdevse, b_lev=blev, b_lev_se=blevse,
             dev_nie=NIEd, dev_nde=TOT - NIEd, dev_nie_se=NIEdse,
             dev_nde_se=math.sqrt(VTOT + NIEdse ** 2),
             lev_nie=NIEl, lev_nde=TOT - NIEl, lev_nie_se=NIElse,
             lev_nde_se=math.sqrt(VTOT + NIElse ** 2), ntreat=ntreat)
    R["b_dev_unadj"], R["dev_nie_unadj"], R["dev_nde_unadj"] = R["b_dev"], R["dev_nie"], R["dev_nde"]
    for k in ("b_pl b_pl_se pl_n pl_total pl_a pl_adopt_idx real_adopt_idx pl_npre real_npre "
              "sshare lowsignal mom_c1 mom_v1 mom_c0 mom_v0 sig_d sig_se sig_t sig_F sig_G").split():
        R[k] = NAN
    lo_t = lo_s = False
    pl_unid_n = pl_sing_n = pl_sing_lost = NAN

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
        uYp, iYp = first_stage(Y, fe_arrs, Dp, pre, CQ, **fs_kw)
        uMp, iMp = first_stage(M, fe_arrs, Dp, pre, CQm, **fs_kw)
        pl_sing_n = max(iYp["n_single"], iMp["n_single"])
        pl_sing_lost = max(iYp["n_single_tr"], iMp["n_single_tr"])
        pl_unid_n = max(iYp["n_unident"], iMp["n_unident"])
        for nm, info in (("placebo outcome", iYp), ("placebo mediator", iMp)):
            if info["n_unident"]:
                warnings.append(f"{info['n_unident']} pseudo-treated row(s) dropped from the {nm} "
                                "first stage: counterfactual not identified")
        estp = pre & np.isfinite(uYp) & np.isfinite(uMp)
        plrows = estp & (Dp == 1)
        cl_all = cl_codes if cluster is not None else None
        m1, rm1 = _pmom(uY, uM, unit_codes, tr, Xs, None, nose=lean)
        m0, rm0 = _pmom(uYp, uMp, unit_codes, plrows, Xs, cl_all, nose=lean)
        Tc, Tv, Tdf = m1["cov"], m1["var"], m1["n"] - m1["q"]
        Pc, Pv, Pdf = m0["cov"], m0["var"], m0["n"] - m0["q"]
        R.update(mom_c1=Tc, mom_v1=Tv, mom_c0=Pc, mom_v0=Pv, b_pl=m0["slope"], b_pl_se=m0["se"])
        b_adj = NAN
        if _isnum(Tv) and _isnum(Pv) and Tv > 0:
            R["sshare"] = 1 - Pv / Tv
            if Tv > Pv:
                b_adj = (Tc - Pc) / (Tv - Pv)
        R["pl_n"] = int(plrows.sum())
        if not lean:
            R["pl_total"] = float(uYp[plrows].mean())
            R["pl_a"] = float(uMp[plrows].mean() - uMp[estp & (Dp == 0)].mean())
            npreR = _unit_count(unit_codes, est & (D == 0), nunits)
            npreP = _unit_count(unit_codes, estp & (Dp == 0), nunits)
            R["real_adopt_idx"] = float(aix[tr].mean())
            R["pl_adopt_idx"] = float(aix[plrows].mean())
            R["real_npre"] = float(npreR[tr].mean())
            R["pl_npre"] = float(npreP[plrows].mean())
        if _isnum(Tv) and _isnum(Pv):
            R["sig_d"] = Tv - Pv
            clv = cl_codes if cluster is not None else unit_codes
            s = _sigse(rm1, rm0, tr, plrows, Tdf, Pdf, clv)
            R["sig_se"], R["sig_G"] = s["se"], s["G"]
            if _isnum(s["se"]) and s["se"] > 0:
                R["sig_t"] = R["sig_d"] / s["se"]
                R["sig_F"] = R["sig_t"] ** 2
        if np.isfinite(sigc):
            lo_t = (not _isnum(R["sig_t"])) or R["sig_t"] < sigc
        lo_s = minsignal > 0 and _isnum(R["sshare"]) and R["sshare"] < minsignal
        R["lowsignal"] = int(lo_t or lo_s or not _isnum(R["sshare"]))
        R["b_dev"] = b_adj
        R["b_dev_se"] = NAN
        R["dev_nie"] = R["a"] * b_adj
        R["dev_nde"] = R["total"] - R["dev_nie"]
        R["dev_nie_se"] = R["dev_nde_se"] = NAN

    R.update(N=Nest, anticipation=anticipation, antic_n=antic_n, sigcrit=sigc, minsignal=minsignal,
             adjgap=adjgap, adjk=adjk, unid_n=max(iY["n_unident"], iM["n_unident"]),
             pl_unid_n=pl_unid_n,
             sing_n=max(iY["n_single"], iM["n_single"]),
             sing_lost=max(iY["n_single_tr"], iM["n_single_tr"]),
             pl_sing_n=pl_sing_n, pl_sing_lost=pl_sing_lost)
    R = {k: (float(v) if v is not None else NAN) for k, v in R.items()}
    return Med2sResult(r=R, adjust=adjust, version=version, warnings=warnings)
