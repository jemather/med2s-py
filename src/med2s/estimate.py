"""med2s point estimates: a port of med2s.ado and its helpers.

Every returned quantity keeps the Stata r() name, so results can be compared
one-to-one with the Stata package.

1.1.0 (2026-12-14): weights= (a column, constant within unit), as Stata
med2s 1.1.0's [pweight]/[aweight]; unweighted arithmetic unchanged.
1.1.0 (2026-12-16): compact display (as Stata med2s): header, one table, one-line
notes; the placebo readouts left the display (every value stays in `r`).
With a single cluster the clustered SEs are 0, as Stata (they raised
ZeroDivisionError, which stopped med2s_ci when a rep drew one treated
cluster). Estimates unchanged.
1.1.0 (2026-12-27): when the placebo refit keeps no rows (pl_n 0) the placebo readouts
are NaN without a RuntimeWarning ("Mean of empty slice"), as Stata's
summarize. Values unchanged.
1.1.0 (2026-12-27): display, as Stata med2s: with no placebo rows left the note
says so, not "d = v1 - v0 <= 0". Values unchanged.
1.1.0 (2026-12-27): every column med2s reads as a number (outcome, mediator, treatment,
absorb, unitvar, timevar, x, covars, covarsm, weights) must have a numeric
dtype, as Stata's `varlist numeric`; a string column is refused with an error
naming it. It was coerced with pd.to_numeric(errors="coerce"): ids with
letters became NaN and their rows were dropped without a word. cluster may
still be a string. Values on numeric data unchanged.
1.1.0 (2026-12-28): the within b-path's regression omits an x() column that adds no rank
(e.g. constant within unit, so absorbed by the unit effect), as Stata's areg; it was kept
and counted in N - K, so b_dev_se under adjust='none' was slightly off (tests/data p4,
x constant within unit, cluster state: .0248832012 against Stata's .0248753701).
Coefficients unchanged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import _display as D
from .firststage import first_stage

NAN = float("nan")


class Med2sError(ValueError):
    """Invalid input or an estimator that cannot run on this sample."""


def _require_numeric(df, cols):
    """Refuse non-numeric columns (1.1.0, 2026-12-27), as Stata's `varlist numeric`.

    String ids are not converted: coercion turned ids with letters into NaN
    and dropped their rows silently. bool counts as numeric."""
    for c in dict.fromkeys(c for c in cols if c is not None):
        if c not in df.columns:
            raise Med2sError(f"variable {c} not found")
        if not pd.api.types.is_numeric_dtype(df[c]):
            raise Med2sError(
                f"variable {c} is not numeric (dtype {df[c].dtype}); med2s does not convert "
                f"strings. Encode it as numbers first, e.g. with pd.factorize "
                f"(cluster= may be a string)")


@dataclass
class Med2sResult:
    """Point estimates. `r` holds every scalar under its Stata r() name."""

    r: dict = field(default_factory=dict)
    adjust: str = "placebo"
    version: str = "dev"
    warnings: list = field(default_factory=list)
    weights: str | None = None
    outcome: str = ""
    mediator: str = ""
    treatment: str = ""
    nclusters: int | None = None        # clusters in the estimation sample (display)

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
        """The compact display (1.1.0): header, one table, one-line notes that
        appear only when they apply. Every value it leaves out is in `r`."""
        r = self.r
        L = ["", D.header("Mediation, two-stage DiD", "Number of obs", D.fc(r["N"])),
             D.header("Outcome:   " + D.abbrev(self.outcome, 32), "Treated rows", D.fc(r["ntreat"])),
             D.header("Mediator:  " + D.abbrev(self.mediator, 32),
                      *(("Clusters", D.fc(self.nclusters)) if self.nclusters is not None else ())),
             D.header("Treatment: " + D.abbrev(self.treatment, 32),
                      *(("Weights", D.abbrev(self.weights, 10)) if self.weights else ())),
             D.hline("-"), D.at((14, "|"), (15, f"{'Estimate':>11}")), D.hline("+"),
             D.trow("Total", [r["total"]]), D.trow("NIE", [r["dev_nie"]]),
             D.trow("NDE", [r["dev_nde"]]), D.trow("a-path", [r["a"]]),
             D.trow("b-path", [r["b_dev"]])]
        if self.version in ("levels", "both"):
            L += [D.hline("+"), D.trow("NIE levels", [r["lev_nie"]]),
                  D.trow("NDE levels", [r["lev_nde"]]), D.trow("b levels", [r["b_lev"]])]
        L.append(D.hline("-"))
        sigc = r["sigcrit"]
        if self.adjust == "placebo":
            L.append(f"Placebo-adjusted b (gap {r['adjgap']:.0f}, k {r['adjk']:.0f}). "
                     f"t_d = {D.f(r['sig_t'], 4, 2).strip()}. Inference: med2s_ci.")
            if not _isnum(r["b_dev"]):
                L.append("b-path undefined (no placebo rows left): NIE and NDE are not identified." if r["pl_n"] == 0 else
                         "b-path undefined (d = v1 - v0 <= 0): NIE and NDE are not identified.")
            elif r["lowsignal"] == 1:
                why = []
                if np.isfinite(sigc) and (not _isnum(r["sig_t"]) or r["sig_t"] < sigc):
                    why.append(f"t_d = {D.f(r['sig_t'], 4, 2).strip()} < {sigc:g}")
                if r["minsignal"] > 0 and _isnum(r["sshare"]) and r["sshare"] < r["minsignal"]:
                    why.append(f"signal share < {r['minsignal']:g}")
                L.append(f"b-path, NIE, NDE not identified ({'; '.join(why)}).")
            elif _isnum(r["sig_G"]) and r["sig_G"] < 100 and np.isfinite(sigc):
                L.append("Fewer than 100 clusters: t_d is liberal; check med2s_ci's bound for d.")
            if _isnum(r["pl_sing_n"]) and r["pl_sing_n"] > 0:
                L.append(f"Placebo refit: {r['pl_sing_n']:.0f} singleton row(s) dropped, "
                         f"{r['pl_sing_lost']:.0f} placebo row(s) lost.")
        else:
            L += ["Unadjusted b. Inference: med2s_ci.",
                  "adjust='none': b-path biased toward the mediator's ordinary variation."]
        if r["sing_n"] > 0:
            L.append(f"Singletons: {r['sing_n']:.0f} row(s) dropped, "
                     f"{r['sing_lost']:.0f} treated row(s) lost.")
        nu = r["unid_n"] + (r["pl_unid_n"] if _isnum(r["pl_unid_n"]) else 0)
        if nu > 0:
            L.append(f"Not identified: {nu:.0f} treated/placebo row(s) dropped; "
                     "see the docs on identification.")
        return D.fit(L)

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


def _demean_within(unit_codes, rows, *cols, w=None):
    """Subtract unit means over `rows` (FWL for absorb(unit)).

    w: optional full-length weights; the unit means are then weighted means
    (areg [aw]). Unweighted arithmetic is unchanged from 1.0.0.
    """
    u = unit_codes[rows]
    _, inv = np.unique(u, return_inverse=True)
    if w is None:
        cnt = np.bincount(inv)
        mean = lambda v: np.bincount(inv, weights=v) / cnt
    else:
        wr = w[rows]
        cnt = np.bincount(inv, weights=wr)
        mean = lambda v: np.bincount(inv, weights=wr * v) / cnt
    out = []
    for c in cols:
        v = c[rows]
        if v.ndim == 1:
            out.append(v - mean(v)[inv])
        else:
            means = np.column_stack([mean(v[:, j]) for j in range(v.shape[1])])
            out.append(v - means[inv])
    return out, len(cnt)


def _resid_on(y, X, w=None):
    """OLS (WLS if w is given) residual of y on X (no constant added)."""
    if X is None or X.shape[1] == 0:
        return y
    if w is None:
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    else:
        sw = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return y - X @ beta


def _wmean(v, w=None):
    """Mean, or weighted mean (summarize [aw]). No rows: NaN, as summarize's r(mean)."""
    if v.size == 0:
        return NAN
    return float(v.mean()) if w is None else float(np.sum(w * v) / np.sum(w))


def _cluster_sums(cl, s):
    _, inv = np.unique(cl, return_inverse=True)
    if s.ndim == 1:
        return np.bincount(inv, weights=s)
    return np.column_stack([np.bincount(inv, weights=s[:, j]) for j in range(s.shape[1])])


def _rank_cols(X, scale, tol=1e-9):
    """Columns of X to keep, in order, as areg's omission rule (1.1.0, 2026-12-28): a
    column is kept if it adds rank to the ones kept before it, relative to `scale` (its
    norm before the within-unit demeaning). Column 0 is always kept."""
    keep, Q = [0], X[:, :1] / max(np.linalg.norm(X[:, 0]), 1e-300)
    for j in range(1, X.shape[1]):
        x = X[:, j]
        r = x - Q @ (Q.T @ x)
        r = r - Q @ (Q.T @ r)
        nr = np.linalg.norm(r)
        if scale[j] > 0 and nr > tol * scale[j]:
            keep.append(j)
            Q = np.column_stack([Q, r / nr])
    return keep


def _ols(y, X, cl=None, absorbed=0, w=None):
    """Stata reg/areg coefficient vector and SEs.

    X includes any constant. `absorbed` = number of absorbed levels (areg),
    whose df Stata counts in N - K. Cluster: V = G/(G-1) (N-1)/(N-K) sandwich;
    OLS: s^2 (X'X)^-1 with s^2 = RSS/(N-K). w: aweights, normalized to sum
    to N as Stata does (X'WX, weighted RSS, scores w x e).
    """
    n, k = X.shape
    if w is None:
        XtX_inv = np.linalg.pinv(X.T @ X)
        beta = XtX_inv @ (X.T @ y)
        e = y - X @ beta
        we = e
        rss = e @ e
    else:
        wn = w * (n / np.sum(w))
        XtX_inv = np.linalg.pinv(X.T @ (X * wn[:, None]))
        beta = XtX_inv @ (X.T @ (wn * y))
        e = y - X @ beta
        we = wn * e
        rss = e @ we
    K = k + absorbed
    if cl is None:
        V = XtX_inv * rss / (n - K) if n - K > 0 else np.full_like(XtX_inv, np.nan)
    else:
        S = _cluster_sums(cl, X * we[:, None])
        G = S.shape[0]
        # 1.1.0: one cluster gives SE 0, as Stata (it raised ZeroDivisionError,
        # e.g. in a bootstrap rep that drew a single treated cluster)
        if n - K <= 0:
            V = np.full_like(XtX_inv, np.nan)
        else:
            V = XtX_inv @ (S.T @ S) @ XtX_inv * (G / (G - 1) if G > 1 else 0.0) * ((n - 1) / (n - K))
    return beta, np.sqrt(np.maximum(np.diag(V), 0))


def _f(x):
    return float(x) if x is not None else NAN


def _isnum(x):
    return x is not None and np.isfinite(x)


# ---------------------------------------------------------------- moments

def _pmom(uy, um, unit_codes, rows, x=None, cl=None, nose=False, w=None):
    """_med2s_pmom: partialled moments, within spec. Returns dict + rm (full length).

    w (1.1.0): weighted unit means and sums; df = sum(w) - sum over units of
    the unit's mean weight - nx * mean(w), which is n - q unweighted.
    """
    n = int(rows.sum())
    nx = 0 if x is None else x.shape[1]
    rm_full = np.full(len(uy), np.nan)
    res = dict(slope=NAN, cov=NAN, var=NAN, se=NAN, n=n, q=NAN, df=NAN)
    if n == 0:
        res["q"] = nx
        return res, rm_full
    wr = None if w is None else w[rows]
    if x is None:
        (ry, rm), nunits = _demean_within(unit_codes, rows, uy, um, w=w)
    else:
        (ry, rm, xd), nunits = _demean_within(unit_codes, rows, uy, um, x, w=w)
        ry = _resid_on(ry, xd, wr)
        rm = _resid_on(rm, xd, wr)
    q = nunits + nx
    res["q"] = q
    rm_full[rows] = rm
    dfr = n - q
    if wr is None:
        sxy = float(ry @ rm)
        sxx = float(rm @ rm)
        dfw = dfr
    else:
        sxy = float(np.sum(wr * ry * rm))
        sxx = float(np.sum(wr * rm * rm))
        W = float(np.sum(wr))
        _, inv = np.unique(unit_codes[rows], return_inverse=True)
        unit_w = np.bincount(inv, weights=wr) / np.bincount(inv)
        dfw = W - float(unit_w.sum()) - nx * W / n
    res["df"] = dfw
    if dfr > 0 and dfw > 0 and sxx > 0:
        res["slope"] = sxy / sxx
        res["cov"] = sxy / dfw
        res["var"] = sxx / dfw
        if not nose:
            e = ry - res["slope"] * rm
            wn = np.ones(n) if wr is None else wr * (n / np.sum(wr))
            sxxn = float(np.sum(wn * rm * rm))
            if cl is None:
                res["se"] = math.sqrt(float(np.sum(wn * e * e)) / (n - 1) / sxxn) if n > 1 else NAN
            else:
                g = _cluster_sums(cl[rows], wn * rm * e)
                G = len(g)
                if G > 1:
                    res["se"] = math.sqrt((g @ g) / sxxn ** 2 * G / (G - 1))
                elif G == 1:
                    res["se"] = 0.0     # 1.1.0: as Stata
    return res, rm_full


def _sigse(rm1, rm0, rows1, rows0, df1, df0, clv, w=None):
    """_med2s_sigse: cluster-robust SE of d = v1 - v0 (weighted influence if w)."""
    out = dict(se=NAN, G=NAN, d=NAN)
    e1 = rm1[rows1] ** 2
    e0 = rm0[rows0] ** 2
    n1, n0 = len(e1), len(e0)
    if not (n1 > 0 and n0 > 0 and df1 > 0 and df0 > 0 and np.isfinite(df1) and np.isfinite(df0)):
        return out
    w1 = np.ones(n1) if w is None else w[rows1]
    w0 = np.ones(n0) if w is None else w[rows0]
    if w is None:
        out["d"] = e1.sum() / df1 - e0.sum() / df0
        z = np.concatenate([(e1 - e1.mean()) / df1, -(e0 - e0.mean()) / df0])
    else:
        s1, s0 = float(np.sum(w1 * e1)), float(np.sum(w0 * e0))
        out["d"] = s1 / df1 - s0 / df0
        m1, m0 = s1 / w1.sum(), s0 / w0.sum()
        z = np.concatenate([w1 * (e1 - m1) / df1, -w0 * (e0 - m0) / df0])
    c = np.concatenate([clv[rows1], clv[rows0]])
    zg = _cluster_sums(c, z)
    G = len(zg)
    out["G"] = G
    if G > 1:
        out["se"] = math.sqrt(G / (G - 1) * float(zg @ zg))
    return out


def _check_weights(Wt, touse, unit_codes, nunits, unitvar):
    """The weight rules (Stata _med2s_wcheck): missing weight leaves the sample;
    negative is an error; weights must be constant within unit; weight 0 leaves
    the sample. Returns the new touse."""
    touse = touse & np.isfinite(Wt)
    if np.any(touse & (Wt < 0)):
        raise Med2sError("weights must be nonnegative")
    lo = np.full(nunits, np.inf)
    hi = np.full(nunits, -np.inf)
    np.minimum.at(lo, unit_codes[touse], Wt[touse])
    np.maximum.at(hi, unit_codes[touse], Wt[touse])
    nvary = int(np.sum(touse & (lo[unit_codes] != hi[unit_codes])))
    if nvary:
        raise Med2sError(f"weights must be constant within each unit ({unitvar}): {nvary} row(s) "
                         "belong to units whose weight varies. Use a fixed weight per unit, such as "
                         "its pre-period or base-year value.")
    touse = touse & (Wt > 0)
    if not touse.any():
        raise Med2sError("no observations with positive weight")
    return touse


# ---------------------------------------------------------------- main

def med2s(data: pd.DataFrame, outcome: str, mediator: str, absorb: list[str], treatment: str,
          cluster: str | None = None, x: list[str] | None = None, covars: list[str] | None = None,
          covarsm: list[str] | None = None, unitvar: str | None = None, timevar: str | None = None,
          adjust: str = "placebo", version: str = "dev", adjgap: int = 1, adjk: int = 3,
          anticipation: int = 0, sigcrit: float | str | None = 1.645, minsignal: float = 0.0,
          lean: bool = False, keep_singletons: bool = False,
          screen_ident: bool = True, weights: str | None = None) -> Med2sResult:
    """Natural indirect and direct effects in staggered-adoption DiD.

    Mirrors Stata's ``med2s`` (same options, same defaults, same r() names).
    `absorb` lists the first-stage fixed effects; the first is the unit and the
    second the period unless `unitvar` / `timevar` are given.

    `weights` names a column of nonnegative weights, constant within each unit
    (Stata's [pweight] or [aweight], which give the same results). Total, a,
    NIE and NDE become weighted averages over treated rows; units with weight
    0 are left out.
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
    _require_numeric(df, [outcome, mediator, treatment, *absorb, unitvar, timevar,
                          *(x or []), *(covars or []), *(covarsm or []), weights])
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

    # weights (1.1.0): nonnegative, constant within unit; weight-0 units out
    Wt = None
    if weights is not None:
        Wt = num(weights)
        touse = _check_weights(Wt, touse, unit_codes, nunits, unitvar)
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
    fs_kw = dict(screen_ident=screen_ident, keep_singletons=keep_singletons, w=Wt)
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
    wtr = None if Wt is None else Wt[tr]
    wct = None if Wt is None else Wt[ctl]
    if Wt is None:
        TOT = float(uY[tr].mean())
        VTOT = float(uY[tr].var(ddof=1)) / ntreat if ntreat > 1 else NAN
    else:
        SW = float(wtr.sum())
        TOT = float(np.sum(wtr * uY[tr])) / SW
        VTOT = (float(np.sum((wtr * (uY[tr] - TOT)) ** 2)) / SW ** 2 * ntreat / (ntreat - 1)
                if ntreat > 1 else NAN)
    if Xs is None:
        a = _wmean(uM[tr], wtr) - _wmean(uM[ctl], wct)
        araw = _wmean(M[tr], wtr) - _wmean(M[ctl], wct)
    else:
        Z = np.column_stack([D[est], Xs[est], np.ones(Nest)])
        we = None if Wt is None else Wt[est]
        if we is None:
            a = float(np.linalg.lstsq(Z, uM[est], rcond=None)[0][0])
            araw = float(np.linalg.lstsq(Z, M[est], rcond=None)[0][0])
        else:
            sw = np.sqrt(we)
            a = float(np.linalg.lstsq(Z * sw[:, None], uM[est] * sw, rcond=None)[0][0])
            araw = float(np.linalg.lstsq(Z * sw[:, None], M[est] * sw, rcond=None)[0][0])
    clv_tr = cl_codes[tr] if cluster is not None else None
    # within (areg absorb(unit)) slope of uY on uM (+x) among treated rows
    if Xs is None:
        (ry, rmv), nu_tr = _demean_within(unit_codes, tr, uY, uM, w=Wt)
        Xw = rmv[:, None]
    else:
        (ry, rmv, xd), nu_tr = _demean_within(unit_codes, tr, uY, uM, Xs, w=Wt)
        Xw = np.column_stack([rmv, xd])
    # 1.1.0 (2026-12-28): an x() column that adds no rank (constant within unit, so
    # absorbed: ~1e-16 after demeaning) is omitted, as areg omits it; it stayed in
    # N - K. Column 0 (the mediator) is always kept, as before.
    if Xs is not None:
        raw = np.column_stack([uM[tr], Xs[tr]])
        Xw = Xw[:, _rank_cols(Xw, np.linalg.norm(raw, axis=0))]
    # areg: K = regressors + constant + (levels - 1)
    bw, sew = _ols(ry, Xw, clv_tr, absorbed=nu_tr, w=wtr)
    bdev = float(bw[0])
    bdevse = NAN if lean else float(sew[0])
    blev = blevse = NAN
    if version != "dev":
        Zl = np.column_stack([M[tr]] + ([Xs[tr]] if Xs is not None else []) + [np.ones(ntreat)])
        bl, sel = _ols(uY[tr], Zl, clv_tr, w=wtr)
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
        m1, rm1 = _pmom(uY, uM, unit_codes, tr, Xs, None, nose=lean, w=Wt)
        m0, rm0 = _pmom(uYp, uMp, unit_codes, plrows, Xs, cl_all, nose=lean, w=Wt)
        Tc, Tv, Tdf = m1["cov"], m1["var"], m1["df"]
        Pc, Pv, Pdf = m0["cov"], m0["var"], m0["df"]
        R.update(mom_c1=Tc, mom_v1=Tv, mom_c0=Pc, mom_v0=Pv, b_pl=m0["slope"], b_pl_se=m0["se"])
        b_adj = NAN
        if _isnum(Tv) and _isnum(Pv) and Tv > 0:
            R["sshare"] = 1 - Pv / Tv
            if Tv > Pv:
                b_adj = (Tc - Pc) / (Tv - Pv)
        R["pl_n"] = int(plrows.sum())
        if not lean:
            wv = (lambda rows: None) if Wt is None else (lambda rows: Wt[rows])
            pl0 = estp & (Dp == 0)
            R["pl_total"] = _wmean(uYp[plrows], wv(plrows))
            R["pl_a"] = _wmean(uMp[plrows], wv(plrows)) - _wmean(uMp[pl0], wv(pl0))
            npreR = _unit_count(unit_codes, est & (D == 0), nunits)
            npreP = _unit_count(unit_codes, pl0, nunits)
            R["real_adopt_idx"] = _wmean(aix[tr], wv(tr))
            R["pl_adopt_idx"] = _wmean(aix[plrows], wv(plrows))
            R["real_npre"] = _wmean(npreR[tr], wv(tr))
            R["pl_npre"] = _wmean(npreP[plrows], wv(plrows))
        if _isnum(Tv) and _isnum(Pv):
            R["sig_d"] = Tv - Pv
            clv = cl_codes if cluster is not None else unit_codes
            s = _sigse(rm1, rm0, tr, plrows, Tdf, Pdf, clv, w=Wt)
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
    ncl = int(len(np.unique(cl_codes[est]))) if cluster is not None else None
    return Med2sResult(r=R, adjust=adjust, version=version, warnings=warnings, weights=weights,
                       outcome=outcome, mediator=mediator, treatment=treatment, nclusters=ncl)
