"""med2s_multi_sens: sensitivity to treatment-induced confounding with several mediators
(PROTOTYPE).

r3, 2026-12-28 (review fixes): the per-mediator breakdown's nonmonotone is computed (it was
always 0): 1 if, at a scanned share above the breakdown, the NIE_k interval excludes 0 again
on the point estimate's side (excluding it on the other side is the estimate crossing 0);
the scan now runs over the whole grid. The point-estimate check uses the estimator's
positive-definite rule (with its 1e-10 floor), and a point estimate without moments is an
error (it was a KeyError, so med2s_multi_report(force=True) crashed). Results otherwise
unchanged.
r2, 2026-12-27, chat 1802f1b7 (branch multimed; not part of any release). r2: med2s_multi_report,
the results table (one block per model: a joint row and a row per mediator). Design:
/srv/med2s/notes/multimediator_design.md section 18.1; Ted's decisions 2026-12-27: covariance
share per mediator, pi = 0 only.

Model (med2s_sens's, in vectors). Treatment creates a confounder C on treated rows: C_M (a
K-vector) in the mediators, C_Y in Y, uncorrelated with S and N. kappa = cov(C_M, C_Y). With
pi = 0 (every mediator causal: C's part of M transmits to Y like any other variation)

    b(share) = (V1 - V0)^-1 (c1 - c0 - kappa),   kappa_k = share_k * (c1 - c0)_k,pe

kappa is held fixed in absolute terms across the draws, as in med2s_sens. A draw has a b
only when V1 - V0 is positive definite and every v1_k > 0 (with one mediator: v1 > 0 and
v1 - v0 > 0, med2s_sens's rule). With one mediator every number equals med2s_sens(pi = 0).

Reported:
  table       along a common share (every share_k equal): b_k, NIE_k, NIE and NDE at the
              point estimate, percentile intervals of NIE, NDE and each NIE_k
  breakdown   joint: the smallest common share at which the NIE interval contains 0 (as
              med2s_sens: bisection on [0, 1]; at a common share of 1, b = 0 at the point
              estimate);
              per mediator k: the smallest share_k (others 0) at which NIE_k's contains 0.
              With correlated mediators share_k = 1 does not make b_k 0 (the joint
              regression still gives M_k part of the others' covariance, through the
              off-diagonal of (V1 - V0)^-1). b_k is linear in share_k at the point
              estimate, but its percentile interval need not contain 0 over a single
              range of share_k: the search scans [0, 1] in steps of .01 and bisects the
              first bracket, so a range narrower than .01 can be missed; nonmonotone = 1
              when the interval excludes 0 again, on the point estimate's side, at a
              scanned share above the breakdown (past it, the estimate can cross 0 and
              the interval exclude 0 on the other side: that is not flagged).
              With one mediator it equals the joint breakdown.
  grid2       K = 2 only, optional: NIE interval over share_1 x share_2
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .bootstrap import stata_pctile
from .estimate import Med2sError

NAN = float("nan")
DEFAULT_SHARE = (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1)


def _mats(df, K):
    """(dV, dc, a, total, v1diag) per draw from the draws' moment columns."""
    B = len(df)
    S1, S0 = np.zeros((B, K, K)), np.zeros((B, K, K))
    for j in range(K):
        for l in range(j, K):
            for nm, M in (("S1", S1), ("S0", S0)):
                v = df[f"{nm}_{j + 1}{l + 1}"].to_numpy(float)
                M[:, j, l] = v
                M[:, l, j] = v
    c1 = np.column_stack([df[f"c1_{j + 1}"].to_numpy(float) for j in range(K)])
    c0 = np.column_stack([df[f"c0_{j + 1}"].to_numpy(float) for j in range(K)])
    a = np.column_stack([df[f"a{j + 1}"].to_numpy(float) for j in range(K)])
    return S1 - S0, c1 - c0, a, df["total"].to_numpy(float), np.diagonal(S1, axis1=1, axis2=2)


@dataclass
class Med2sMultiSens:
    mediators: list
    table: pd.DataFrame
    breakdown: pd.DataFrame | None
    r: dict
    grid2: pd.DataFrame | None = None
    reps: int = 0
    notes: dict = field(default_factory=dict)

    def summary(self) -> str:
        r, T, K = self.r, self.table, len(self.mediators)
        L = [f"Sensitivity to treatment-induced confounding, {K} mediators (prototype); "
             f"{self.reps} replications, pi = 0"]
        if r["lowsignal"] == 1:
            L.append("Not identified at the point estimate (joint flag): grid for reference only.")
        cih = f"[{r['level']:g}% CI]"
        L.append(f"{'share':>6} |{'NIE':>9}{cih:>20}{'NDE':>9}{cih:>20}")
        for _, t in T.iterrows():
            L.append(f"{t.share:6.2f} |{t.nie:9.4g}  [{t.nie_lo:8.4g},{t.nie_hi:8.4g}]"
                     f"{t.nde:9.4g}  [{t.nde_lo:8.4g},{t.nde_hi:8.4g}]")
        if self.breakdown is not None:
            for _, b in self.breakdown.iterrows():
                note = self.notes.get(b.what, "")
                L.append(f"Breakdown share, {b.what}: {b.share:.4f}" + (f" ({note})" if note else "")
                         + ("  [not monotone in share]" if b.nonmonotone == 1 else ""))
        return "\n".join(L)

    def __repr__(self):
        return self.summary()


def _eval(dV, dc, a, tot, v1, kappa, lo, hi):
    """Intervals at one confounding vector kappa (K,)."""
    B, K = dc.shape
    ok = np.all(np.isfinite(dc), axis=1) & np.all(np.isfinite(a), axis=1) & np.isfinite(tot) & \
        np.all(v1 > 0, axis=1) & np.all(np.isfinite(dV.reshape(B, -1)), axis=1)
    b = np.full((B, K), np.nan)
    if ok.any():
        dVo = dV[ok]
        lam = np.linalg.eigvalsh((dVo + np.transpose(dVo, (0, 2, 1))) / 2)
        pd_ = (lam[:, 0] > 0) & (lam[:, 0] > 1e-10 * np.maximum(lam[:, -1], 0))
        idx = np.flatnonzero(ok)[pd_]
        if len(idx):
            b[idx] = np.linalg.solve(dV[idx], (dc[idx] - kappa)[:, :, None])[:, :, 0]
    niek = a * b
    nie = niek.sum(axis=1)
    nie[~np.all(np.isfinite(b), axis=1)] = np.nan
    nde = tot - nie
    nv = int(np.isfinite(nie).sum())
    out = dict(nv=nv, nie_lo=NAN, nie_hi=NAN, nde_lo=NAN, nde_hi=NAN, inc0=NAN)
    for j in range(K):
        out[f"nie{j + 1}_lo"] = out[f"nie{j + 1}_hi"] = NAN
        out[f"inc0_{j + 1}"] = NAN
    if nv > 1:
        out.update(nie_lo=stata_pctile(nie, lo), nie_hi=stata_pctile(nie, hi),
                   nde_lo=stata_pctile(nde, lo), nde_hi=stata_pctile(nde, hi))
        out["inc0"] = float(out["nie_lo"] <= 0 and out["nie_hi"] >= 0)
        for j in range(K):
            l_, h_ = stata_pctile(niek[:, j], lo), stata_pctile(niek[:, j], hi)
            out[f"nie{j + 1}_lo"], out[f"nie{j + 1}_hi"] = l_, h_
            out[f"inc0_{j + 1}"] = float(l_ <= 0 and h_ >= 0)
    return out


def _search(f, tolerance):
    """Smallest s in [0, 1] with f(s) == 1 (CI includes 0), by bisection, as med2s_sens."""
    e0 = f(0.0)
    if not np.isfinite(e0):
        return NAN, "undefined (too few valid draws)"
    if e0 == 1:
        return 0.0, "the unadjusted-for-confounding CI already includes 0"
    if f(1.0) != 1:
        return NAN, "CI excludes 0 even at share 1 (check the draws)"
    a0, a1 = 0.0, 1.0
    while a1 - a0 > tolerance:
        m = (a0 + a1) / 2
        if f(m) == 1:
            a1 = m
        else:
            a0 = m
    return a1, ""


def _scan_search(f, tolerance, step=0.01, sign0=0.0):
    """Smallest s in [0, 1] with f(s) == 1: scan the whole grid, then bisect the first
    bracket. Returns (share, note, nonmonotone). f returns inc0 or (inc0, side), side
    +1 (interval above 0), -1 (below) or 0. nonmonotone (r3) = 1 if, at a scanned share
    above the first bracket, the interval excludes 0 again on the side of sign0 (the
    point estimate's sign at share 0). Excluding 0 on the other side is the estimate
    having crossed 0, expected past the breakdown when share_k = 1 does not make b_k 0."""
    grid = np.round(np.arange(0, 1 + step / 2, step), 10)
    ev = [f(float(g)) for g in grid]
    vals = np.array([e[0] if isinstance(e, tuple) else e for e in ev], float)
    sides = np.array([e[1] if isinstance(e, tuple) else NAN for e in ev], float)
    hit = np.flatnonzero(vals == 1)
    first = int(hit[0]) if len(hit) else len(grid)
    if not np.all(np.isfinite(vals[:first])):         # undefined before any bracket
        return NAN, "undefined (too few valid draws)", 0
    if not len(hit):
        return NAN, "CI excludes 0 for every share in [0, 1]", 0
    i = first
    nonmono = int(sign0 != 0 and np.any(sides[i + 1:] == sign0))
    if i == 0:
        return 0.0, "the unadjusted-for-confounding CI already includes 0", nonmono
    inc0 = lambda x: (lambda e: e[0] if isinstance(e, tuple) else e)(f(x))
    a0, a1 = float(grid[i - 1]), float(grid[i])
    while a1 - a0 > tolerance:
        m = (a0 + a1) / 2
        if inc0(m) == 1:
            a1 = m
        else:
            a0 = m
    return a1, "", nonmono


def med2s_multi_sens(ci: dict, share=DEFAULT_SHARE, level: float = 95, tolerance: float = 0.0005,
                     nobreakdown: bool = False, force: bool = False, grid2=None) -> Med2sMultiSens:
    """Sensitivity of the NIE and each NIE_k to treatment-induced confounding, from
    med2s_multi_ci's result (nothing is refit). pi = 0 only (Ted, 2026-12-27)."""
    point, df = ci["point"], ci["draws"]
    if point.adjust != "placebo":
        raise Med2sError("med2s_multi_sens: needs adjust='placebo'")
    mediators = point.mediators
    K = len(mediators)
    need = [f"c1_{j + 1}" for j in range(K)] + ["total"]
    if any(c not in df for c in need):
        raise Med2sError("med2s_multi_sens: draws have no moments (use med2s_multi_ci r4 or later)")
    lo, hi = (100 - level) / 2, 100 - (100 - level) / 2
    dV, dc, a, tot, v1 = _mats(df, K)
    if point.v.get("S1") is None or point.v.get("S0") is None or point.r.get("pd") != 1:
        raise Med2sError("med2s_multi_sens: the point-estimate b is undefined (V1 - V0 not positive definite)")
    dVpe = point.v["S1"] - point.v["S0"]
    dcpe = point.v["c1"] - point.v["c0"]
    ape, tpe = point.v["a"], point.r["total"]
    lowsig = int(point.r["lowsignal"] == 1)

    def at(s):                              # s: K-vector of shares
        return _eval(dV, dc, a, tot, v1, np.asarray(s, float) * dcpe, lo, hi)

    rows = []
    for s in share:
        e = at(np.full(K, s))
        b_pt = np.linalg.solve(dVpe, dcpe * (1 - s))
        niek = ape * b_pt
        row = dict(share=s, nie=float(niek.sum()), nie_lo=e["nie_lo"], nie_hi=e["nie_hi"],
                   nde=tpe - float(niek.sum()), nde_lo=e["nde_lo"], nde_hi=e["nde_hi"],
                   nvalid=e["nv"], ci_has0=e["inc0"])
        for j in range(K):
            row.update({f"b{j + 1}": b_pt[j], f"nie{j + 1}": niek[j], f"nie{j + 1}_lo": e[f"nie{j + 1}_lo"],
                        f"nie{j + 1}_hi": e[f"nie{j + 1}_hi"], f"ci{j + 1}_has0": e[f"inc0_{j + 1}"]})
        rows.append(row)
    T = pd.DataFrame(rows)
    b_pe = np.linalg.solve(dVpe, dcpe)
    r = dict(nie_pe=float(ape @ b_pe), total_pe=tpe, level=level, lowsignal=lowsig,
             **{f"b{j + 1}_pe": b_pe[j] for j in range(K)}, **{f"a{j + 1}_pe": ape[j] for j in range(K)})

    BD, notes = None, {}
    dobd = (not nobreakdown) and (not lowsig or force)
    if dobd:
        bds = []
        bd, note = _search(lambda s: at(np.full(K, s))["inc0"], tolerance)
        bds.append(("joint NIE (common share)", bd, _nonmono(T.share, T.ci_has0, bd, tolerance)))
        notes["joint NIE (common share)"] = note
        for j in range(K):
            what = f"NIE_{j + 1} {mediators[j]} (share_{j + 1}; others 0)"
            if K == 1:                                    # the same search, by definition
                bd, note, nm = bds[0][1], notes["joint NIE (common share)"], bds[0][2]
            else:
                def f(s, j=j):
                    v = np.zeros(K)
                    v[j] = s
                    e = at(v)
                    lo_, hi_ = e[f"nie{j + 1}_lo"], e[f"nie{j + 1}_hi"]
                    return e[f"inc0_{j + 1}"], (1.0 if lo_ > 0 else -1.0 if hi_ < 0 else 0.0)
                bd, note, nm = _scan_search(f, tolerance, sign0=float(np.sign(ape[j] * b_pe[j])))
            bds.append((what, bd, nm))
            notes[what] = note
        BD = pd.DataFrame(bds, columns=["what", "share", "nonmonotone"])
        r["breakdown_share"] = float(BD.share.iloc[0])
        for j in range(K):
            r[f"breakdown_share{j + 1}"] = float(BD.share.iloc[j + 1])
    G2 = None
    if grid2 is not None and K == 2:
        G2 = pd.DataFrame([dict(share1=s1, share2=s2, **{k: v for k, v in at([s1, s2]).items()
                                                            if k in ("nie_lo", "nie_hi", "inc0", "nv")})
                           for s1 in grid2 for s2 in grid2])
    return Med2sMultiSens(mediators=mediators, table=T, breakdown=BD, r=r, grid2=G2, reps=len(df), notes=notes)


def _nonmono(shares, has0, bd, tol):
    if not np.isfinite(bd):
        return 0
    s, h = np.asarray(shares, float), np.asarray(has0, float)
    ok = np.isfinite(h)
    return int(np.any(ok & (s >= 0) & (s < bd - tol) & (h == 1)) or np.any(ok & (s > bd + tol) & (h == 0)))


# ---------------------------------------------------------------- results table (r2)

class Med2sMultiReport(pd.DataFrame):
    """med2s_multi_report's table: one block per model, a joint row and a row per mediator
    (MultiIndex: model, row). `summary()` prints the compact table."""

    @property
    def _constructor(self):
        return pd.DataFrame

    def summary(self) -> str:
        lev = self.attrs.get("level", 95)

        def num(v):
            return "." if not np.isfinite(v) else (f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3f}")

        def ci(lo, hi):
            return f"[{num(lo)},{num(hi)}]" if np.isfinite(lo) else ""
        L = [f"Mediation results, several mediators ({lev:g}% percentile CIs; breakdown at pi = 0)",
             f"{'Model / mediator':<22}|{'Total':>16}{'NIE':>16}{'NDE':>16}{'t':>7}{'Breakdown':>10}"]
        for (model, row), t in self.iterrows():
            joint = row == "(joint)"
            name = (model if joint else "  " + row)[:21]
            if t.identified == 1:
                e = [num(t.total) if joint else "", num(t.nie), num(t.nde) if joint else ""]
                c = [ci(t.total_lo, t.total_hi) if joint else "", ci(t.nie_lo, t.nie_hi),
                     ci(t.nde_lo, t.nde_hi) if joint else ""]
                bd = "." if not np.isfinite(t.breakdown) else f"{t.breakdown:.2f}"
            else:
                e = [num(t.total) if joint else "", "not ident.", "--" if joint else ""]
                c = [ci(t.total_lo, t.total_hi) if joint else "", "" if joint else "drop, re-estimate", ""]
                bd = "--"
            L.append(f"{name:<22}|{e[0]:>16}{e[1]:>16}{e[2]:>16}{t.t:>7.2f}{bd:>10}")
            L.append(f"{'':<22}|{c[0]:>16}{c[1]:>16}{c[2]:>16}")
        return "\n".join(L)


def med2s_multi_report(ci_list, labels=None, level: float = 95, export: str | None = None,
                       force: bool = False) -> Med2sMultiReport:
    """The main results table for one or more med2s_multi_ci results (one model each).

    Per model, a joint row (total, NIE, NDE with percentile CIs, the joint t, the joint
    breakdown share) and a row per mediator (NIE_k with CI, t_k, signal share, its own
    breakdown share). Joint flag fired: the model's NIE, NDE and breakdowns are reported as
    not identified; a mediator's flag fired: that mediator's NIE_k and breakdown are (drop
    it and re-estimate). force=True reports them anyway. With one mediator the joint row
    equals med2s_report's row for the same draws.
    """
    if not isinstance(ci_list, (list, tuple)):
        ci_list = [ci_list]
    if labels is not None and len(labels) != len(ci_list):
        raise Med2sError(f"{len(labels)} labels for {len(ci_list)} models")
    plo, phi = (100 - level) / 2, 100 - (100 - level) / 2
    rows, idx = [], []
    for i, ci in enumerate(ci_list):
        p, d = ci["point"], ci["draws"]
        K = len(p.mediators)
        model = labels[i] if labels is not None else " + ".join(p.mediators)

        def interval(col):
            v = d[col].to_numpy(float) if col in d else np.array([])
            ok = np.isfinite(v).sum() > 1
            return (stata_pctile(v, plo), stata_pctile(v, phi)) if ok else (NAN, NAN)
        ident = int(p.r["lowsignal"] != 1 and np.isfinite(p.r["nie"]))
        sens = None
        if ident or force:
            try:
                sens = med2s_multi_sens(ci, share=(0,), level=level, force=force)
            except Med2sError:
                sens = None
        tl, th = interval("total")
        nl, nh = interval("nie")
        dl, dh = interval("nde")
        show = ident or force
        rows.append(dict(total=p.r["total"], total_lo=tl, total_hi=th,
                         nie=p.r["nie"] if show else NAN, nie_lo=nl if show else NAN, nie_hi=nh if show else NAN,
                         nde=p.r["nde"] if show else NAN, nde_lo=dl if show else NAN, nde_hi=dh if show else NAN,
                         t=p.r["sig_lam_t"], sshare=p.v["sshare"][0] if K == 1 else NAN,
                         breakdown=sens.r.get("breakdown_share", NAN) if (sens is not None and show) else NAN,
                         identified=int(show)))
        idx.append((model, "(joint)"))
        for j in range(K):
            ik = int(show and p.v["lowsignal"][j] != 1) if not force else int(show)
            kl, kh = interval(f"nie{j + 1}")
            rows.append(dict(total=NAN, total_lo=NAN, total_hi=NAN,
                             nie=p.v["nie"][j] if ik else NAN, nie_lo=kl if ik else NAN, nie_hi=kh if ik else NAN,
                             nde=NAN, nde_lo=NAN, nde_hi=NAN, t=p.v["sig_t"][j], sshare=p.v["sshare"][j],
                             breakdown=sens.r.get(f"breakdown_share{j + 1}", NAN) if (sens is not None and ik) else NAN,
                             identified=ik))
            idx.append((model, p.mediators[j]))
    T = Med2sMultiReport(rows, index=pd.MultiIndex.from_tuples(idx, names=["model", "row"]))
    T.attrs.update(level=level, force=force)
    if export:
        T.reset_index().to_csv(export, index=False)
    return T
