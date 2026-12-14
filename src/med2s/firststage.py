"""Two-stage DiD first stage (Gardner 2021), as in the Stata package.

Fit Y on fixed effects (and optional covariates) using untreated rows only;
the residual on every row is Y minus the fitted counterfactual.

The solver is a port of med2s.mata, itself adapted from did2s
(Copyright (c) Kyle Butts, MIT License; see NOTICE): Jacobi-preconditioned conjugate gradients on the normal equations of
the untreated rows, started from zero, so a consistent singular system
converges to the minimum-norm solution. Fixed-effect levels with no untreated
support are screened out first, then singleton levels among untreated rows
(to a fixed point, reghdfe convention; keep_singletons=True keeps them), then
rows whose counterfactual is not identified, as in Stata 1.0.0.

1.1.0: optional weights `w` (one per row): the untreated rows are fitted by
weighted least squares, X0'W X0 b = X0'W y, as med2s.mata 1.1.0. The
identification screen stays unweighted, as in Stata (positive weights do not
change the row space).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class Design:
    """Sparse first-stage design on the screened sample."""

    X: sp.csr_matrix          # all rows x (covariates + supported FE levels)
    w0: np.ndarray            # weight on untreated rows (1 if unweighted), 0 on treated
    dprec: np.ndarray         # Jacobi preconditioner diag(X0'W X0)

    def m0v(self, v: np.ndarray) -> np.ndarray:
        return self.X.T @ (self.w0[:, None] * (self.X @ v)) if v.ndim == 2 \
            else self.X.T @ (self.w0 * (self.X @ v))


def support_screen(fes: list[np.ndarray], treat: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Drop rows whose level, in any FE dimension, has no untreated row.

    Iterated as in med2s_firststage (up to 20 passes). Returns the new keep mask.
    """
    keep = keep.copy()
    for _ in range(20):
        bad = np.zeros_like(keep)
        for f in fes:
            fk = f[keep]
            levels, inv = np.unique(fk, return_inverse=True)
            sup = np.bincount(inv, weights=(treat[keep] == 0).astype(float),
                              minlength=len(levels)) > 0
            b = np.zeros(keep.sum(), dtype=bool)
            b[~sup[inv]] = True
            bad[np.flatnonzero(keep)[b]] = True
        if not bad.any():
            break
        keep &= ~bad
    return keep


def peel_singletons(fes: list[np.ndarray], treat: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Singleton screen (port of _med2s_peel_single, med2s.mata 1.0.0).

    Among untreated kept rows, drop every row whose level in some FE
    dimension has exactly one untreated row left, to a fixed point. Returns
    the mask of untreated rows dropped (treated rows are never flagged here).
    """
    alive = keep & (treat == 0)
    start = alive.copy()
    codes = [np.unique(f, return_inverse=True)[1] for f in fes]
    while True:
        drop = np.zeros_like(alive)
        for c in codes:
            cnt = np.bincount(c[alive], minlength=c.max() + 1)
            drop |= alive & (cnt[c] == 1)
        if not drop.any():
            break
        alive &= ~drop
    return start & ~alive


def build_design(fes: list[np.ndarray], treat: np.ndarray,
                 covars: np.ndarray | None = None, w: np.ndarray | None = None) -> Design:
    """Design on rows that already passed the support screen."""
    n = len(treat)
    w0 = (treat == 0).astype(float)
    if w is not None:
        w0 = w * w0
    blocks = []
    if covars is not None and covars.shape[1] > 0:
        blocks.append(sp.csr_matrix(covars.astype(float)))
    for f in fes:
        _, inv = np.unique(f, return_inverse=True)
        L = inv.max() + 1
        blocks.append(sp.csr_matrix((np.ones(n), (np.arange(n), inv)), shape=(n, L)))
    X = sp.hstack(blocks, format="csr")
    dprec = np.asarray(X.multiply(X).T @ w0).ravel()
    dprec = dprec + (dprec <= 0)
    return Design(X=X, w0=w0, dprec=dprec)


def pcg(des: Design, c: np.ndarray, tol: float = 1e-12, maxiter: int = 2000):
    """Port of _med2s_pcg for one right-hand side. Returns (b, relres)."""
    k = des.X.shape[1]
    b = np.zeros(k)
    normc = np.sqrt(c @ c)
    if normc <= 0:
        return b, 0.0
    r = c.copy()
    z = r / des.dprec
    p = z.copy()
    rz = r @ z
    relres = 1.0
    for _ in range(maxiter):
        Ap = des.m0v(p)
        pAp = p @ Ap
        if pAp <= 0:
            break
        alpha = rz / pAp
        b += alpha * p
        r -= alpha * Ap
        relres = np.sqrt(r @ r) / normc
        if relres < tol or relres > 1e6:
            break
        z = r / des.dprec
        rznew = r @ z
        p = z + (rznew / rz) * p
        rz = rznew
    return b, relres


def unidentified_rows(des: Design, treat: np.ndarray, tol: float = 1e-12,
                      maxiter: int = 2000) -> np.ndarray:
    """Treated rows whose counterfactual is not identified by the untreated rows.

    Port of _med2s_flag_unid (med2s.mata 1.0.0). A row's fitted value is
    identified iff its design row lies in the row space of the untreated
    design X0. For a direction v, the PCG solution b of X0'X0 b = X0'X0 v
    (from zero) is v's projection onto that row space, so n = v - b is a
    null-space direction: x_i'n = 0 on identified rows and, for a generic v,
    nonzero on unidentified ones. The two directions are deterministic Weyl
    sequences (as in Stata, which must not touch the RNG state).
    """
    k = des.X.shape[1]
    j = np.arange(1, k + 1, dtype=float)
    flag = np.zeros(len(treat), dtype=bool)
    for alpha in (0.6180339887498949, 0.41421356237309515):
        v = np.mod(j * alpha, 1.0) - 0.5
        b, _ = pcg(des, des.m0v(v), tol=tol, maxiter=maxiter)
        xv = des.X @ v
        xn = des.X @ (v - b)
        scale = np.max(np.abs(xv)) + 1.0
        flag |= (treat == 1) & (np.abs(xn) > 1e-7 * scale)
    return flag


def first_stage(y: np.ndarray, fes: list[np.ndarray], treat: np.ndarray,
                keep: np.ndarray, covars: np.ndarray | None = None,
                tol: float = 1e-12, maxiter: int = 2000, screen_ident: bool = True,
                keep_singletons: bool = False, return_design: bool = False,
                w: np.ndarray | None = None):
    """Residual of y on every kept row (NaN elsewhere).

    keep: rows eligible (non-missing etc.). w: optional row weights (weighted
    least squares on the untreated rows; rows with w == 0 are left out).
    Returns (resid, info) where info holds the counts dropped by each screen
    and the solver's max residual.
    """
    keep = keep & np.isfinite(y)
    if w is not None:
        if np.any(keep & np.isfinite(w) & (w < 0)):
            raise ValueError("first stage: weights must be nonnegative")
        keep &= np.isfinite(w) & (w > 0)
    if covars is not None:
        keep &= np.all(np.isfinite(covars), axis=1)
    if not keep.any():
        raise ValueError("first stage: no observations")
    k1 = support_screen([f for f in fes], treat, keep)
    n_nosupp = int(keep.sum() - k1.sum())
    n_single = n_single_tr = 0
    if not keep_singletons:
        sing = peel_singletons(fes, treat, k1)
        n_single = int(sing.sum())
        if n_single:
            k2 = support_screen(fes, treat, k1 & ~sing)
            n_single_tr = int((k1 & ~sing).sum() - k2.sum())
            k1 = k2
            if not k1.any():
                raise ValueError("first stage: no observations left after dropping singletons")
    idx = np.flatnonzero(k1)
    fk = [f[idx] for f in fes]
    tk = treat[idx]
    ck = covars[idx] if covars is not None else None
    des = build_design(fk, tk, ck)

    n_unid = 0
    if screen_ident:
        bad = unidentified_rows(des, tk, tol=tol, maxiter=maxiter)
        n_unid = int(bad.sum())
        if n_unid:
            idx = idx[~bad]
            fk = [f[idx] for f in fes]
            tk = treat[idx]
            ck = covars[idx] if covars is not None else None
            des = build_design(fk, tk, ck)

    if w is not None:
        des = build_design(fk, tk, ck, w[idx])
    yk = y[idx]
    beta, relres = pcg(des, des.X.T @ (des.w0 * yk), tol=tol, maxiter=maxiter)
    u = np.full(len(y), np.nan)
    u[idx] = yk - des.X @ beta
    info = {"n_nosupp": n_nosupp, "n_unident": n_unid, "n_single": n_single,
            "n_single_tr": n_single_tr, "rmax": relres, "nkept": len(idx)}
    if return_design:
        # for the first-stage-corrected SEs (med2s_diag): the design on the
        # kept rows, their row indices, and the stage-1 residual on them
        info.update(design=des, idx=idx, u_k=yk - des.X @ beta, treat_k=tk,
                    w_k=None if w is None else w[idx])
    return u, info


def hdfe_scores(des: Design, X2: np.ndarray, u2: np.ndarray, first_u: np.ndarray,
                tol: float = 1e-12, maxiter: int = 2000, w: np.ndarray | None = None) -> np.ndarray:
    """Row-level Gardner/Butts first-stage-corrected scores (_med2s_hdfe_S).

    B solves (X0'W X0) B = X'W X2 column by column; Z = X B;
    S = X2 * (w u2) - Z * (w first_u), with first_u the stage-1 residual on
    untreated rows (0 on treated rows); w = 1 unweighted (des must then be
    the matching weighted design). Cluster sums of S give the meat of the VCV.
    """
    if w is None:
        C = np.asarray(des.X.T @ X2)
    else:
        C = np.asarray(des.X.T @ (X2 * w[:, None]))
    B = np.column_stack([pcg(des, C[:, j], tol=tol, maxiter=maxiter)[0] for j in range(C.shape[1])])
    Z = des.X @ B
    if w is None:
        return X2 * u2[:, None] - Z * first_u[:, None]
    return X2 * (w * u2)[:, None] - Z * (w * first_u)[:, None]
