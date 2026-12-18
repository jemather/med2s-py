"""Two-or-more-mediator panels for the multi-mediator prototype (tests and simulations).

r2, 2026-12-16, branch multimed. r2: rho = 1 allowed (exactly proportional draws); draws for
rho < 1 unchanged from r1. Design: /srv/med2s/notes/multimediator_design.md section 6.1.

    M_k = alpha_ik + gamma_tk + S_k + N_k
    S_k = D (delta_k + eta_kit), eta row-level, sd sd_eta[k], corr rho_eta; with h, S_2 += h S_1
    N_k = ordinary variation, sd sd_n, corr rho_n, in every period
    Y   = alpha_i + gamma_t + D tau + sum_k b_k S_k + sum_k beta_k N_k + e

Truths: b, a_k = E[S_k | D=1] (a total effect), NIE = a'b, NDE = tau.
"""
import numpy as np
import pandas as pd


def _corr_normal(rng, n, sds, rho):
    K = len(sds)
    C = np.full((K, K), rho) + (1 - rho) * np.eye(K)
    if rho >= 1:                                   # one shared draw, scaled per column
        return np.repeat(rng.standard_normal((n, 1)), K, axis=1) * np.asarray(sds, float)
    L = np.linalg.cholesky(C)
    return (rng.standard_normal((n, K)) @ L.T) * np.asarray(sds, float)


def simulate(units=200, periods=16, b=(0.8, 0.5), beta=(0.2, -0.3), delta=(1.0, 0.6),
             sd_eta=(1.0, 1.0), rho_eta=0.0, sd_n=1.0, rho_n=0.0, h=0.0, tau=0.5, sd_e=1.0,
             never=0.3, cohorts=(5, 14), seed=1):
    rng = np.random.default_rng(seed)
    K = len(b)
    b, beta, delta = (np.asarray(v, float) for v in (b, beta, delta))
    first = rng.integers(cohorts[0], cohorts[1] + 1, units).astype(float)
    first[rng.random(units) < never] = np.inf
    unit = np.repeat(np.arange(1, units + 1), periods)
    time = np.tile(np.arange(1, periods + 1), units)
    n = len(unit)
    D = (time >= first[unit - 1]).astype(int)
    eta = _corr_normal(rng, n, sd_eta, rho_eta)
    S = D[:, None] * (delta[None, :] + eta)
    if K > 1 and h:
        S[:, 1] += h * S[:, 0]
    N = _corr_normal(rng, n, [sd_n] * K, rho_n)
    out = dict(unit=unit, time=time, D=D)
    for k in range(K):
        M = rng.normal(0, 1, units)[unit - 1] + rng.normal(0, 1, periods)[time - 1] + S[:, k] + N[:, k]
        out[f"M{k + 1}"] = M
    out["Y"] = (rng.normal(0, 1, units)[unit - 1] + rng.normal(0, 1, periods)[time - 1] + D * tau
                + S @ b + N @ beta + rng.normal(0, sd_e, n))
    a = delta.copy()
    if K > 1 and h:
        a[1] += h * delta[0]
    truth = dict(b=b, a=a, nie_k=a * b, nie=float(a @ b), nde=tau)
    return pd.DataFrame(out), truth
