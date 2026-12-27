"""Two-or-more-mediator panels for the multi-mediator prototype (tests and simulations).

r5, 2026-12-27, branch multimed. r5: a treatment-created confounder for MM7 (conf_lam, conf_mu);
off by default, and then every draw is unchanged. r4: simulate() takes M2-only problems for MM6 (trend2, antic2,
gdelta2, gtau, kappa); with all of them 0 every draw is unchanged from r3, and the truths are
then the same. r3: simulate_clustered (adoption by cluster, cluster x period
shocks, exact treated count); simulate() unchanged. r2: rho = 1 allowed (exactly proportional draws); draws for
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
             never=0.3, cohorts=(5, 14), seed=1, trend2=0.0, antic2=0.0, gdelta2=0.0, gtau=0.0,
             kappa=0.0, conf_lam=None, conf_mu=0.0):
    """M2-only problems (MM6), all off by default:
    trend2   unit-specific linear trend in M2, slope sd trend2 (Y does not respond to it)
    antic2   M2's shift starts one period early at antic2 * delta_2 (and Y responds via b2)
    gdelta2  M2's shift grows by gdelta2 per period of event time after adoption
    gtau     the direct effect grows by gtau per period of event time (joint growth with gdelta2)
    kappa    N2 += kappa * eta_1 on treated rows: M1's induced shift correlated with M2's
             ordinary variation (breaks assumption (i), section 1.3)
    conf_lam, conf_mu  a confounder W ~ N(0, 1) created by treatment (treated rows only):
             M_k += conf_lam[k] W (part of M, so it transmits through b: med2s_sens's pi = 0
             regime) and Y += conf_mu W directly. True kappa_k = conf_lam[k] * conf_mu
             (returned as truth["kappa"]).
    Truths are then computed over treated rows: a_k = mean induced shift, NDE = mean direct
    effect, NIE = a'b."""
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
    ev = np.where(np.isfinite(first[unit - 1]), time - first[unit - 1], -np.inf)
    if K > 1 and gdelta2:
        S[:, 1] += gdelta2 * np.where(D == 1, ev, 0.0)
    if K > 1 and antic2:
        S[:, 1] += (ev == -1) * antic2 * delta[1]
    if K > 1 and h:
        S[:, 1] += h * S[:, 0]
    N = _corr_normal(rng, n, [sd_n] * K, rho_n)
    if K > 1 and kappa:
        N[:, 1] += D * kappa * eta[:, 0]
    out = dict(unit=unit, time=time, D=D)
    for k in range(K):
        M = rng.normal(0, 1, units)[unit - 1] + rng.normal(0, 1, periods)[time - 1] + S[:, k] + N[:, k]
        out[f"M{k + 1}"] = M
    direct = D * (tau + gtau * np.where(D == 1, ev, 0.0))
    out["Y"] = (rng.normal(0, 1, units)[unit - 1] + rng.normal(0, 1, periods)[time - 1] + direct
                + S @ b + N @ beta + rng.normal(0, sd_e, n))
    if K > 1 and trend2:
        out["M2"] = out["M2"] + rng.normal(0, trend2, units)[unit - 1] * (time - (periods + 1) / 2)
    kap = np.zeros(K)
    if conf_lam is not None and (np.any(np.asarray(conf_lam) != 0) or conf_mu):
        lam = np.asarray(conf_lam, float)
        W = rng.normal(0, 1, n) * D
        for k in range(K):
            out[f"M{k + 1}"] = out[f"M{k + 1}"] + lam[k] * W
        out["Y"] = out["Y"] + (lam @ b) * W + conf_mu * W
        kap = lam * conf_mu
    a = delta.copy()
    if K > 1 and h:
        a[1] += h * delta[0]
    nde = tau
    if K > 1 and (gdelta2 or gtau):
        mev = float(ev[D == 1].mean())        # mean event time over treated rows
        a[1] += gdelta2 * mev
        nde = tau + gtau * mev
    truth = dict(b=b, a=a, nie_k=a * b, nie=float(a @ b), nde=nde, kappa=kap)
    return pd.DataFrame(out), truth


def simulate_clustered(clusters=50, per_cluster=10, sizes="equal", periods=16, b=(0.8, 0.5),
                       beta=(0.2, -0.3), delta=(1.0, 0.6), sd_eta=None, rho_eta=0.5, sd_n=1.0,
                       rho_n=0.5, tau=0.5, sd_e=1.0, sd_cl=0.5, never=0.3, n_treated=None,
                       cohorts=(5, 14), seed=1):
    """As simulate(), with units nested in clusters (design note section 6.2, MM4).

    Adoption is drawn per cluster (cohort in `cohorts`, never-treated with probability
    `never`, or exactly `n_treated` treated clusters). Cluster x period shocks, sd `sd_cl`,
    independent across Y and every mediator, hit every unit of the cluster. sizes "equal":
    per_cluster units each; "skewed": sizes proportional to 1/rank (Zipf), at least 1, total
    about clusters * per_cluster. Column `cl` is the cluster.
    """
    rng = np.random.default_rng(seed)
    K = len(b)
    b, beta, delta = (np.asarray(v, float) for v in (b, beta, delta))
    sd_eta = (1.0,) * K if sd_eta is None else sd_eta
    if sizes == "equal":
        size = np.full(clusters, per_cluster)
    else:
        z = 1.0 / np.arange(1, clusters + 1)
        size = np.maximum(1, np.round(z / z.sum() * clusters * per_cluster)).astype(int)
        rng.shuffle(size)
    cl_of_unit = np.repeat(np.arange(clusters), size)
    units = len(cl_of_unit)
    first_cl = rng.integers(cohorts[0], cohorts[1] + 1, clusters).astype(float)
    if n_treated is None:
        first_cl[rng.random(clusters) < never] = np.inf
    else:
        first_cl[rng.permutation(clusters)[n_treated:]] = np.inf
    unit = np.repeat(np.arange(1, units + 1), periods)
    time = np.tile(np.arange(1, periods + 1), units)
    cl = cl_of_unit[unit - 1]
    n = len(unit)
    D = (time >= first_cl[cl]).astype(int)
    eta = _corr_normal(rng, n, sd_eta, rho_eta)
    S = D[:, None] * (delta[None, :] + eta)
    N = _corr_normal(rng, n, [sd_n] * K, rho_n)
    out = dict(unit=unit, time=time, cl=cl + 1, D=D)
    for k in range(K):
        shock = rng.normal(0, sd_cl, (clusters, periods))[cl, time - 1]
        out[f"M{k + 1}"] = (rng.normal(0, 1, units)[unit - 1] + rng.normal(0, 1, periods)[time - 1]
                            + S[:, k] + N[:, k] + shock)
    shock = rng.normal(0, sd_cl, (clusters, periods))[cl, time - 1]
    out["Y"] = (rng.normal(0, 1, units)[unit - 1] + rng.normal(0, 1, periods)[time - 1] + D * tau
                + S @ b + N @ beta + shock + rng.normal(0, sd_e, n))
    truth = dict(b=b, a=delta.copy(), nie_k=delta * b, nie=float(delta @ b), nde=tau,
                 total=tau + float(delta @ b))
    return pd.DataFrame(out), truth
