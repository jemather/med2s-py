"""MM2: identification and the signal flags near singularity (design note section 6.2).

r1, 2026-12-16, chat 1802f1b7. Not part of any repo. b = (.8, .5), beta = (.2, -.3),
delta = (1, .6), sd_n 1, tau .5 (as MM1), adjusted joint estimator only, clustered by unit.
Blocks (1,000 panels per cell):
  A  per-mediator identification: sd_eta2 {0, .25, .5} (sd_eta1 1), rho_eta 0,
     rho_n {0, .5}, units {50, 200, 1000}. sd_eta2 = 0: b2 (and the NIE) not identified.
  B  near-collinear shifts: rho_eta {.9, .95, .99}, rho_n {0, .5, .9}, units {200, 1000, 3000}.
  C  exactly proportional shifts (S2 = .6 S1, incl. the mean): only b1 + .6 b2 = 1.1 and the
     NIE (1.1) are identified. rho_n {0, .5}, units {200, 1000, 3000}.
  D  the MM1 rho_n puzzle: rho_eta {0, .5, .8} x rho_n .8, units {50, 200} (MM1 has rho_n 0, .5).
Population moments of the induced shifts: Sigma_S = cov(eta), so lambda_min and the Schur
complements s_k are known per cell (columns true_lam, true_s1, true_s2).

  /srv/med2s/python/.venv/bin/python mm2.py --out DIR [--panels 1000] [--procs 16]
"""
import argparse
import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/srv/med2s/python/src")
sys.path.insert(0, "/srv/med2s/python/tests")
from med2s.multi import med2s_multi  # noqa: E402
from multi_dgp import simulate  # noqa: E402

B, BETA, DELTA = (0.8, 0.5), (0.2, -0.3), (1.0, 0.6)
CELLS = []
for s2, rn, u in itertools.product((0.0, 0.25, 0.5), (0.0, 0.5), (50, 200, 1000)):
    CELLS.append(dict(block="A", sd_eta2=s2, rho_eta=0.0, rho_n=rn, units=u))
for re, rn, u in itertools.product((0.9, 0.95, 0.99), (0.0, 0.5, 0.9), (200, 1000, 3000)):
    CELLS.append(dict(block="B", sd_eta2=1.0, rho_eta=re, rho_n=rn, units=u))
for rn, u in itertools.product((0.0, 0.5), (200, 1000, 3000)):
    CELLS.append(dict(block="C", sd_eta2=0.6, rho_eta=1.0, rho_n=rn, units=u))
for re, u in itertools.product((0.0, 0.5, 0.8), (50, 200)):
    CELLS.append(dict(block="D", sd_eta2=1.0, rho_eta=re, rho_n=0.8, units=u))


def truths(c):
    s1, s2, r = 1.0, c["sd_eta2"], c["rho_eta"]
    S = np.array([[s1 * s1, r * s1 * s2], [r * s1 * s2, s2 * s2]])
    lam = float(np.linalg.eigvalsh(S)[0])
    det = float(np.linalg.det(S))
    return dict(true_lam=lam, true_s1=det / S[1, 1] if S[1, 1] > 0 else 0.0,
                true_s2=det / S[0, 0] if S[0, 0] > 0 else 0.0)


def one(args):
    ci, c, rep = args
    seed = 2_000_000 * (ci + 1) + rep
    delta = DELTA if c["block"] != "C" else (1.0, 0.6)
    df, _ = simulate(units=c["units"], b=B, beta=BETA, delta=delta, sd_eta=(1.0, c["sd_eta2"]),
                     rho_eta=c["rho_eta"], rho_n=c["rho_n"], seed=seed)
    row = dict(cell=ci, rep=rep, seed=seed, **c)
    try:
        r = med2s_multi(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="unit")
        for k in range(2):
            row[f"b{k+1}"] = r.v["b"][k]
            row[f"a{k+1}"] = r.v["a"][k]
            row[f"low{k+1}"] = r.v["lowsignal"][k]
            row[f"s{k+1}"] = r.v["sig_s"][k]
            row[f"s{k+1}_se"] = r.v["sig_se"][k]
            row[f"t{k+1}"] = r.v["sig_t"][k]
        row.update(nie=r.r["nie"], nde=r.r["nde"], low=r.r["lowsignal"], lam=r.r["sig_lam"],
                   lam_se=r.r["sig_lam_se"], tlam=r.r["sig_lam_t"], pd=r.r["pd"])
    except Exception as e:
        row["err"] = repr(e)[:200]
    return row


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--panels", type=int, default=1000)
    a.add_argument("--procs", type=int, default=16)
    a = a.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(ci, c, rep) for ci, c in enumerate(CELLS) for rep in range(a.panels)]
    t0 = time.time()
    with ProcessPoolExecutor(a.procs) as ex:
        rows = list(ex.map(one, jobs, chunksize=4))
    P = pd.DataFrame(rows)
    T = pd.DataFrame([dict(cell=ci, **truths(c)) for ci, c in enumerate(CELLS)])
    P = P.merge(T, on="cell")
    P.to_csv(out / "mm2_panels.csv", index=False)
    nerr = int(P["err"].notna().sum()) if "err" in P else 0
    print(f"MM2: {len(P)} panels, {len(CELLS)} cells, in {time.time() - t0:.0f}s, errors {nerr}")


if __name__ == "__main__":
    main()
