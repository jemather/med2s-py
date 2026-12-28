"""MM3: one mediator causes the other (M1 -> M2), point cells (design note section 6.2).

r1, 2026-12-27, chat 1802f1b7, from mm1.py r1. Not part of any repo. S_2 += h S_1 (h > 0),
b = (0.8, 0.5), beta = (0.2, -0.3), delta = (1, 0.6), sd_eta = (1, 1), sd_n = 1, tau = 0.5.
Cells: h {.5, 1} x rho_eta {0, .5} x rho_n .5 x units {200, 1000, 3000}, 1000 panels each.
Truths: a2 = .6 + h (total effect on M2), NIE1 = .8, NIE2 = .5 a2, NIE = .8 + .5 a2.
Per panel: med2s_multi (adjusted joint + unadjusted joint) and med2s() run separately on
M1 and on M2 (what a user gets today), all clustered by unit, defaults otherwise.

  /srv/med2s/python/.venv/bin/python mm3.py --out DIR [--panels 1000] [--procs 16] [--cells all]
Writes DIR/mm3_panels.csv (one row per panel) and DIR/mm3_summary.csv.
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
from med2s import med2s  # noqa: E402
from med2s.multi import med2s_multi  # noqa: E402
from multi_dgp import simulate  # noqa: E402

B, BETA, DELTA = (0.8, 0.5), (0.2, -0.3), (1.0, 0.6)
CELLS = [dict(h=h, rho_eta=re, rho_n=0.5, units=u) for h, re, u in
         itertools.product((0.5, 1.0), (0.0, 0.5), (200, 1000, 3000))]
FE = ["unit", "time"]


def one(args):
    ci, cell, rep = args
    seed = 5_000_000 * (ci + 1) + rep
    df, truth = simulate(units=cell["units"], b=B, beta=BETA, delta=DELTA, rho_eta=cell["rho_eta"],
                         rho_n=cell["rho_n"], h=cell["h"], seed=seed)
    row = dict(cell=ci, rep=rep, seed=seed, **cell)
    try:
        r = med2s_multi(df, "Y", ["M1", "M2"], FE, "D", cluster="unit")
        for k in range(2):
            row[f"j_b{k+1}"] = r.v["b"][k]
            row[f"j_nie{k+1}"] = r.v["nie"][k]
            row[f"j_low{k+1}"] = r.v["lowsignal"][k]
            row[f"j_t{k+1}"] = r.v["sig_t"][k]
            row[f"u_b{k+1}"] = r.v["b_unadj"][k]
            row[f"u_nie{k+1}"] = r.v["nie_unadj"][k]
        row.update(j_nie=r.r["nie"], j_nde=r.r["nde"], j_low=r.r["lowsignal"], j_tlam=r.r["sig_lam_t"],
                   j_pd=r.r["pd"], u_nie=r.r["nie_unadj"], u_nde=r.r["nde_unadj"])
    except Exception as e:  # recorded, never silent
        row["j_err"] = repr(e)[:200]
    for k, m in enumerate(("M1", "M2")):
        try:
            s = med2s(df, "Y", m, FE, "D", cluster="unit").r
            row[f"s_b{k+1}"], row[f"s_nie{k+1}"], row[f"s_low{k+1}"] = s["b_dev"], s["dev_nie"], s["lowsignal"]
        except Exception as e:
            row[f"s_err{k+1}"] = repr(e)[:200]
    row["s_nie"] = row.get("s_nie1", np.nan) + row.get("s_nie2", np.nan)
    return row


def summarize(P):
    out = []
    for (h, re, rn, u), g in P.groupby(["h", "rho_eta", "rho_n", "units"]):
        a2 = DELTA[1] + h * DELTA[0]
        truths = dict(b1=B[0], b2=B[1], nie1=DELTA[0] * B[0], nie2=a2 * B[1])
        truths["nie"] = truths["nie1"] + truths["nie2"]
        for est in ("j", "u", "s"):
            for q, tv in truths.items():
                col = f"{est}_{q}"
                if col not in g:
                    continue
                xs = g[col].to_numpy(float)
                xs = xs[np.isfinite(xs)]
                out.append(dict(h=h, rho_eta=re, rho_n=rn, units=u, est=est, q=q, truth=tv, panels=len(g),
                                defined=len(xs), mean=xs.mean() if len(xs) else np.nan,
                                median=np.median(xs) if len(xs) else np.nan,
                                rel_bias_median=(np.median(xs) - tv) / tv if len(xs) else np.nan,
                                rmse=np.sqrt(np.mean((xs - tv) ** 2)) if len(xs) else np.nan,
                                mc_se_mean=xs.std(ddof=1) / np.sqrt(len(xs)) if len(xs) > 1 else np.nan))
        f = dict(h=h, rho_eta=re, rho_n=rn, units=u, est="flags", q="rates", panels=len(g))
        for c in ("j_low", "j_low1", "j_low2", "s_low1", "s_low2", "j_pd"):
            f[c] = g[c].mean() if c in g else np.nan
        f["errors"] = int(sum(g[c].notna().sum() for c in g if "err" in c))
        out.append(f)
    return pd.DataFrame(out)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--panels", type=int, default=1000)
    a.add_argument("--procs", type=int, default=16)
    a.add_argument("--cells", default="all")
    a = a.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cells = range(len(CELLS)) if a.cells == "all" else [int(c) for c in a.cells.split(",")]
    jobs = [(ci, CELLS[ci], rep) for ci in cells for rep in range(a.panels)]
    t0 = time.time()
    with ProcessPoolExecutor(a.procs) as ex:
        rows = list(ex.map(one, jobs, chunksize=4))
    P = pd.DataFrame(rows)
    P.to_csv(out / "mm3_panels.csv", index=False)
    S = summarize(P)
    S.to_csv(out / "mm3_summary.csv", index=False)
    print(f"MM3: {len(P)} panels in {time.time() - t0:.0f}s, errors "
          f"{int(sum(P[c].notna().sum() for c in P if 'err' in c))}")


if __name__ == "__main__":
    main()
