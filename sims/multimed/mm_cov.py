"""MMcov: bootstrap coverage for the multi-mediator prototype (design note section 6.2).

r2, 2026-12-27, chat 1802f1b7 (r1 2026-12-18). r2: every row has an err column, so an
error row cannot shift the CSV columns. Not part of any repo. Same DGP as MM1 (b = (.8, .5),
beta = (.2, -.3), a = (1, .6), tau = .5, so total 1.6, NIE 1.1, NDE .5), rho_n .5.
Cells: rho_eta {0, .5, .8} x units {200, 1000}, plus rho_eta .5 x 50 units.
Per panel: med2s_multi_ci, clustered by unit, B = 1000, 95% percentile intervals.

Resumable: each cell appends to OUT/cov_cell<k>.csv as panels finish; a rerun skips the
panels already there. Progress goes to stdout.

  python3 mm_cov.py --out OUT [--procs 16] [--panels 1000] [--reps 1000] [--cells 0,1,...]
Needs numpy, pandas and scipy, and the bundle's med2s/ package and multi_dgp.py next to
this file (or /srv/med2s/python on valiant).
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "src", Path("/srv/med2s/python/src"), Path("/srv/med2s/python/tests")):
    if p.exists():
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from med2s.multi import med2s_multi_ci  # noqa: E402
from multi_dgp import simulate  # noqa: E402

B, BETA, DELTA, TAU = (0.8, 0.5), (0.2, -0.3), (1.0, 0.6), 0.5
TRUTH = dict(total=TAU + 1.1, nie=1.1, nde=TAU, a1=1.0, a2=0.6, b1=0.8, b2=0.5, nie1=0.8, nie2=0.3)
CELLS = [dict(rho_eta=re, rho_n=0.5, units=u) for re in (0.0, 0.5, 0.8) for u in (200, 1000)]
CELLS.append(dict(rho_eta=0.5, rho_n=0.5, units=50))


def one(args):
    ci, c, rep, reps = args
    seed = 3_000_000 * (ci + 1) + rep
    t0 = time.time()
    df, _ = simulate(units=c["units"], b=B, beta=BETA, delta=DELTA, tau=TAU, rho_eta=c["rho_eta"],
                     rho_n=c["rho_n"], seed=seed)
    row = dict(cell=ci, rep=rep, seed=seed, **c, err="")
    try:
        out = med2s_multi_ci(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="unit",
                             reps=reps, seed=seed + 17)
        p = out["point"]
        row.update(low=p.r["lowsignal"], low1=p.v["lowsignal"][0], low2=p.v["lowsignal"][1],
                   tlam=p.r["sig_lam_t"], pd=p.r["pd"], undefined=out["undefined"],
                   boot_errors=int(out["draws"]["error"].notna().sum()) if "error" in out["draws"] else 0)
        for _, r in out["ci"].iterrows():
            s = r["stat"]
            row[f"{s}_est"], row[f"{s}_lo"], row[f"{s}_hi"], row[f"{s}_n"] = r["estimate"], r["lo"], r["hi"], r["reps"]
            row[f"{s}_cov"] = float(r["lo"] <= TRUTH[s] <= r["hi"]) if np.isfinite(r["lo"]) else np.nan
    except Exception as e:  # recorded, never silent
        row["err"] = repr(e)[:300]
    row["secs"] = round(time.time() - t0, 1)
    return row


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--procs", type=int, default=16)
    a.add_argument("--panels", type=int, default=1000)
    a.add_argument("--reps", type=int, default=1000)
    a.add_argument("--cells", default="all")
    a = a.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cells = range(len(CELLS)) if a.cells == "all" else [int(c) for c in a.cells.split(",")]
    jobs = []
    for ci in cells:
        f = out / f"cov_cell{ci}.csv"
        done = set(pd.read_csv(f)["rep"]) if f.exists() else set()
        jobs += [(ci, CELLS[ci], rep, a.reps) for rep in range(a.panels) if rep not in done]
    # big panels first so the tail of the run is short
    jobs.sort(key=lambda j: -j[1]["units"])
    print(f"MMcov: {len(jobs)} panels to run on {a.procs} processes, B = {a.reps}", flush=True)
    t0 = time.time()
    n = 0
    with ProcessPoolExecutor(a.procs) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for fu in as_completed(futs):
            row = fu.result()
            f = out / f"cov_cell{row['cell']}.csv"
            pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
            n += 1
            if n % 25 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"  {n}/{len(jobs)} panels, {el / 60:.1f} min, about "
                      f"{el / n * (len(jobs) - n) / 60:.0f} min left", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
