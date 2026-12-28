"""MM4: few clusters, bootstrap coverage (design note section 6.2).

r1, 2026-12-27, chat 1802f1b7. Not part of any repo. multi_dgp r3 simulate_clustered:
adoption by cluster, cluster x period shocks sd .5 in Y and every mediator, rho_eta .5,
rho_n .5, tau .5. Clustered by the assignment cluster; B = 1000; 95% percentile intervals.
Cells:
  0-3  K = 2, 16 periods, equal clusters of 10 units: G = 20, 34, 50, 136
  4    K = 2, 16 periods, G = 50 skewed (Zipf sizes, about 500 units)
  5    e-cig shape: K = 2, 50 units = clusters, exactly 18 treated, 28 periods, cohorts 8-24
  6    e-cig shape, K = 3: b (.8, .5, .3), beta (.2, -.3, .1), a (1, .6, .5)
Resumable: appends to OUT/mm4_cell<k>.csv per panel; a rerun skips finished panels.

  python3 mm4.py --out OUT [--procs 16] [--panels 1000] [--reps 1000] [--cells 0,1,...]
"""
import argparse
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
from multi_dgp import simulate_clustered  # noqa: E402

K2 = dict(b=(0.8, 0.5), beta=(0.2, -0.3), delta=(1.0, 0.6))
K3 = dict(b=(0.8, 0.5, 0.3), beta=(0.2, -0.3, 0.1), delta=(1.0, 0.6, 0.5))
ECIG = dict(clusters=50, per_cluster=1, periods=28, n_treated=18, cohorts=(8, 24))
CELLS = [dict(name=f"G{g}", clusters=g, per_cluster=10, **K2) for g in (20, 34, 50, 136)]
CELLS.append(dict(name="G50skew", clusters=50, per_cluster=10, sizes="skewed", **K2))
CELLS.append(dict(name="ecigK2", **ECIG, **K2))
CELLS.append(dict(name="ecigK3", **ECIG, **K3))


def one(args):
    ci, c, rep, reps = args
    seed = 6_000_000 * (ci + 1) + rep
    t0 = time.time()
    kw = {k: v for k, v in c.items() if k != "name"}
    df, tr = simulate_clustered(seed=seed, **kw)
    K = len(c["b"])
    meds = [f"M{k + 1}" for k in range(K)]
    truth = dict(total=tr["total"], nie=tr["nie"], nde=tr["nde"])
    for k in range(K):
        truth.update({f"a{k+1}": tr["a"][k], f"b{k+1}": tr["b"][k], f"nie{k+1}": tr["nie_k"][k]})
    row = dict(cell=ci, name=c["name"], rep=rep, seed=seed, err="", G=df["cl"].nunique(),
               G_treated=int(df.loc[df.D == 1, "cl"].nunique()), units=df["unit"].nunique())
    try:
        out = med2s_multi_ci(df, "Y", meds, ["unit", "time"], "D", cluster="cl", reps=reps, seed=seed + 17)
        p = out["point"]
        row.update(low=p.r["lowsignal"], tlam=p.r["sig_lam_t"], pd=p.r["pd"], undefined=out["undefined"],
                   boot_errors=int(out["draws"]["error"].notna().sum()) if "error" in out["draws"] else 0)
        for k in range(K):
            row[f"low{k+1}"] = p.v["lowsignal"][k]
        for _, r in out["ci"].iterrows():
            s = r["stat"]
            row[f"{s}_est"], row[f"{s}_lo"], row[f"{s}_hi"] = r["estimate"], r["lo"], r["hi"]
            row[f"{s}_cov"] = float(r["lo"] <= truth[s] <= r["hi"]) if np.isfinite(r["lo"]) else np.nan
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
        f = out / f"mm4_cell{ci}.csv"
        done = set(pd.read_csv(f)["rep"]) if f.exists() else set()
        jobs += [(ci, CELLS[ci], rep, a.reps) for rep in range(a.panels) if rep not in done]
    jobs.sort(key=lambda j: -j[1]["clusters"] * j[1]["per_cluster"])
    print(f"MM4: {len(jobs)} panels to run on {a.procs} processes, B = {a.reps}", flush=True)
    t0 = time.time()
    n = nerr = 0
    with ProcessPoolExecutor(a.procs) as ex:
        for fu in as_completed([ex.submit(one, j) for j in jobs]):
            row = fu.result()
            nerr += bool(row["err"])
            f = out / f"mm4_cell{row['cell']}.csv"
            pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
            n += 1
            if n % 25 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"  {n}/{len(jobs)} panels, {el / 60:.1f} min, about "
                      f"{el / n * (len(jobs) - n) / 60:.0f} min left, errors {nerr}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
