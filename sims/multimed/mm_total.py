"""Total-effect coverage of the shipped single-mediator med2s_ci on the MMcov DGP.

r3, 2026-12-27, chat 1802f1b7. r3: every row has an err column (r2 let an error row shift the
CSV columns). r2: portable (runs from the bundle) and resumable (appends each
panel to OUT/total_panels.csv; a rerun skips finished panels). r1 on valiant wrote only at the end.
 Not part of any repo. Question (design note section 11,
reading 2): MMcov's total covered .922 at 50 units. Is that the shipped bootstrap?
Cell units 50 uses MMcov cell 6's seeds, so the panels are identical (the point total must
match MMcov's to rounding); cell units 25 is new. med2s_ci, mediator M1, clustered by unit,
B = 1000, adjust none (the total does not depend on the b-path adjustment).

  python3 mm_total.py --out DIR [--procs 8]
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
import pandas as pd  # noqa: E402

from med2s import med2s_ci  # noqa: E402
from multi_dgp import simulate  # noqa: E402

CELLS = [dict(units=50, seedbase=3_000_000 * 7), dict(units=25, seedbase=4_000_000)]
TOTAL = 1.6


def one(args):
    ci, c, rep = args
    seed = c["seedbase"] + rep
    df, _ = simulate(units=c["units"], b=(0.8, 0.5), beta=(0.2, -0.3), delta=(1.0, 0.6), tau=0.5,
                     rho_eta=0.5, rho_n=0.5, seed=seed)
    row = dict(cell=ci, units=c["units"], rep=rep, seed=seed, err="")
    try:
        r = med2s_ci(df, "Y", "M1", ["unit", "time"], "D", cluster="unit", reps=1000, seed=seed + 17,
                     adjust="none")
        t = r.table.loc["total"]
        row.update(total=t["estimate"], lo=t["lo"], hi=t["hi"], bse=t["bse"], nvalid=t["nvalid"],
                   cov=float(t["lo"] <= TOTAL <= t["hi"]), ntreat_units=int(df.loc[df.D == 1, "unit"].nunique()))
    except Exception as e:
        row["err"] = repr(e)[:300]
    return row


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--procs", type=int, default=8)
    a.add_argument("--panels", type=int, default=1000)
    a = a.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "total_panels.csv"
    done = set(zip(*[pd.read_csv(f)[c] for c in ("cell", "rep")])) if f.exists() else set()
    jobs = [(ci, c, rep) for ci, c in enumerate(CELLS) for rep in range(a.panels) if (ci, rep) not in done]
    print(f"mm_total: {len(jobs)} panels to run on {a.procs} processes", flush=True)
    t0 = time.time()
    n = nerr = 0
    with ProcessPoolExecutor(a.procs) as ex:
        for fu in as_completed([ex.submit(one, j) for j in jobs]):
            row = fu.result()
            nerr += bool(row["err"])
            pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
            n += 1
            if n % 50 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"  {n}/{len(jobs)} panels, {el / 60:.1f} min, about "
                      f"{el / n * (len(jobs) - n) / 60:.0f} min left, errors {nerr}", flush=True)
    print("done", flush=True)

if __name__ == "__main__":
    main()
