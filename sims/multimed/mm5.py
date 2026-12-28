"""MM5: three mediators, point cells (design note section 6.2).

r1, 2026-12-27, chat 1802f1b7. Not part of any repo. multi_dgp r4 simulate(), K = 3:
b (.8, .5, .3), beta (.2, -.3, .1), delta (1, .6, .5) (NIE 1.25), sd_n 1, rho_n .5, tau .5.
Cells: rho_eta {0, .5, .8} x units {200, 1000}, sd_eta (1, 1, 1); plus a per-mediator null,
sd_eta (1, 1, 0) at rho_eta .5, units {200, 1000} (b3, NIE3 and the NIE not identified).
Per panel: med2s_multi, clustered by unit.

  python mm5.py --out OUT [--procs 8] [--panels 1000]
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for p in ("/srv/med2s/python-multimed/src", "/srv/med2s/python-multimed/tests"):
    sys.path.insert(0, p)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from med2s.multi import med2s_multi  # noqa: E402
from multi_dgp import simulate  # noqa: E402

K3 = dict(b=(0.8, 0.5, 0.3), beta=(0.2, -0.3, 0.1), delta=(1.0, 0.6, 0.5), rho_n=0.5)
CELLS = [dict(rho_eta=re, units=u, sd3=1.0) for re in (0.0, 0.5, 0.8) for u in (200, 1000)]
CELLS += [dict(rho_eta=0.5, units=u, sd3=0.0) for u in (200, 1000)]


def one(args):
    ci, c, rep = args
    seed = 8_000_000 * (ci + 1) + rep
    df, t = simulate(units=c["units"], rho_eta=c["rho_eta"], sd_eta=(1.0, 1.0, c["sd3"]), seed=seed, **K3)
    row = dict(cell=ci, rep=rep, seed=seed, err="", **c)
    try:
        r = med2s_multi(df, "Y", ["M1", "M2", "M3"], ["unit", "time"], "D", cluster="unit")
        row.update(nie=r.r["nie"], nde=r.r["nde"], low=r.r["lowsignal"], pd=r.r["pd"], tlam=r.r["sig_lam_t"])
        for k in range(3):
            row.update({f"b{k+1}": r.v["b"][k], f"nie{k+1}": r.v["nie"][k], f"low{k+1}": r.v["lowsignal"][k],
                        f"t{k+1}": r.v["sig_t"][k]})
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
    jobs = [(ci, c, rep) for ci, c in enumerate(CELLS) for rep in range(a.panels)]
    t0 = time.time()
    with ProcessPoolExecutor(a.procs) as ex:
        rows = list(ex.map(one, jobs, chunksize=4))
    P = pd.DataFrame(rows)
    P.to_csv(out / "mm5_panels.csv", index=False)
    print(f"MM5: {len(P)} panels in {time.time() - t0:.0f}s, errors {int((P['err'] != '').sum())}", flush=True)


if __name__ == "__main__":
    main()
