"""MM6: a problem in one mediator (M2) -- does it leak into the other's b, and do the
single-mediator diagnostics, run per mediator, catch it? (design note section 6.2)

r1, 2026-12-27, chat 1802f1b7. Not part of any repo. multi_dgp r4 simulate(): b (.8, .5),
beta (.2, -.3), delta (1, .6), rho_eta .5, rho_n .5, tau .5, 16 periods, defaults otherwise.
Problems, M2 only (magnitudes from the scalar program):
  clean
  trend    unit-specific trend in M2, slope sd .25 (M4 trendm .25)
  antic    M2's full shift one period early (M3); estimated with anticipation(0)
  growth   M2's shift grows .10 per event period and the direct effect .15 (M7b joint growth)
  kappa    N2 += .5 eta_1 on treated rows (assumption (i) broken)
Units {200, 1000}; 1,000 panels per cell. Per panel: med2s_multi (clustered by unit) and
med2s_diag(tests anticipation trend) on M1 and on M2 separately (what a user can run today).
Truths per panel from the generator.

  python mm6.py --out OUT [--procs 8] [--panels 1000]
Run from /srv/med2s/python-multimed (or with PYTHONPATH pointing at its src).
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

from med2s import med2s_diag  # noqa: E402
from med2s.multi import med2s_multi  # noqa: E402
from multi_dgp import simulate  # noqa: E402

PROBLEMS = dict(clean={}, trend=dict(trend2=0.25), antic=dict(antic2=1.0),
                growth=dict(gdelta2=0.10, gtau=0.15), kappa=dict(kappa=0.5))
CELLS = [dict(problem=p, units=u) for p in PROBLEMS for u in (200, 1000)]
DIAG = ("ant_flag", "trend_flag", "growth_flag", "trend_m_p", "growth_a_p", "growth_nde_p")


def one(args):
    ci, c, rep = args
    seed = 7_000_000 * (ci + 1) + rep
    df, t = simulate(units=c["units"], rho_eta=0.5, rho_n=0.5, seed=seed, **PROBLEMS[c["problem"]])
    row = dict(cell=ci, rep=rep, seed=seed, err="", **c, t_nie=t["nie"], t_nde=t["nde"],
               t_b1=t["b"][0], t_b2=t["b"][1], t_nie1=t["nie_k"][0], t_nie2=t["nie_k"][1])
    try:
        r = med2s_multi(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="unit")
        row.update(nie=r.r["nie"], nde=r.r["nde"], low=r.r["lowsignal"], b1=r.v["b"][0], b2=r.v["b"][1],
                   nie1=r.v["nie"][0], nie2=r.v["nie"][1], low1=r.v["lowsignal"][0], low2=r.v["lowsignal"][1])
        for m in ("M1", "M2"):
            d = med2s_diag(df, "Y", m, ["unit", "time"], "D", cluster="unit", tests=("anticipation", "trend")).r
            for k in DIAG:
                row[f"{m}_{k}"] = d.get(k, np.nan)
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
    P.to_csv(out / "mm6_panels.csv", index=False)
    print(f"MM6: {len(P)} panels in {time.time() - t0:.0f}s, errors {int((P['err'] != '').sum())}", flush=True)


if __name__ == "__main__":
    main()
