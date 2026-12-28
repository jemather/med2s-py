"""MM7: validation of med2s_multi_sens (design note section 18.1).

r1, 2026-12-27, chat 1802f1b7. Not part of any repo. multi_dgp r5: a confounder W created by
treatment on treated rows, M_k += lam_k W (transmits through b: the pi = 0 regime) and
Y += mu W, so the true kappa_k = lam_k * mu. b (.8, .5), beta (.2, -.3), a (1, .6),
rho_eta .5, rho_n .5. Cells: lam (.6, 0) [M1 only] and (.6, .6) [both], mu .6, units
{200, 1000}; 1,000 panels; med2s_multi_ci clustered by unit, B = 1000.
Per panel, as the scalar validation: coverage of NIE, NIE_k, NDE, b_k at the TRUE kappa
(and at kappa 0, the naive interval); the true shares kappa_k / dc_k,pe; med2s_multi_sens's
joint and per-mediator breakdowns. Resumable (appends to OUT/mm7_cell<k>.csv).

  python3 mm7.py --out OUT [--procs 16] [--panels 1000] [--reps 1000]
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "src", Path("/srv/med2s/python-multimed/src"), Path("/srv/med2s/python-multimed/tests")):
    if p.exists():
        sys.path.insert(0, str(p))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from med2s.bootstrap import stata_pctile  # noqa: E402
from med2s.multi import med2s_multi_ci  # noqa: E402
from med2s.multisens import _mats, med2s_multi_sens  # noqa: E402
from multi_dgp import simulate  # noqa: E402

CELLS = [dict(name=n, lam=lam, mu=0.6, units=u) for n, lam in (("M1only", (0.6, 0.0)), ("both", (0.6, 0.6)))
         for u in (200, 1000)]


def _cover(dV, dc, a, tot, v1, kappa, truth):
    B, K = dc.shape
    b = np.full((B, K), np.nan)
    lam = np.linalg.eigvalsh((dV + np.transpose(dV, (0, 2, 1))) / 2)
    ok = np.all(np.isfinite(dc), axis=1) & np.all(v1 > 0, axis=1) & (lam[:, 0] > 0) & \
        (lam[:, 0] > 1e-10 * np.maximum(lam[:, -1], 0))
    b[ok] = np.linalg.solve(dV[ok], (dc[ok] - kappa)[:, :, None])[:, :, 0]
    niek = a * b
    nie = niek.sum(axis=1)
    nie[~ok] = np.nan
    out = {}
    for nm, x, t in [("nie", nie, truth["nie"]), ("nde", tot - nie, truth["nde"])] + \
            [(f"nie{j + 1}", niek[:, j], truth["nie_k"][j]) for j in range(K)] + \
            [(f"b{j + 1}", b[:, j], truth["b"][j]) for j in range(K)]:
        lo, hi = stata_pctile(x, 2.5), stata_pctile(x, 97.5)
        out[f"{nm}_cov"] = float(lo <= t <= hi) if np.isfinite(lo) else np.nan
        out[f"{nm}_w"] = hi - lo
    return out


def one(args):
    ci_, c, rep, reps = args
    seed = 9_000_000 * (ci_ + 1) + rep
    t0 = time.time()
    df, tr = simulate(units=c["units"], rho_eta=0.5, rho_n=0.5, conf_lam=c["lam"], conf_mu=c["mu"], seed=seed)
    row = dict(cell=ci_, name=c["name"], units=c["units"], rep=rep, seed=seed, err="")
    try:
        ci = med2s_multi_ci(df, "Y", ["M1", "M2"], ["unit", "time"], "D", cluster="unit", reps=reps, seed=seed + 17)
        p = ci["point"]
        K = 2
        dV, dc, a, tot, v1 = _mats(ci["draws"], K)
        dcpe = p.v["c1"] - p.v["c0"]
        row.update(low=p.r["lowsignal"], undefined=ci["undefined"], nie_est=p.r["nie"],
                   true_share1=tr["kappa"][0] / dcpe[0], true_share2=tr["kappa"][1] / dcpe[1])
        for tag, kap in (("true", tr["kappa"]), ("naive", np.zeros(K))):
            for k, v in _cover(dV, dc, a, tot, v1, kap, tr).items():
                row[f"{tag}_{k}"] = v
        s = med2s_multi_sens(ci, share=(0,))
        row.update(bd_joint=s.r.get("breakdown_share", np.nan), bd1=s.r.get("breakdown_share1", np.nan),
                   bd2=s.r.get("breakdown_share2", np.nan))
    except Exception as e:
        row["err"] = repr(e)[:300]
    row["secs"] = round(time.time() - t0, 1)
    return row


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--procs", type=int, default=16)
    a.add_argument("--panels", type=int, default=1000)
    a.add_argument("--reps", type=int, default=1000)
    a = a.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for ci_, c in enumerate(CELLS):
        f = out / f"mm7_cell{ci_}.csv"
        done = set(pd.read_csv(f)["rep"]) if f.exists() else set()
        jobs += [(ci_, c, rep, a.reps) for rep in range(a.panels) if rep not in done]
    jobs.sort(key=lambda j: -j[1]["units"])
    print(f"MM7: {len(jobs)} panels to run on {a.procs} processes, B = {a.reps}", flush=True)
    t0 = time.time()
    n = nerr = 0
    with ProcessPoolExecutor(a.procs) as ex:
        for fu in as_completed([ex.submit(one, j) for j in jobs]):
            row = fu.result()
            nerr += bool(row["err"])
            f = out / f"mm7_cell{row['cell']}.csv"
            pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
            n += 1
            if n % 25 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"  {n}/{len(jobs)} panels, {el / 60:.1f} min, about "
                      f"{el / n * (len(jobs) - n) / 60:.0f} min left, errors {nerr}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
