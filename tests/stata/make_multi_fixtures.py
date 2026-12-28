"""Reference values from the Python multi-mediator prototype, for the Stata and R ports.

r3, 2026-12-28, branch multimed (chat 60827d72). r3: med2s_multi_sens and med2s_multi_report on
Stata's own med2s_ci draws, replayed (mm_sens_*.csv, mm_report.csv; needs the files of
stata_multi_bootstrap_draws.do). r2: med2s_multi_diag values (mm_diag.csv,
mm_diag_placebo.csv). r1: point estimates and bootstrap draws. Python is the reference for this work
(CLAUDE.md: Python primary for new features); Stata and R tests read these files.

Run from the med2s-py checkout on branch multimed:
    PYTHONPATH=src /srv/med2s/python/.venv/bin/python tests/stata/make_multi_fixtures.py

Writes to tests/data/:
    mm2.csv, mm3.csv, mmcol.csv   panels: K = 2, K = 3, and an exactly collinear pair
                                  (M2 = 2 M1 + 1). Columns unit, time, D, Y, M1.., xc,
                                  state (15 clusters of units), cl_str (state as text), wt.
    mm_r.csv                      point estimates: panel, spec, weighted, name, value
    mm_specs.csv                  the specs: spec, option, value
    mm_bs_draws.csv               fixed cluster draws: panel, rep, k, state (the original
                                  state label of the k-th drawn cluster)
    mm_bs_stats.csv               med2s_multi on each of those resamples: panel, rep, name, value
    mmg.csv                       a K = 2 panel with joint growth and a unit trend in M2
                                  (diagnostics only)
    mm_diag.csv                   med2s_multi_diag: panel, spec, weighted, name, value
                                  (DIAG_SPECS; names as in Med2sMultiDiag.r)
    mm_diag_placebo.csv           its placebo grid: panel, spec, weighted, row, col, value
    mm_sens_table.csv             med2s_multi_sens on the replayed Stata draws of each run of
                                  stata_multi_bootstrap_draws.do (mm: mm3; mm2w: mm2
                                  weighted): run, row, col, value
    mm_sens_r.csv                 its scalars: run, name, value
    mm_report.csv                 med2s_multi_report of both runs (one table): row, col, value

Names: scalars as in Med2sMultiResult.r (total, nie, nde, sig_lam, ...); per-mediator values
with the mediator's position appended (a1, b2, nie_k1, sig_t3, ...); moments c1_1, c0_2, S1_12,
S0_22 (j <= l). A NaN is written as an empty field (Stata reads it as missing).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from med2s.multi import med2s_multi, med2s_multi_ci
from med2s.multidiag import med2s_multi_diag

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from multi_dgp import simulate  # noqa: E402

DATA = HERE.parent / "data"

SPECS = [dict(cluster="unit"), dict(cluster="state"), dict(adjust="none", cluster="state"),
         dict(anticipation=1, adjk=2, cluster="state"), dict(x=["xc"], cluster="state"),
         dict(covars=["xc"], cluster="state"), dict(), dict(cluster="cl_str"),
         dict(x=["xc"], adjust="none", cluster="state"), dict(sigcrit=None, cluster="state"),
         dict(adjgap=0, adjk=4, cluster="state")]
DIAG_SPECS = [dict(cluster="state"), dict(cluster="unit"), dict(cluster="state", anticipation=1),
              dict(cluster="state", covars=["xc"]), dict(cluster="state", x=["xc"]),
              dict(cluster="state", keep_singletons=True),
              dict(cluster="cl_str", antk=3, gap=(0, 2), k=(2, 3))]
STATES = 15
BS_REPS = 25


def _extras(df, seed):
    rng = np.random.default_rng(seed)
    nu = int(df["unit"].max())
    df["xc"] = rng.normal(0, 1, len(df))
    df["state"] = (df["unit"] - 1) % STATES + 1
    df["cl_str"] = "s" + df["state"].astype(str)
    df["wt"] = 1 + 0.75 * np.mod(df["unit"], 4)
    # Y responds to xc a little, so x() and covars() matter
    df["Y"] = df["Y"] + 0.3 * df["xc"]
    assert nu == df["unit"].nunique()
    return df


def panels():
    p2, _ = simulate(units=150, seed=11, rho_eta=0.4, rho_n=0.3, h=0.3)
    p3, _ = simulate(units=150, seed=12, b=(0.8, 0.5, 0.3), beta=(0.2, -0.3, 0.1),
                     delta=(1.0, 0.6, 0.8), sd_eta=(1.0, 1.0, 1.0), rho_eta=0.3, rho_n=0.3)
    pc, _ = simulate(units=150, seed=13)
    pc["M2"] = 2 * pc["M1"] + 1
    return {"mm2": _extras(p2, 21), "mm3": _extras(p3, 22), "mmcol": _extras(pc, 23)}


def growth_panel():
    """Diagnostics only: M2's shift and the direct effect both grow with event time, so the
    joint-growth flag fires for M2 (and the unit-trend test sees M2's trend)."""
    pg, _ = simulate(units=300, seed=14, rho_eta=0.4, rho_n=0.3, gdelta2=0.1, gtau=0.1, trend2=0.05)
    return _extras(pg, 24)


def flat(res):
    """One result as {name: value}, names as in the module docstring."""
    out = dict(res.r)
    K = len(res.mediators)
    # per-mediator vectors; NIE_k is "nie_k" so it cannot clash with the joint "nie"
    for key, stem in (("a", "a"), ("b", "b"), ("nie", "nie_k"), ("b_unadj", "b_unadj"),
                      ("b_unadj_se", "b_unadj_se"), ("nie_unadj", "nie_unadj_k"),
                      ("sig_s", "sig_s"), ("sig_se", "sig_se"), ("sig_t", "sig_t"),
                      ("lowsignal", "lowsignal"), ("sshare", "sshare")):
        vals = res.v[key]
        for j in range(K):
            out[f"{stem}{j + 1}"] = float(vals[j])
    for nm in ("c1", "c0"):
        v = res.v.get(nm)
        for j in range(K):
            out[f"{nm}_{j + 1}"] = float(v[j]) if v is not None else np.nan
    for nm in ("S1", "S0"):
        M = res.v.get(nm)
        for j in range(K):
            for l in range(j, K):
                out[f"{nm}_{j + 1}{l + 1}"] = float(M[j, l]) if M is not None else np.nan
    return out


def fmt(x):
    x = float(x)
    return "" if not np.isfinite(x) else repr(x)


def main():
    ps = panels()
    for name, df in ps.items():
        df.to_csv(DATA / f"{name}.csv", index=False, float_format="%.17g")
    with open(DATA / "mm_specs.csv", "w") as f:
        f.write("spec,option,value\n")
        for i, s in enumerate(SPECS):
            if not s:
                f.write(f"{i},none,\n")
            for k, v in s.items():
                v = " ".join(v) if isinstance(v, list) else ("" if v is None else v)
                f.write(f"{i},{k},{v}\n")
    rows = []
    for pname, df in ps.items():
        K = sum(c.startswith("M") for c in df.columns)
        meds = [f"M{k}" for k in range(1, K + 1)]
        specs = range(len(SPECS)) if pname != "mmcol" else [1, 2]
        for i in specs:
            for w in (False, True):
                res = med2s_multi(df, "Y", meds, ["unit", "time"], "D",
                                  weights="wt" if w else None, **SPECS[i])
                for k, v in flat(res).items():
                    rows.append((pname, i, int(w), k, fmt(v)))
    with open(DATA / "mm_r.csv", "w") as f:
        f.write("panel,spec,weighted,name,value\n")
        for r in rows:
            f.write(",".join(map(str, r)) + "\n")

    # fixed cluster draws (state labels), replayed by med2s_multi_ci through _picks
    fd = open(DATA / "mm_bs_draws.csv", "w")
    fs = open(DATA / "mm_bs_stats.csv", "w")
    fd.write("panel,rep,k,state\n")
    fs.write("panel,rep,name,value\n")
    for pname in ("mm2", "mm3"):
        df = ps[pname].reset_index(drop=True)
        K = sum(c.startswith("M") for c in df.columns)
        meds = [f"M{k}" for k in range(1, K + 1)]
        labels = pd.factorize(df["state"])[1].to_numpy()    # code -> label, as med2s_multi_ci
        rng = np.random.default_rng(4242)
        picks = [rng.integers(0, STATES, STATES) for _ in range(BS_REPS)]
        out = med2s_multi_ci(df, "Y", meds, ["unit", "time"], "D", cluster="state", _picks=picks)
        for r, pick in enumerate(picks, start=1):
            for k, g in enumerate(pick, start=1):
                fd.write(f"{pname},{r},{k},{int(labels[g])}\n")
            for nm, v in out["draws"].iloc[r - 1].items():
                if nm == "error":
                    continue
                fs.write(f"{pname},{r},{nm},{fmt(v)}\n")
        assert "error" not in out["draws"] or out["draws"]["error"].isna().all()
    fd.close()
    fs.close()

    # med2s_multi_diag (mmg: diagnostics only)
    drows, prows = [], []
    pg = growth_panel()
    pg.to_csv(DATA / "mmg.csv", index=False, float_format="%.17g")
    for pname, df in {**ps, "mmg": pg}.items():
        K = sum(c.startswith("M") for c in df.columns)
        meds = [f"M{k}" for k in range(1, K + 1)]
        specs = range(len(DIAG_SPECS)) if pname not in ("mmcol", "mmg") else [0]
        for i in specs:
            for w in (False, True):
                d = med2s_multi_diag(df, "Y", meds, ["unit", "time"], "D",
                                     weights="wt" if w else None, **DIAG_SPECS[i])
                for k, v in d.r.items():
                    drows.append((pname, i, int(w), k, fmt(v)))
                for ri, row in enumerate(d.placebo.itertuples(index=False), start=1):
                    for col, v in row._asdict().items():
                        prows.append((pname, i, int(w), ri, col, fmt(v)))
    with open(DATA / "mm_diag.csv", "w") as f:
        f.write("panel,spec,weighted,name,value\n")
        for r in drows:
            f.write(",".join(map(str, r)) + "\n")
    with open(DATA / "mm_diag_placebo.csv", "w") as f:
        f.write("panel,spec,weighted,row,col,value\n")
        for r in prows:
            f.write(",".join(map(str, r)) + "\n")
    # med2s_multi_sens / report on Stata's med2s_ci draws, replayed
    from test_multi import stata_replay, STATA_RUNS
    from med2s.multisens import med2s_multi_sens, med2s_multi_report
    cis, srows, rrows = [], [], []
    for pfx in STATA_RUNS:
        ci = stata_replay(DATA, pfx)
        cis.append(ci)
        sn = med2s_multi_sens(ci)
        for ri, row in enumerate(sn.table.itertuples(index=False), start=1):
            for col, v in row._asdict().items():
                srows.append((pfx, ri, col, fmt(v)))
        for k, v in sn.r.items():
            rrows.append((pfx, k, fmt(v)))
    with open(DATA / "mm_sens_table.csv", "w") as f:
        f.write("run,row,col,value\n")
        for r in srows:
            f.write(",".join(map(str, r)) + "\n")
    with open(DATA / "mm_sens_r.csv", "w") as f:
        f.write("run,name,value\n")
        for r in rrows:
            f.write(",".join(map(str, r)) + "\n")
    rep = med2s_multi_report(cis)
    with open(DATA / "mm_report.csv", "w") as f:
        f.write("row,col,value\n")
        for ri, (_, t) in enumerate(rep.iterrows(), start=1):
            for col, v in t.items():
                f.write(f"{ri},{col},{fmt(v)}\n")
    print(f"wrote {len(rows)} point values; {BS_REPS} draws per panel; {len(drows)} diag values; "
          f"{len(srows)} sens values")


if __name__ == "__main__":
    main()
