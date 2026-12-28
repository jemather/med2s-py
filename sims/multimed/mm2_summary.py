"""Summarize MM2 (r1, 2026-12-16). Writes out_mm2/mm2_summary.csv and prints the tables."""
import numpy as np
import pandas as pd

P = pd.read_csv("/srv/med2s/sims/multimed/out_mm2/mm2_panels.csv")
rows = []
keys = ["block", "sd_eta2", "rho_eta", "rho_n", "units"]
for k, g in P.groupby(keys):
    d = dict(zip(keys, k))
    u = g[g["low"] == 0]
    d.update(panels=len(g), true_lam=g.true_lam.iloc[0], true_s2=g.true_s2.iloc[0],
             pd=g.pd.mean(), flag_joint=g.low.mean(), flag1=g.low1.mean(), flag2=g.low2.mean(),
             lam_med=g.lam.median(), lam_se_med=g.lam_se.median(), lam_sd=g.lam.std(),
             s2_med=g.s2.median(), s2_se_med=g.s2_se.median(), s2_sd=g.s2.std(),
             b1_med=g.b1.median(), b2_med=g.b2.median(), comb_med=(g.b1 + 0.6 * g.b2).median(),
             comb_rmse=np.sqrt(((g.b1 + 0.6 * g.b2 - 1.1) ** 2).mean()),
             nie_med=g.nie.median(), nie_mad=(g.nie - 1.1).abs().median(),
             nie_rmse=np.sqrt(((g.nie.dropna() - 1.1) ** 2).mean()),
             unfl_n=len(u), unfl_nie_med=u.nie.median() if len(u) else np.nan,
             unfl_nie_rmse=np.sqrt(((u.nie - 1.1) ** 2).mean()) if len(u) else np.nan,
             unfl_b2_med=u.b2.median() if len(u) else np.nan)
    rows.append(d)
S = pd.DataFrame(rows)
S.to_csv("/srv/med2s/sims/multimed/out_mm2/mm2_summary.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
cols = {"A": ["sd_eta2", "rho_n", "units", "true_s2", "flag_joint", "flag1", "flag2", "s2_med", "s2_se_med", "s2_sd",
              "b2_med", "nie_med", "nie_rmse", "unfl_n", "unfl_nie_med", "unfl_nie_rmse"],
        "B": ["rho_eta", "rho_n", "units", "true_lam", "flag_joint", "flag1", "flag2", "lam_med", "lam_se_med", "lam_sd",
              "b1_med", "b2_med", "nie_med", "nie_mad", "nie_rmse", "unfl_n", "unfl_nie_rmse"],
        "C": ["rho_n", "units", "pd", "flag_joint", "flag1", "flag2", "lam_med", "lam_se_med", "b1_med", "b2_med",
              "comb_med", "comb_rmse", "nie_med", "nie_mad", "nie_rmse", "unfl_n"],
        "D": ["rho_eta", "rho_n", "units", "true_lam", "flag_joint", "flag1", "flag2", "lam_med", "lam_se_med", "lam_sd",
              "nie_med", "nie_rmse", "unfl_n", "unfl_nie_rmse"]}
for b, c in cols.items():
    print(f"== block {b}")
    print(S[S.block == b][c].round(3).to_string(index=False))
