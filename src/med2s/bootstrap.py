"""med2s_ci: cluster bootstrap with percentile intervals (port of med2s_ci/med2s_bs).

Each replicate resamples clusters with replacement, gives every resampled copy
of a unit its own unit id (and, when clustering above the unit, its own
cluster id), and re-runs the whole pipeline: both first stages, the placebo
first stages and the moments.

1.1.0 (2026-12-16; as Stata med2s_ci): a rep whose resampled d = v1 - v0 <= 0 has
b, NIE and NDE undefined (NaN); that is not a failure. A rep in which med2s
raises an error is a failure. The draws carry `rc` (0 = the rep ran, 1 = it
failed; failed reps keep every statistic missing); new results `nfail` and
`nundef`. Compact display; progress dots, x marking a batch with a failed
rep. Estimates and intervals unchanged.
1.1.0 (2026-12-28): rows with a missing unit id are left out of the resampling, as the
point estimate and Stata's med2s_ci leave them out; with cluster above the unit they were
all resampled as one unit (id 0). Unchanged when every row has a unit id.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import _display as D
from .estimate import Med2sError, med2s

BS_STATS = ("total a b_dev b_lev dev_nde dev_nie lev_nde lev_nie b_dev_unadj dev_nie_unadj "
            "sshare lowsignal mom_c1 mom_v1 mom_c0 mom_v0").split()


def stata_pctile(x: np.ndarray, p: float) -> float:
    """Stata's _pctile (default definition) for one percentile p in (0, 100)."""
    x = np.sort(x[np.isfinite(x)])
    n = len(x)
    if n == 0:
        return float("nan")
    P = n * p / 100.0
    i = math.floor(P)
    if abs(P - round(P)) < 1e-12 and round(P) >= 1:
        i = int(round(P))
        return float((x[i - 1] + x[min(i, n - 1)]) / 2) if i < n else float(x[n - 1])
    return float(x[min(max(math.ceil(P), 1), n) - 1])


def _resample(df: pd.DataFrame, cluster: str, unitvar: str, draw: np.ndarray,
              groups: dict) -> pd.DataFrame:
    parts = []
    for k, c in enumerate(draw, start=1):
        part = df.iloc[groups[c]].copy()
        part["__bsid"] = k
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out[unitvar] = out.groupby(["__bsid", unitvar], sort=True).ngroup().to_numpy() + 1
    if cluster != unitvar:
        out[cluster] = out["__bsid"]
    return out.drop(columns="__bsid")


@dataclass
class Med2sCI:
    """Point estimates, bootstrap SEs and percentile intervals.

    `draws` has one row per rep: the statistics, the moments, `lowsignal` and
    `rc` (0 = the rep ran, 1 = med2s raised an error; a failed rep keeps every
    statistic missing). `signal` holds nvalid (reps with Total), nfail (reps
    with rc != 0) and nundef (reps that ran with b undefined because the
    resampled d = v1 - v0 <= 0; 0 under adjust='none'), plus the signal
    readouts. The b, NIE and NDE intervals use only the reps where b is
    defined. `failures` counts the error messages of the failed reps.
    """

    point: object
    draws: pd.DataFrame
    level: float
    table: pd.DataFrame
    signal: dict = field(default_factory=dict)
    mediator: str = ""
    stats: tuple = ()
    failures: dict = field(default_factory=dict)
    nclusters: int | None = None

    @property
    def nvalid(self): return self.signal.get("nvalid", 0)
    @property
    def nfail(self): return self.signal.get("nfail", 0)
    @property
    def nundef(self): return self.signal.get("nundef", 0)

    def to_draws(self) -> pd.DataFrame:
        """The draws in the layout of Stata's med2s_ci, saving() file: one row per
        replicate, plus constant pe_* columns with the point estimates."""
        moms = ("mom_c1", "mom_v1", "mom_c0", "mom_v0") if self.point.adjust == "placebo" else ()
        cols = list(self.stats) + list(moms) + (["lowsignal"] if self.point.adjust == "placebo" else [])
        out = self.draws[cols].copy()
        out["rc"] = self.draws["rc"].to_numpy() if "rc" in self.draws else 0
        out.insert(len(cols) + 1, "rep", np.arange(1, len(out) + 1))
        for c in cols:
            out[f"pe_{c}"] = self.point.r[c]
        if self.point.adjust == "placebo":
            for c in ("sig_d", "sig_se", "sig_t", "sig_G"):
                out[f"pe_{c}"] = self.point.r[c]
        out.attrs.update(level=self.level, mediator=self.mediator, adjust=self.point.adjust)
        if self.point.weights:
            out.attrs["weights"] = self.point.weights
        return out

    def save_draws(self, path: str) -> None:
        """Write the draws (Stata layout) to CSV, with the level, mediator and
        adjustment in meta_* columns, for med2s_sens / med2s_report later."""
        out = self.to_draws()
        out["meta_level"], out["meta_mediator"], out["meta_adjust"] = self.level, self.mediator, self.point.adjust
        if self.point.weights:
            out["meta_weights"] = self.point.weights
        out.to_csv(path, index=False)

    def summary(self) -> str:
        """The compact display (1.1.0): header, one table with a valid-reps
        column, and one-line notes that appear only when they apply."""
        pe, t, s = self.point, self.table, self.signal
        reps = len(self.draws)
        L = ["", D.header("Mediation, cluster bootstrap", "Number of obs", D.fc(pe.r["N"])),
             D.header("Outcome:   " + D.abbrev(pe.outcome, 32), "Clusters", D.fc(self.nclusters)),
             D.header("Mediator:  " + D.abbrev(pe.mediator, 32), "Replications", D.fc(reps)),
             D.header("Treatment: " + D.abbrev(pe.treatment, 32),
                      *(("Weights", D.abbrev(pe.weights, 10)) if pe.weights else ())),
             D.hline("-")]
        cih = f"[{self.level:g}% percentile CI]"
        L += [D.at((14, "|"), (18, "Estimate"), (30, "Boot SE"), (37 + (22 - len(cih)) // 2, cih),
                   (60, "Valid reps")), D.hline("+")]
        names = dict(total="Total", dev_nie="NIE", dev_nde="NDE", a="a-path", b_dev="b-path",
                     b_lev="b levels", lev_nie="NIE levels", lev_nde="NDE levels")
        for k, nm in names.items():
            if k not in t.index:
                continue
            if k == "b_lev":
                L.append(D.hline("+"))
            row = t.loc[k]
            L.append(D.trow(nm, [row.estimate, row.bse, row.lo, row.hi], n=row.nvalid))
        placebo = pe.adjust == "placebo"
        if placebo:
            L += [D.hline("+"), D.trow("signal d", [s["sig_d"], s["d_bse"], s["d_lo"], s["d_hi"]],
                                       n=s["d_nv"])]
        L.append(D.hline("-"))
        sigc = pe.r["sigcrit"]
        if placebo:
            head = (f"Placebo-adjusted b (gap {pe.r['adjgap']:.0f}, k {pe.r['adjk']:.0f}). "
                    f"t_d = {D.f(s['sig_t'], 4, 2).strip()}")
            if np.isfinite(sigc):
                from scipy.stats import norm
                head += (f"; {100 * norm.cdf(-sigc):.0f}% bootstrap bound for d = "
                         f"{D.g3(s['d_lo1s'])}.")
            else:
                head += "."
            L.append(head)
            if s["lowsignal"] == 1:
                L.append(f"b-path not identified at the point estimate (t_d < {sigc:g} or d <= 0).")
            elif s["boot_lowsignal"] == 1 and _num(s["sig_G"]) and s["sig_G"] < 100:
                L.append("Bootstrap bound for d <= 0 with < 100 clusters: b-path not identified.")
            if s["nundef"] > 0:
                L.append(f"b, NIE, NDE undefined (d <= 0) in {s['nundef']} of {reps} reps; "
                         f"CIs use the other {reps - s['nundef'] - s['nfail']}.")
        else:
            L.append("adjust='none': b-path biased toward the mediator's ordinary variation.")
        if s["nfail"] > 0:
            L.append(f"{s['nfail']} rep(s) failed and were dropped:")
            for msg, cnt in sorted(self.failures.items(), key=lambda kv: -kv[1]):
                pre = f"  x{cnt}: "
                room = D.WIDTH - len(pre)
                L.append(pre + (msg if len(msg) <= room else msg[: room - 3] + "..."))
        return D.fit(L)

    def __repr__(self):
        return self.summary()


def _num(v):
    return v is not None and np.isfinite(v)


def med2s_ci(data: pd.DataFrame, outcome: str, mediator: str, absorb: list[str], treatment: str,
             cluster: str, reps: int = 1000, seed: int | None = None, level: float = 95,
             lean: bool = True, cluster_draws=None, progress: bool | int = False, **kw) -> Med2sCI:
    """Cluster-bootstrap inference for med2s (B = 1000 by default).

    Cluster at the level where treatment is assigned. Extra keyword arguments
    are passed to `med2s`, including `weights` (each resampled row keeps its
    weight). `cluster_draws` (a list of arrays of cluster
    labels, one per replicate) replaces the random draws; it exists so the
    resampler can be tested against Stata's bsample draws.

    A rep whose resampled d = v1 - v0 <= 0 runs with b, NIE and NDE undefined
    (counted in nundef); their intervals use the other reps. A rep in which
    med2s raises an error is a failure (rc = 1 in the draws, counted in
    nfail, its messages in `failures`). `progress=True` prints one dot per 10
    reps (an integer n: per n reps), x for a batch with a failed rep.
    """
    unitvar = kw.get("unitvar") or absorb[0]
    pe = med2s(data, outcome, mediator, absorb, treatment, cluster=cluster, **kw)
    adjust = pe.adjust
    version = pe.version
    stats = ["total", "a", "b_dev", "dev_nde", "dev_nie"]
    if adjust == "placebo":
        stats += ["b_dev_unadj", "dev_nie_unadj", "sshare"]
    if version in ("levels", "both"):
        stats += ["b_lev", "lev_nde", "lev_nie"]
    keep = data[cluster].notna() & (data[cluster].astype(str).str.len() > 0)
    # 1.1.0 (2026-12-28): rows without a unit id are outside the point estimate; left
    # in, _resample's ngroup() gave them all unit 0 (as Stata, which marks them out)
    keep &= data[unitvar].notna()
    df = data.loc[keep].reset_index(drop=True)
    # clusters in the sample (display): rows with every variable med2s needs
    need = [outcome, mediator, treatment] + list(absorb) + list(kw.get("x") or [])
    if kw.get("weights"):
        need.append(kw["weights"])
    full = np.all(np.column_stack([np.isfinite(pd.to_numeric(df[c], errors="coerce").to_numpy(float))
                                   for c in need]), axis=1)
    ncl = int(df.loc[full, cluster].nunique())
    clabels = df[cluster].to_numpy()
    uniq, inv = np.unique(clabels.astype(str) if clabels.dtype == object else clabels, return_inverse=True)
    groups = {u: np.flatnonzero(inv == j) for j, u in enumerate(uniq)}
    G = len(uniq)
    rng = np.random.default_rng(seed)
    if cluster_draws is not None:
        reps = len(cluster_draws)
    dots = 0 if progress is False or progress is None else (10 if progress is True else int(progress))
    if dots > 0:
        print(f"\nBootstrap replications ({reps}; one dot per {dots}, x = a failed rep)")
    rows, fails, bad, nmark = [], Counter(), False, 0
    for r in range(reps):
        draw = (np.asarray(cluster_draws[r]) if cluster_draws is not None
                else uniq[rng.integers(0, G, G)])
        if clabels.dtype == object:
            draw = draw.astype(str)
        bs = _resample(df, cluster, unitvar, draw, groups)
        try:
            res = med2s(bs, outcome, mediator, absorb, treatment, cluster=cluster, lean=lean, **kw).r
            row = {s: res[s] for s in BS_STATS}
            row["rc"] = 0
        except Exception as e:      # as Stata's capture: any error fails the rep
            row = {s: np.nan for s in BS_STATS}
            row["rc"] = 1
            fails[str(e) if isinstance(e, Med2sError) else f"{type(e).__name__}: {e}"] += 1
            bad = True
        rows.append(row)
        if dots > 0 and ((r + 1) % dots == 0 or r + 1 == reps):
            print("x" if bad else ".", end="", flush=True)
            bad = False
            nmark += 1
            if nmark % 50 == 0 and r + 1 < reps:
                print(f"{r + 1:7d}")
    if dots > 0:
        print()
    draws = pd.DataFrame(rows)
    lo, hi = (100 - level) / 2, 100 - (100 - level) / 2
    tab = {}
    for s in stats:
        v = draws[s].to_numpy(float)
        ok = v[np.isfinite(v)]
        tab[s] = dict(estimate=pe.r[s], bse=ok.std(ddof=1) if len(ok) > 1 else np.nan,
                      lo=stata_pctile(v, lo) if len(ok) > 1 else np.nan,
                      hi=stata_pctile(v, hi) if len(ok) > 1 else np.nan, nvalid=len(ok))
    table = pd.DataFrame(tab).T
    ok_rep = draws["rc"].to_numpy() == 0
    sig = dict(nvalid=int(np.isfinite(draws["total"]).sum()), nfail=int((~ok_rep).sum()),
               nundef=int((ok_rep & ~np.isfinite(draws["b_dev"].to_numpy(float))).sum())
               if adjust == "placebo" else 0)
    if adjust == "placebo":
        from scipy.stats import norm
        d = (draws["mom_v1"] - draws["mom_v0"]).to_numpy(float)
        ok = d[np.isfinite(d)]
        sigc = pe.r["sigcrit"]
        sig.update({k: pe.r[k] for k in ("sig_d", "sig_se", "sig_t", "sig_F", "sig_G", "lowsignal")})
        sig.update(d_bse=np.nan, d_lo=np.nan, d_hi=np.nan, d_lo1s=np.nan, boot_lowsignal=np.nan,
                   se_ratio=np.nan, d_nv=len(ok))
        if len(ok) > 1:
            sig["d_bse"] = ok.std(ddof=1)
            sig["d_lo"], sig["d_hi"] = stata_pctile(d, lo), stata_pctile(d, hi)
            if np.isfinite(sigc):
                p1s = 100 * norm.cdf(-sigc)
                if 0 < p1s < 100:
                    sig["d_lo1s"] = stata_pctile(d, p1s)
                    sig["boot_lowsignal"] = float(sig["d_lo1s"] <= 0)
            if np.isfinite(pe.r["sig_se"]) and sig["d_bse"] > 0:
                sig["se_ratio"] = pe.r["sig_se"] / sig["d_bse"]
    return Med2sCI(point=pe, draws=draws, level=level, table=table, signal=sig,
                   mediator=mediator, stats=tuple(stats), failures=dict(fails), nclusters=ncl)
