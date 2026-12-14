"""med2s_ci: cluster bootstrap with percentile intervals (port of med2s_ci/med2s_bs).

Each replicate resamples clusters with replacement, gives every resampled copy
of a unit its own unit id (and, when clustering above the unit, its own
cluster id), and re-runs the whole pipeline: both first stages, the placebo
first stages and the moments.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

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
    """Point estimates, bootstrap SEs and percentile intervals."""

    point: object
    draws: pd.DataFrame
    level: float
    table: pd.DataFrame
    signal: dict = field(default_factory=dict)
    mediator: str = ""
    stats: tuple = ()

    def to_draws(self) -> pd.DataFrame:
        """The draws in the layout of Stata's med2s_ci, saving() file: one row per
        replicate, plus constant pe_* columns with the point estimates."""
        moms = ("mom_c1", "mom_v1", "mom_c0", "mom_v0") if self.point.adjust == "placebo" else ()
        cols = list(self.stats) + list(moms) + (["lowsignal"] if self.point.adjust == "placebo" else [])
        out = self.draws[cols].copy()
        out.insert(len(cols), "rep", np.arange(1, len(out) + 1))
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
        t = self.table
        lines = ["-" * 84,
                 f"med2s cluster bootstrap: {self.signal.get('nvalid', 0):.0f} of {len(self.draws)} reps ran, "
                 f"{self.level:g}% percentile CI"
                 + (f", weights {self.point.weights}" if self.point.weights else ""),
                 "-" * 84,
                 f"{'quantity':24s}{'estimate':>12s}{'boot SE':>12s}{'CI low':>12s}{'CI high':>12s}{'valid':>8s}"]
        for name, row in t.iterrows():
            lines.append(f"{name:24s}{row.estimate:12.4f}{row.bse:12.4f}{row.lo:12.4f}{row.hi:12.4f}{row.nvalid:8.0f}")
        s = self.signal
        if "d_lo1s" in s:
            lines.append(f"signal d = v1 - v0: {s['sig_d']:.4f}, analytic t_d {s['sig_t']:.2f} "
                         f"({s['sig_G']:.0f} clusters), one-sided bootstrap bound {s['d_lo1s']:.4f}: "
                         f"{'LOW SIGNAL' if s['boot_lowsignal'] == 1 else 'ok'}")
            lines.append("The low-signal flag is a label: the intervals are unconditional.")
        lines.append("-" * 84)
        return "\n".join(lines)

    def __repr__(self):
        return self.summary()


def med2s_ci(data: pd.DataFrame, outcome: str, mediator: str, absorb: list[str], treatment: str,
             cluster: str, reps: int = 1000, seed: int | None = None, level: float = 95,
             lean: bool = True, cluster_draws=None, progress: bool = False, **kw) -> Med2sCI:
    """Cluster-bootstrap inference for med2s (B = 1000 by default).

    Cluster at the level where treatment is assigned. Extra keyword arguments
    are passed to `med2s`, including `weights` (each resampled row keeps its
    weight). `cluster_draws` (a list of arrays of cluster
    labels, one per replicate) replaces the random draws; it exists so the
    resampler can be tested against Stata's bsample draws.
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
    df = data.loc[keep].reset_index(drop=True)
    clabels = df[cluster].to_numpy()
    uniq, inv = np.unique(clabels.astype(str) if clabels.dtype == object else clabels, return_inverse=True)
    groups = {u: np.flatnonzero(inv == j) for j, u in enumerate(uniq)}
    G = len(uniq)
    rng = np.random.default_rng(seed)
    if cluster_draws is not None:
        reps = len(cluster_draws)
    rows = []
    for r in range(reps):
        draw = (np.asarray(cluster_draws[r]) if cluster_draws is not None
                else uniq[rng.integers(0, G, G)])
        if clabels.dtype == object:
            draw = draw.astype(str)
        bs = _resample(df, cluster, unitvar, draw, groups)
        try:
            res = med2s(bs, outcome, mediator, absorb, treatment, cluster=cluster, lean=lean, **kw).r
            rows.append({s: res[s] for s in BS_STATS})
        except Med2sError:
            rows.append({s: np.nan for s in BS_STATS})
        if progress and (r + 1) % 50 == 0:
            print(f"  {r + 1} reps")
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
    sig = dict(nvalid=int(np.isfinite(draws["total"]).sum()))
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
                   mediator=mediator, stats=tuple(stats))
