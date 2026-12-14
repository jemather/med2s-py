"""med2s_sens and med2s_report: sensitivity to treatment-induced confounding,
and the results table. Ports of the Stata package's med2s_sens.ado /
_med2s_sens_core.ado and med2s_report.ado (1.0.0). Nothing is refit: both
work from bootstrap draws.

Draws are a table in the layout of Stata's `med2s_ci, saving()` file: one row
per replicate with total, a, dev_nie, dev_nde, mom_c1, mom_v1, mom_c0, mom_v0
(and more), plus constant pe_* columns holding the point estimates and meta_*
columns (level, mediator, adjust). Pass a `Med2sCI` (from `med2s_ci`), a
DataFrame in that layout, or the path of a CSV written by
`Med2sCI.save_draws`, by R's `med2s_save_draws`, or exported from a Stata
draws file.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .bootstrap import Med2sCI, stata_pctile
from .estimate import Med2sError

DEFAULT_SHARE = (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1)


def _load(draws):
    """(draws table, metadata) from a Med2sCI, a DataFrame or a CSV path."""
    if isinstance(draws, Med2sCI):
        return draws.to_draws(), {"level": draws.level, "mediator": draws.mediator,
                                  "adjust": draws.point.adjust, "weights": draws.point.weights}
    if isinstance(draws, pd.DataFrame):
        df = draws
    else:
        # parse every float exactly, so a saved file reproduces the same
        # numbers: pandas 2's default parser can be off in the last bit
        # (pandas 3 is exact by default and deprecates the option)
        exact = {} if int(pd.__version__.split(".")[0]) >= 3 else {"float_precision": "round_trip"}
        df = pd.read_csv(draws, **exact)
    meta = dict(df.attrs)
    for k in ("level", "mediator", "adjust", "weights"):
        if f"meta_{k}" in df.columns:
            v = df[f"meta_{k}"].iloc[0]
            meta[k] = float(v) if k == "level" else str(v)
    return df, meta


def _need(df, cols, what):
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise Med2sError(f"{what}: draws have no column(s) {', '.join(miss)} "
                         "(need med2s_ci draws with adjust='placebo')")


@dataclass
class Med2sSens:
    table: pd.DataFrame          # share pi b_S nie nie_lo nie_hi nde nde_lo nde_hi nvalid ci_has0
    breakdown: pd.DataFrame | None
    r: dict
    weights: str | None = None

    @property
    def breakdown_share(self):
        return self.r.get("breakdown_share", float("nan"))

    def summary(self) -> str:
        L = ["-" * 92, "med2s_sens: sensitivity to treatment-induced M-Y confounding",
             f"  point estimate: a {self.r['a_pe']:.4f}  b_adj {self.r['b_pe']:.4f}  NIE {self.r['nie_pe']:.4f}"
             f"  total {self.r['total_pe']:.4f}  signal {self.r['sshare_pe']:.3f}"]
        if self.weights:
            L.append(f"  weights: {self.weights}")
        if self.r["lowsignal"] == 1:
            L.append("  NOT IDENTIFIED: the low-signal flag fired at the point estimate; grid for reference only.")
        L += ["-" * 92, self.table.to_string(index=False, float_format=lambda v: f"{v:.4f}")]
        if self.breakdown is not None:
            for _, b in self.breakdown.iterrows():
                L.append(f"  breakdown share (pi {b['pi']:.2f}): {b['share']:.4f}"
                         + ("  (not monotone on the grid)" if b["nonmonotone"] == 1 else ""))
        L.append("-" * 92)
        return "\n".join(L)

    def __repr__(self):
        return self.summary()


def _eval(df, s, p, dc, dv, lo, hi):
    c1, v1, c0, v0 = (df[c].to_numpy(float) for c in ("mom_c1", "mom_v1", "mom_c0", "mom_v0"))
    a, tot = df["a"].to_numpy(float), df["total"].to_numpy(float)
    den = v1 - v0 - p * dv
    with np.errstate(invalid="ignore", divide="ignore"):
        bS = (c1 - c0 - s * dc) / den
    bad = ~np.isfinite(c1) | ~np.isfinite(v1) | ~np.isfinite(c0) | ~np.isfinite(v0) | \
        ~np.isfinite(a) | ~np.isfinite(tot) | ~(v1 > 0) | ~(den > 0)
    bS[bad] = np.nan
    nie = a * bS
    nde = tot - nie
    nv = int(np.isfinite(nie).sum())
    out = dict(nv=nv, nie_lo=np.nan, nie_hi=np.nan, nde_lo=np.nan, nde_hi=np.nan, inc0=np.nan)
    if nv > 1:
        out.update(nie_lo=stata_pctile(nie, lo), nie_hi=stata_pctile(nie, hi),
                   nde_lo=stata_pctile(nde, lo), nde_hi=stata_pctile(nde, hi))
        out["inc0"] = float(out["nie_lo"] <= 0 and out["nie_hi"] >= 0)
    return out


def med2s_sens(draws, share=DEFAULT_SHARE, pi=(0,), level: float | None = None,
               tolerance: float = 0.0005, nobreakdown: bool = False, force: bool = False) -> Med2sSens:
    """Sensitivity of the NIE to confounding created by treatment (no refit)."""
    df, meta = _load(draws)
    _need(df, ["a", "total", "mom_c1", "mom_v1", "mom_c0", "mom_v0", "pe_a", "pe_total",
               "pe_mom_c1", "pe_mom_v1", "pe_mom_c0", "pe_mom_v0"], "med2s_sens")
    if meta.get("adjust", "placebo") != "placebo":
        raise Med2sError("med2s_sens: draws were not produced with adjust='placebo'")
    if any(not (0 <= p < 1) for p in pi):
        raise Med2sError("pi must be in [0, 1)")
    if level is None:
        level = float(meta.get("level", 95))
    lo, hi = (100 - level) / 2, 100 - (100 - level) / 2
    pe = lambda c: float(df[c].iloc[0])
    dc = pe("pe_mom_c1") - pe("pe_mom_c0")
    dv = pe("pe_mom_v1") - pe("pe_mom_v0")
    if not (np.isfinite(dc) and np.isfinite(dv) and dv > 0):
        raise Med2sError("med2s_sens: the point-estimate adjusted b-path is undefined (v1 <= v0)")
    bpe, ape, tpe = dc / dv, pe("pe_a"), pe("pe_total")
    sshare = 1 - pe("pe_mom_v0") / pe("pe_mom_v1")
    lowsig = int("pe_lowsignal" in df and df["pe_lowsignal"].iloc[0] == 1)

    rows = []
    for p in pi:
        for s in share:
            e = _eval(df, s, p, dc, dv, lo, hi)
            b_pt = bpe * (1 - s) / (1 - p)
            nie_pt = ape * b_pt
            rows.append((s, p, b_pt, nie_pt, e["nie_lo"], e["nie_hi"], tpe - nie_pt,
                         e["nde_lo"], e["nde_hi"], e["nv"], e["inc0"]))
    SM = pd.DataFrame(rows, columns="share pi b_S nie nie_lo nie_hi nde nde_lo nde_hi nvalid ci_has0".split())

    r = dict(b_pe=bpe, a_pe=ape, nie_pe=ape * bpe, total_pe=tpe, dc_pe=dc, dv_pe=dv,
             sshare_pe=sshare, level=level, lowsignal=lowsig)
    BD = None
    dobd = (not nobreakdown) and (not lowsig or force)
    if not nobreakdown and not dobd:
        BD = pd.DataFrame([(p, np.nan, 0) for p in pi], columns=["pi", "share", "nonmonotone"])
        r["breakdown_share"] = np.nan
    if dobd:
        bds = []
        for p in pi:
            bd = np.nan
            e0 = _eval(df, 0, p, dc, dv, lo, hi)
            if not np.isfinite(e0["inc0"]):
                pass
            elif e0["inc0"] == 1:
                bd = 0.0
            elif _eval(df, 1, p, dc, dv, lo, hi)["inc0"] == 1:
                a0, a1 = 0.0, 1.0
                while a1 - a0 > tolerance:
                    m = (a0 + a1) / 2
                    if _eval(df, m, p, dc, dv, lo, hi)["inc0"] == 1:
                        a1 = m
                    else:
                        a0 = m
                bd = a1
            nonmono = 0
            if np.isfinite(bd):
                g = SM[(np.abs(SM.pi - p) < 1e-12) & SM.ci_has0.notna()]
                if ((g.share >= 0) & (g.share < bd - tolerance) & (g.ci_has0 == 1)).any():
                    nonmono = 1
                if ((g.share > bd + tolerance) & (g.ci_has0 == 0)).any():
                    nonmono = 1
            bds.append((p, bd, nonmono))
        BD = pd.DataFrame(bds, columns=["pi", "share", "nonmonotone"])
        r["breakdown_share"] = float(BD.share.iloc[0])
    return Med2sSens(table=SM, breakdown=BD, r=r, weights=meta.get("weights") or None)


def med2s_report(draws_list, labels=None, pi: float = 0.0, level: float | None = None,
                 export: str | None = None, force: bool = False) -> pd.DataFrame:
    """The main results table across mediators, from saved draws (one per mediator).

    Columns: total total_lo total_hi nie nie_lo nie_hi nde nde_lo nde_hi sshare
    breakdown identified t_d, one row per mediator. A mediator flagged
    low-signal is reported as not identified (NIE, NDE and breakdown missing)
    unless force=True.
    """
    if not isinstance(draws_list, (list, tuple)):
        draws_list = [draws_list]
    if labels is not None and len(labels) != len(draws_list):
        raise Med2sError(f"{len(labels)} labels for {len(draws_list)} draws")
    rows, labs, lev1 = [], [], None
    for i, d in enumerate(draws_list):
        df, meta = _load(d)
        _need(df, ["total", "dev_nie", "dev_nde", "pe_total", "pe_dev_nie", "pe_dev_nde", "pe_mom_c1"],
              "med2s_report")
        lab = labels[i] if labels is not None else meta.get("mediator") or (str(d) if isinstance(d, str) else f"mediator {i + 1}")
        lv = level if level is not None else float(meta.get("level", 95))
        if lev1 is None:
            lev1 = lv
        elif lv != lev1:
            raise Med2sError(f"draws use different CI levels ({lev1} vs {lv}); set level")
        plo, phi = (100 - lv) / 2, 100 - (100 - lv) / 2
        ls = int("pe_lowsignal" in df and df["pe_lowsignal"].iloc[0] == 1)
        ssh = float(df["pe_sshare"].iloc[0]) if "pe_sshare" in df else np.nan
        tdv = float(df["pe_sig_t"].iloc[0]) if "pe_sig_t" in df else np.nan
        ident = int(not ls and np.isfinite(df["pe_dev_nie"].iloc[0]))
        vals = {}
        for q in ("total", "dev_nie", "dev_nde"):
            v = df[q].to_numpy(float)
            ok = np.isfinite(v).sum() > 1
            vals[q] = (float(df[f"pe_{q}"].iloc[0]),
                       stata_pctile(v, plo) if ok else np.nan, stata_pctile(v, phi) if ok else np.nan)
        bd = np.nan
        if ident or force:
            bd = med2s_sens(df, share=(0,), pi=(pi,), level=lv,
                            force=force).r.get("breakdown_share", np.nan)
        if not ident and not force:
            vals["dev_nie"] = vals["dev_nde"] = (np.nan, np.nan, np.nan)
        rows.append(vals["total"] + vals["dev_nie"] + vals["dev_nde"] + (ssh, bd, ident, tdv))
        labs.append(lab)
    T = pd.DataFrame(rows, index=labs, columns="total total_lo total_hi nie nie_lo nie_hi nde nde_lo nde_hi "
                     "sshare breakdown identified t_d".split())
    T.attrs.update(pi=pi, level=lev1)
    if export:
        fmt = lambda a, b, c: f"{a:.3f} [{b:.3f}, {c:.3f}]"
        out = pd.DataFrame({
            "mediator": labs,
            "total_ci": [fmt(*r[:3]) for r in rows],
            "nie_ci": [fmt(*r[3:6]) if (r[11] == 1 or force) else "not identified" for r in rows],
            "nde_ci": [fmt(*r[6:9]) if (r[11] == 1 or force) else "--" for r in rows],
            "t_d": T.t_d.values, "signal": T.sshare.values, "breakdown": T.breakdown.values})
        for c in "total total_lo total_hi nie nie_lo nie_hi nde nde_lo nde_hi identified".split():
            out[c] = T[c].values
        out.to_csv(export, index=False)
    return T
