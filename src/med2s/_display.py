"""Text helpers for the compact, estimation-table-style output (1.1.1).

They mirror the Stata package's display conventions (_med2s_trow): a
right-aligned label, a vertical rule, then each value in an 11-wide column in
a general format of about 7 significant digits (Stata's %9.0g, leading zero
dropped). Every line fits 78 columns.
"""
from __future__ import annotations

import math

WIDTH = 78


def _finite(v) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _drop0(s: str) -> str:
    """Stata style: 0.123 -> .123, -0.123 -> -.123."""
    if s.startswith("0."):
        return s[1:]
    if s.startswith("-0."):
        return "-" + s[2:]
    return s


def g(v, w: int = 9) -> str:
    """Stata's %w.0g, right-aligned in w: as many digits as fit in w - 1
    characters (plus a sign); '.' for missing."""
    if not _finite(v):
        return f"{'.':>{w}}"
    v = float(v)
    if v == 0:
        return f"{'0':>{w}}"
    a = abs(v)
    room = w - 1
    s = None
    if 1e-4 <= a < 10 ** room:
        intd = len(str(int(a))) if a >= 1 else 0
        dec = room - intd - (1 if a >= 1 else 0)
        for d in range(max(dec, 0), -1, -1):
            t = f"{a:.{d}f}"
            if "." in t:
                t = t.rstrip("0").rstrip(".")
            t = _drop0(t)
            if len(t) <= room:
                s = t
                break
    if s is None:
        for d in range(room, -1, -1):
            t = f"{a:.{d}e}"
            if len(t) <= room:
                s = t
                break
    return f"{('-' if v < 0 else '') + s:>{w}}"


def g3(v) -> str:
    """Stata's string(v, "%9.3g"), trimmed: three significant digits."""
    if not _finite(v):
        return "."
    return _drop0(f"{float(v):.3g}")


def f(v, w: int, d: int) -> str:
    """%w.df, '.' for missing."""
    return f"{v:{w}.{d}f}" if _finite(v) else f"{'.':>{w}}"


def fc(v, w: int = 10) -> str:
    """%w.0fc: integer with thousands separators."""
    return f"{float(v):>{w},.0f}" if _finite(v) else f"{'.':>{w}}"


def hline(kind: str = "+", left: int = 13) -> str:
    """A rule with a column mark at position left + 1 (78 wide)."""
    return "-" * left + kind + "-" * (WIDTH - left - 1)


def header(left: str, label: str = "", value: str = "") -> str:
    """'left' then, from column 49, 'label' and from column 67 '= value'."""
    if not label:
        return left
    return f"{left:<48}{label:<18}= {value:>10}"


def at(*parts) -> str:
    """Place text at 1-based columns: at((14, '|'), (18, 'Estimate'))."""
    s = ""
    for col, txt in parts:
        s = s.ljust(col - 1) + txt
    return s


def trow(label: str, vals, n=None, fmts=None) -> str:
    """One table row, as Stata's _med2s_trow: label, rule, values in 11-wide
    columns; n appends a count."""
    fmts = list(fmts or ["g"])
    s = f"{label:>12} |"
    for j, v in enumerate(vals):
        fm = fmts[min(j, len(fmts) - 1)]
        s += "  " + (g(v) if fm == "g" else f(v, 9, int(fm)))
    if n is not None:
        s += " " + fc(n)
    return s


def abbrev(s: str, n: int) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "~"


def fit(lines) -> str:
    """Join display lines; a note longer than 78 columns wraps at a word."""
    import textwrap
    out = []
    for ln in lines:
        for part in ln.split("\n"):
            part = part.rstrip()
            out += textwrap.wrap(part, WIDTH, break_on_hyphens=False) if len(part) > WIDTH else [part]
    return "\n".join(out)
