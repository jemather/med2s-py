"""med2s_sens and med2s_report against Stata 1.0.0, run on Stata's own draws
(exported to the shared CSV layout by tests/stata/stata_sens_reference.do). Panels 1 and 4 have no
treatment-induced mediator variance: sens must refuse them, report must mark
them not identified."""
import numpy as np
import pandas as pd
import pytest

from med2s import Med2sError, med2s_ci, med2s_report, med2s_sens

OPTS = [dict(), dict(pi=(0, 0.3)), dict(share=(0, 0.25, 0.5, 1), level=80), dict(force=True)]


def _close(v, pv, tol=1e-10):
    if np.isnan(v):
        return np.isnan(pv)
    return abs(pv - v) <= tol * max(1.0, abs(v))


@pytest.fixture(scope="module")
def st(data_dir):
    return pd.read_csv(data_dir / "stata_sens.csv", na_values=["."], skipinitialspace=True)


@pytest.mark.parametrize("f", ["draws_p1", "draws_p2", "draws_p4", "draws_ex"])
@pytest.mark.parametrize("s", range(1, len(OPTS) + 1))
def test_sens_matches_stata(f, s, st, data_dir):
    ref = st[(st.file == f) & (st.spec == s)]
    if (ref.mat == "rc").any():
        with pytest.raises(Med2sError, match="undefined"):
            med2s_sens(data_dir / f"{f}.csv", **OPTS[s - 1])
        return
    r = med2s_sens(data_dir / f"{f}.csv", **OPTS[s - 1])
    for _, row in ref.iterrows():
        if row.mat == "sens":
            pv = r.table.iloc[int(row.row) - 1, int(row.col) - 1]
        elif row.mat == "breakdown":
            pv = r.breakdown.iloc[int(row.row) - 1, int(row.col) - 1]
        else:
            pv = r.r[row.mat]
        assert _close(row.value, pv), (row.mat, row.row, row.col, row.value, pv)


def test_report_matches_stata(st, data_dir):
    files = [data_dir / f"draws_{x}.csv" for x in ("p1", "p2", "p4", "ex")]
    T = med2s_report(files, labels=["p1", "p2", "p4", "ex"], level=90)
    for _, row in st[(st.file == "report") & (st.spec == 1)].iterrows():
        assert _close(row.value, T.iloc[int(row.row) - 1, int(row.col) - 1]), (row.row, row.col)
    assert list(T.identified) == [0, 1, 0, 1]
    with pytest.raises(Med2sError):
        med2s_report(files[:1], force=True)


def test_python_draws_roundtrip(tmp_path, data_dir):
    """Python's own draws, saved and reloaded, give the same sensitivity."""
    df = pd.read_csv(data_dir / "med2s_example.csv")
    ci = med2s_ci(df, "y", "m", ["unit", "year"], "d", cluster="state", reps=40, seed=3)
    a = med2s_sens(ci)
    path = tmp_path / "draws.csv"
    ci.save_draws(path)
    b = med2s_sens(path)
    pd.testing.assert_frame_equal(a.table, b.table)
    T = med2s_report([ci, path], labels=["obj", "file"])
    assert T.loc["obj"].equals(T.loc["file"])
