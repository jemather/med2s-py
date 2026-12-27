"""1.1.0 (2026-12-27): string columns are refused, not coerced (they became NaN and their rows were dropped)."""
import numpy as np
import pandas as pd
import pytest

from med2s import Med2sError, med2s, med2s_ci, med2s_diag
from test_errors_and_recovery import panel


def string_unit(df):
    d = df.copy()
    d["unit"] = "F" + d["unit"].astype(str)
    return d


@pytest.mark.parametrize("col", ["unit", "time", "Y", "M", "D"])
def test_med2s_refuses_string_column(col):
    d = panel(1, N=60)
    d[col] = d[col].astype(str)
    with pytest.raises(Med2sError, match=f"variable {col} is not numeric"):
        med2s(d, "Y", "M", ["unit", "time"], "D", cluster="time" if col == "unit" else "unit")


def test_refuses_letter_ids_that_used_to_drop_rows():
    d = string_unit(panel(1, N=60))
    with pytest.raises(Med2sError, match="variable unit is not numeric"):
        med2s(d, "Y", "M", ["unit", "time"], "D")
    with pytest.raises(Med2sError, match="variable unit is not numeric"):
        med2s_diag(d, "Y", "M", ["unit", "time"], "D", cluster="time")
    with pytest.raises(Med2sError, match="variable unit is not numeric"):
        med2s_ci(d, "Y", "M", ["unit", "time"], "D", cluster="time", reps=2, seed=1)


def test_refuses_string_x_covars_weights():
    d = panel(1, N=60)
    d["w"] = np.repeat(np.arange(1, 61), 12).astype(float)
    d["z"] = d["M"]
    for kw, col in [({"x": ["z"]}, "z"), ({"covars": ["z"]}, "z"), ({"weights": "w"}, "w")]:
        e = d.copy()
        e[col] = e[col].astype(str)
        with pytest.raises(Med2sError, match=f"variable {col} is not numeric"):
            med2s(e, "Y", "M", ["unit", "time"], "D", cluster="unit", **kw)


def test_encoded_ids_match_and_string_cluster_still_allowed():
    d = panel(2, N=80)
    s = string_unit(d)
    s["cl"] = s["unit"]
    s["unit"] = pd.factorize(s["unit"])[0]
    a = med2s(d, "Y", "M", ["unit", "time"], "D", cluster="unit")
    b = med2s(s, "Y", "M", ["unit", "time"], "D", cluster="cl")
    for k in ("total", "a", "b_dev", "dev_nie", "N"):
        assert a.r[k] == pytest.approx(b.r[k], rel=1e-12, abs=1e-14)


def test_bool_and_nullable_int_accepted():
    d = panel(3, N=60)
    e = d.copy()
    e["D"] = e["D"].astype(bool)
    e["unit"] = e["unit"].astype("Int64")
    a = med2s(d, "Y", "M", ["unit", "time"], "D", cluster="unit")
    b = med2s(e, "Y", "M", ["unit", "time"], "D", cluster="unit")
    assert a.r["dev_nie"] == pytest.approx(b.r["dev_nie"], rel=1e-12)
