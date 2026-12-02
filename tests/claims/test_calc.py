from pathlib import Path

import pandas as pd
import pytest

from referee.claims.calc import ClaimSpec, compute, spec_from_dict, spec_to_dict

PANEL = Path(__file__).resolve().parents[2] / "examples" / "claims" / "synthetic_panel.csv"
HIGH_DEBT = ({"column": "debt_ratio_pct", "op": ">=", "value": 90},)
LEFT_OUT = ["U04", "U06", "U07", "U10", "U12"]


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(PANEL)


def spec(**kw):
    base = {"measure": "real_growth_pct", "where": list(HIGH_DEBT), "group": "unit"}
    base.update(kw)
    return spec_from_dict(base)


def test_rows_weighting(df):
    r = compute(spec(), df)
    assert r.blocked is None
    assert r.value == pytest.approx(1.644, abs=0.001)
    assert (r.n_rows, r.n_groups) == (28, 11)


def test_groups_weighting(df):
    r = compute(spec(weighting="groups"), df)
    assert r.value == pytest.approx(1.584, abs=0.001)
    assert (r.n_rows, r.n_groups) == (28, 11)


def test_groups_weighting_with_five_units_left_out(df):
    r = compute(spec(weighting="groups", exclude=[[{"column": "unit", "op": "in", "value": LEFT_OUT}]]), df)
    assert r.value == pytest.approx(0.82, abs=0.005)
    assert (r.n_rows, r.n_groups) == (15, 6)


def test_exclude_needs_every_condition_in_a_list(df):
    one_row = [[{"column": "unit", "op": "==", "value": "U05"}, {"column": "period", "op": "==", "value": 3}]]
    r = compute(spec(exclude=one_row), df)
    assert r.n_rows == 27


def test_missing_column_blocks(df):
    r = compute(spec(measure="nope"), df)
    assert (r.value, r.blocked) == (None, "missing_column:nope")


def test_missing_filter_column_blocks(df):
    r = compute(spec(where=[{"column": "gone", "op": ">=", "value": 1}]), df)
    assert r.blocked == "missing_column:gone"


def test_no_rows_blocks(df):
    r = compute(spec(where=[{"column": "debt_ratio_pct", "op": ">", "value": 10_000}]), df)
    assert (r.value, r.blocked) == (None, "no_rows")


def test_groups_without_group_blocks(df):
    r = compute(spec(weighting="groups", group=None), df)
    assert r.blocked == "group_required"


def test_unknown_weighting_and_op_block_instead_of_raising(df):
    assert compute(spec(weighting="median"), df).blocked == "bad_spec:weighting=median"
    assert compute(spec(where=[{"column": "period", "op": "~", "value": 1}]), df).blocked == "bad_spec:op=~"


def test_roundtrip_and_equality():
    s = spec(weighting="groups", exclude=[[{"column": "unit", "op": "in", "value": LEFT_OUT}]], label="x")
    assert spec_from_dict(spec_to_dict(s)) == s
    assert isinstance(s, ClaimSpec) and hash(s) == hash(spec_from_dict(spec_to_dict(s)))


@pytest.mark.parametrize("op,value,expected", [
    (">=", 3, 2), (">", 3, 1), ("<=", 2, 2), ("<", 2, 1), ("==", 2, 1), ("!=", 2, 3),
    ("in", [1, 4], 2), ("not_in", [1, 4], 2),
])
def test_every_op(op, value, expected):
    small = pd.DataFrame({"k": [1, 2, 3, 4], "v": [10.0, 20.0, 30.0, 40.0]})
    r = compute(spec_from_dict({"measure": "v", "where": [{"column": "k", "op": op, "value": value}]}), small)
    assert r.n_rows == expected


def test_non_numeric_measure_rows_are_not_counted():
    small = pd.DataFrame({"v": [1.0, "bad", 3.0]})
    r = compute(spec_from_dict({"measure": "v"}), small)
    assert (r.value, r.n_rows) == (2.0, 2)
