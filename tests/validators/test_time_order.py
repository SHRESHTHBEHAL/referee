import pandas as pd

from referee.validators import time_order
from validator_helpers import assert_case


def test_out_of_order_rows():
    s = assert_case("time_unsorted", "time_order.out_of_order", "readings.csv", column="date", rows=[17, 31],
                    hint="future_leakage")
    assert "2024-01-16" in s.detail


def test_training_rows_after_test_start():
    s = assert_case("time_split", "time_order.train_after_test", "test.csv", column="week", rows=[46, 47, 48],
                    hint="future_leakage")
    assert "train.csv" in s.detail and "2023-11-13" in s.detail


def test_feature_named_after_target():
    assert_case("time_future", "time_order.future_feature", "features.csv", column="next_month_sales",
                hint="future_leakage")


def test_panel_resets_are_not_out_of_order():
    rows = [{"unit": u, "period": p, "y": float(p)} for u in ("A", "B", "C") for p in range(1, 11)]
    assert time_order.check({"panel.csv": pd.DataFrame(rows)}, {}) == []


def test_random_split_with_dates_is_not_temporal_leakage():
    import numpy as np

    rng = np.random.default_rng(1)
    dates = pd.date_range("2020-01-01", periods=60, freq="D").strftime("%Y-%m-%d").to_numpy().copy()
    rng.shuffle(dates)
    full = pd.DataFrame({"date": dates, "x": rng.normal(size=60).round(3)})
    tables = {"train.csv": full.iloc[:45].reset_index(drop=True), "test.csv": full.iloc[45:].reset_index(drop=True)}
    assert time_order.check(tables, {}) == []
