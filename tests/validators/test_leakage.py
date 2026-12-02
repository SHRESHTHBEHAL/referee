import numpy as np
import pandas as pd

from referee.validators import leakage
from validator_helpers import assert_case


def test_feature_equal_to_outcome_up_to_noise():
    s = assert_case("leak", "leakage.feature_equals_target", "cohort.csv", column="followup_score",
                    hint="data_leakage")
    assert "'outcome'" in s.detail and "r=1.000" in s.detail


def test_strong_linear_predictor_of_continuous_outcome_is_not_leakage():
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 10, 50)
    df = pd.DataFrame({"dose": x.round(3), "outcome": (3 * x + 1 + rng.normal(0, 0.1, 50)).round(3)})
    assert leakage.check({"d.csv": df}, {}) == []


def test_binary_label_copy_is_leakage():
    y = np.array([0, 1] * 15)
    df = pd.DataFrame({"x": np.where(y == 1, 1.0, 0.0) + 0.001 * np.arange(30), "label": y})
    out = leakage.check({"d.csv": df}, {})
    assert [s.check for s in out] == ["leakage.feature_equals_target"]
