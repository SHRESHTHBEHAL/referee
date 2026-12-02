import pandas as pd

from referee.validators import corrupt, tables
from validator_helpers import assert_case


def test_wrong_field_count():
    s = assert_case("corrupt_fields", "corrupt.field_count", "samples.csv", rows=[9, 22], hint="corrupt_input")
    assert "header has 4" in s.detail


def test_unparsable_numeric_cells():
    s = assert_case("corrupt_unparsable", "corrupt.unparsable", "samples.csv", column="mass_g", rows=[9, 26],
                    hint="corrupt_input")
    assert "4O.12" in s.detail


def test_sentinel_codes():
    assert_case("corrupt_sentinel", "corrupt.sentinel", "samples.csv", column="temp_c", rows=[6, 20],
                hint="corrupt_input")


def test_infinite_values():
    assert_case("corrupt_inf", "corrupt.nonfinite", "samples.csv", column="temp_c", rows=[15], hint="corrupt_input")


def test_negative_mass():
    s = assert_case("corrupt_negative", "corrupt.impossible_value", "samples.csv", column="mass_g", rows=[11],
                    hint="corrupt_input")
    assert "mass_g=-48.66" in s.detail


def test_missing_and_censored_values_are_not_corrupt():
    df = tables.parse_table("id,conc\n" + "\n".join(f"A{i},{v}" for i, v in enumerate(
        ["1.2", "NA", "<0.01", "", "3.4", "2.2", "ND", "1.9", "2.8", "3.1"])))
    assert corrupt.check({"a.csv": df}, {}) == []


def test_negative_growth_is_allowed():
    df = pd.DataFrame({"real_growth_pct": [2.1, -0.4, 3.3, 1.0, -2.2, 0.5, 1.7, 2.9, 1.1, 0.2]})
    assert corrupt.check({"g.csv": df}, {}) == []
