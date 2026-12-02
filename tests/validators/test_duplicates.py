import pandas as pd

from referee.validators import duplicates
from validator_helpers import assert_case


def test_duplicate_rows_except_id():
    s = assert_case("dup_rows", "duplicates.duplicate_rows", "samples.csv", rows=[8, 21], hint="data_leakage")
    assert "S008" in s.detail and "S021" in s.detail


def test_rows_shared_by_train_and_test():
    s = assert_case("dup_split", "duplicates.train_test_overlap", "test.csv", rows=[3, 8], hint="data_leakage")
    assert "train row 6" in s.detail


def test_repeated_discrete_answers_are_not_duplicates():
    df = pd.DataFrame({"q1": [1, 2, 3, 1, 2, 3] * 5, "q2": [5, 4, 4, 5, 4, 4] * 5})
    assert duplicates.check({"survey.csv": df}, {}) == []


def test_split_column_overlap():
    x = [0.11, 0.52, 0.93, 1.34, 1.75, 2.16, 2.57, 2.98, 3.39, 0.52, 3.8]
    z = [4.07, 1.93, 7.71, 0.35, 6.12, 3.38, 9.46, 2.84, 5.59, 1.93, 8.27]
    df = pd.DataFrame({"x": x, "z": z, "split": ["train"] * 9 + ["test"] * 2})
    out = duplicates.check({"all.csv": df}, {})
    assert [s.check for s in out] == ["duplicates.train_test_overlap"]
