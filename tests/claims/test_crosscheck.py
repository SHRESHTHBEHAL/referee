import json
import shutil
from pathlib import Path

import pytest

from referee.claims.crosscheck import cross_check
from referee.llm import MockLLM
from referee.recompute import recompute_claim

PANEL = Path(__file__).resolve().parents[2] / "examples" / "claims" / "synthetic_panel.csv"
CLAIM = "Periods in which debt was at or above 90% of output saw average real growth of 0.8% per year."
SPEC = {"measure": "real_growth_pct", "where": [{"column": "debt_ratio_pct", "op": ">=", "value": 90}],
        "weighting": "rows", "group": "unit"}
CELL = '''import json
import pandas as pd
df = pd.read_csv("panel.csv")
hi = df[df["debt_ratio_pct"] >= 90]
print("__CLAIM__ " + json.dumps({"stated": 0.8, "recomputed": float(hi["real_growth_pct"].mean())}))
'''


@pytest.fixture
def data_dir(tmp_path):
    shutil.copy(PANEL, tmp_path / "panel.csv")
    return tmp_path


def test_agrees_and_stress_tests_the_weighting(data_dir):
    r = cross_check({"file": "panel.csv", "spec": SPEC}, data_dir, 0.8, 1.6439)
    assert r["status"] == "agrees" and r["calculator_value"] == pytest.approx(1.644, abs=0.001)
    assert [row["label"] for row in r["rows"]] == ["baseline", "every unit counts equally"]
    assert r["rows"][1]["value"] == pytest.approx(1.584, abs=0.001)
    assert "The gap from the stated +0.80 is 0.84 percentage points." in r["sentences"]


def test_disagrees_when_the_cell_does_not_do_what_its_description_says(data_dir):
    r = cross_check({"spec": {**SPEC, "weighting": "groups"}}, data_dir, 0.8, 1.6439)
    assert r["status"] == "disagrees"
    assert "does not do what its description says" in r["reason"]


def test_extra_changes_are_run_one_at_a_time(data_dir):
    left_out = [[{"column": "unit", "op": "in", "value": ["U04", "U06", "U07", "U10", "U12"]}]]
    r = cross_check({"spec": SPEC, "changes": [{"label": "leave five out", "set": {"exclude": left_out}},
                                               {"label": "junk"}, "not a dict"]}, data_dir, 0.8, 1.6439)
    assert [row["label"] for row in r["rows"]] == ["baseline", "every unit counts equally", "leave five out"]
    assert r["rows"][2]["n_rows"] == 15


def test_blocked_and_unavailable_never_raise(data_dir, tmp_path):
    assert cross_check({"spec": {**SPEC, "measure": "nope"}}, data_dir, 0.8, 1.0)["status"] == "blocked"
    assert cross_check(None, data_dir, 0.8, 1.0)["status"] == "unavailable"
    assert cross_check({"where": []}, data_dir, 0.8, 1.0)["status"] == "unavailable"
    assert cross_check({"spec": SPEC, "file": "../../etc/passwd"}, data_dir, 0.8, 1.0)["status"] == "unavailable"
    (data_dir / "second.csv").write_text("a\n1\n")
    assert "which data file" in cross_check({"spec": SPEC}, data_dir, 0.8, 1.0)["reason"]


def test_recompute_carries_the_second_opinion(data_dir):
    llm = MockLLM([json.dumps({"cell": CELL, "spec": {"file": "panel.csv", "spec": SPEC}}),
                   json.dumps({"variants": []})])
    rec = recompute_claim(data_dir, CLAIM, llm)
    assert rec.recomputed == pytest.approx(1.644, abs=0.001)
    assert rec.stress["status"] == "agrees"
    assert rec.stress["rows"][1]["label"] == "every unit counts equally"
    assert any("changes the estimate by 0.06 percentage points" in s for s in rec.stress["sentences"])


def test_recompute_reports_a_cell_that_contradicts_its_own_description(data_dir):
    llm = MockLLM([json.dumps({"cell": CELL, "spec": {"file": "panel.csv", "spec": {**SPEC, "weighting": "groups"}}}),
                   json.dumps({"variants": []})])
    rec = recompute_claim(data_dir, CLAIM, llm)
    assert rec.stress["status"] == "disagrees"


def test_recompute_without_a_description_is_unchanged(data_dir):
    llm = MockLLM([json.dumps({"cell": CELL}), json.dumps({"variants": []})])
    rec = recompute_claim(data_dir, CLAIM, llm)
    assert rec.stress is None and rec.recomputed == pytest.approx(1.644, abs=0.001)
