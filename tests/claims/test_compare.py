from pathlib import Path

import pandas as pd
import pytest

from referee.claims.compare import head_to_head, paper_from_dict

PANEL = Path(__file__).resolve().parents[2] / "examples" / "claims" / "synthetic_panel.csv"
HIGH = [{"column": "debt_ratio_pct", "op": ">=", "value": 90}]
LEFT_OUT = [[{"column": "unit", "op": "in", "value": ["U04", "U06", "U07", "U10", "U12"]}]]


def paper(name, published, **spec):
    base = {"measure": "real_growth_pct", "where": HIGH, "group": "unit"}
    base.update(spec)
    return paper_from_dict({"paper": name, "sentence": f"{name} reports {published}", "published": published,
                            "source": "made up for the test", "outcome": spec.pop("outcome", "mean real growth"),
                            "unit": "percent per year", "spec": base})


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(PANEL)


def test_comparable_claims_walk_one_field_at_a_time(df):
    a = paper("Paper A", 0.8, weighting="groups", exclude=LEFT_OUT)
    b = paper("Paper B", 1.6)
    r = head_to_head(a, b, df)
    assert r["comparable"] is True and r["blocked"] == []
    assert r["a"]["rerun"] == pytest.approx(0.82, abs=0.005) and r["a"]["n_rows"] == 15
    assert r["b"]["rerun"] == pytest.approx(1.644, abs=0.001) and r["b"]["n_rows"] == 28
    labels = [s["label"] for s in r["steps"]]
    assert labels == ["Paper A's method", "use Paper B's exclude", "use Paper B's weighting"]
    assert r["steps"][1]["value"] == pytest.approx(1.584, abs=0.001)      # all units, still per-unit weighting
    assert r["steps"][-1]["value"] == pytest.approx(r["b"]["rerun"])
    assert sum(s["moved"] for s in r["steps"]) == pytest.approx(r["b"]["rerun"] - r["a"]["rerun"])
    assert r["summary"][0].startswith("The disagreement")


def test_different_outcome_blocks_and_gives_no_steps(df):
    a = paper("Paper A", 0.8)
    b = paper_from_dict({"paper": "Paper B", "sentence": "s", "published": 60.0, "source": "", "unit": "percent per year",
                         "outcome": "mean debt ratio", "spec": {"measure": "debt_ratio_pct"}})
    r = head_to_head(a, b, df)
    assert r["comparable"] is False and "different_outcome" in r["blocked"] and r["steps"] == []
    assert "do not have enough to compare" in r["summary"][0]


def test_different_unit_blocks(df):
    a = paper("Paper A", 0.8)
    b = paper_from_dict({"paper": "Paper B", "sentence": "s", "published": 0.016, "source": "", "unit": "fraction per year",
                         "outcome": "mean real growth", "spec": {"measure": "real_growth_pct"}})
    assert "different_unit" in head_to_head(a, b, df)["blocked"]


def test_missing_column_names_the_blocked_rerun(df):
    a = paper("Paper A", 0.8)
    b = paper("Paper B", 1.0, where=[{"column": "inflation_pct", "op": ">=", "value": 5}])
    r = head_to_head(a, b, df)
    assert r["comparable"] is False
    assert "Paper B: missing_column:inflation_pct" in r["blocked"]
    assert r["a"]["rerun"] is not None and r["b"]["rerun"] is None


def test_small_differences_from_rounded_published_figures_are_not_called_shrinking(df):
    a = paper("Paper A", 0.8, weighting="groups", exclude=LEFT_OUT)     # rerun 0.82
    b = paper("Paper B", 1.6)                                           # rerun 1.64
    assert head_to_head(a, b, df)["summary"][0].startswith("The disagreement is about the same on common data")
