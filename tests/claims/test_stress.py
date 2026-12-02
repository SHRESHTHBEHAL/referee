import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from referee.claims.calc import spec_from_dict
from referee.claims.stress import explain, one_at_a_time

ROOT = Path(__file__).resolve().parents[2]
CLAIM = ROOT / "examples" / "claims" / "synthetic_claim.json"
PANEL = ROOT / "examples" / "claims" / "synthetic_panel.csv"


@pytest.fixture(scope="module")
def run():
    claim = json.loads(CLAIM.read_text())
    df = pd.read_csv(PANEL)
    return claim, one_at_a_time(spec_from_dict(claim["spec"]), claim["changes"], df)


def test_baseline_is_row_zero(run):
    _, rows = run
    assert rows[0]["value"] == pytest.approx(1.644, abs=0.001)
    assert rows[0]["diff_from_base"] == 0.0 and rows[0]["n_rows"] == 28


def test_each_change_is_applied_alone(run):
    _, rows = run
    weighting, left_out = rows[1], rows[2]
    assert weighting["value"] == pytest.approx(1.584, abs=0.001)
    assert weighting["diff_from_base"] == pytest.approx(-0.06, abs=0.005)
    # leaving units out with ROWS weighting: the weighting change above must not leak into this row
    assert left_out["n_rows"] == 15
    assert left_out["value"] != pytest.approx(0.82, abs=0.005)


def test_sign_change_is_reported():
    df = pd.DataFrame({"g": ["a", "a", "a", "b"], "v": [1.0, 1.0, 1.0, -9.0]})
    rows = one_at_a_time(spec_from_dict({"measure": "v", "group": "g"}),
                         [{"label": "groups", "set": {"weighting": "groups"}}], df)
    assert rows[0]["value"] == pytest.approx(-1.5) and rows[1]["value"] == pytest.approx(-4.0)
    assert rows[1]["sign_changed"] is False
    rows = one_at_a_time(spec_from_dict({"measure": "v", "group": "g"}),
                         [{"label": "drop b", "set": {"exclude": [[{"column": "g", "op": "==", "value": "b"}]]}}], df)
    assert rows[1]["value"] == pytest.approx(1.0) and rows[1]["sign_changed"] is True
    assert any("sign changes from negative to positive" in s for s in explain(rows))


def test_blocked_change_is_reported_not_raised(run):
    claim, _ = run
    rows = one_at_a_time(spec_from_dict(claim["spec"]), [{"label": "bad", "set": {"measure": "nope"}}],
                         pd.read_csv(PANEL))
    assert rows[1]["value"] is None and rows[1]["blocked"] == "missing_column:nope"
    assert any("could not be computed (missing_column:nope)" in s for s in explain(rows))


def test_sentences_come_from_the_numbers(run):
    claim, rows = run
    text = explain(rows, claim["stated"])
    assert any("every unit counts equally: changes the estimate by 0.06 percentage points" in s
               and "The sign stays positive." in s for s in text)
    assert "The gap from the stated +0.80 is 0.84 percentage points." in text
    # no single change reaches the stated value on this data, and the text must say so
    assert "No single change lands on the stated value." in text


def test_command_prints_table_and_sentences():
    out = subprocess.run([sys.executable, "-m", "referee.claims.stress", str(CLAIM), str(PANEL)],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "+1.64" in out.stdout and "every unit counts equally" in out.stdout
    assert "The gap from the stated +0.80 is 0.84 percentage points." in out.stdout


def test_a_two_field_change_is_marked_combined_and_never_called_a_single_change():
    df = pd.read_csv(PANEL)
    base = spec_from_dict(json.loads(CLAIM.read_text())["spec"])
    left_out = [[{"column": "unit", "op": "in", "value": ["U04", "U06", "U07", "U10", "U12"]}]]
    rows = one_at_a_time(base, [{"label": "both", "set": {"weighting": "groups", "exclude": left_out}}], df)
    assert rows[1]["combined"] is True and rows[1]["value"] == pytest.approx(0.82, abs=0.005)
    text = explain(rows, 0.8)
    assert "No single change lands on the stated value." in text
    assert any(s.startswith('The closest combination is "both": +0.82, 0.02 points') for s in text)
