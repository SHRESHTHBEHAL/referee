"""Claim checks: save, re-run, drift, block, generated pytest file, command exit codes. No model."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from referee.claims.check import main, write_pytest
from referee.claims.checks import run_check, save_check, sha256_of

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "examples" / "claims" / "synthetic_panel.csv"
SAVED = ROOT / "claims" / "synthetic-high-debt-growth.json"
SPEC = {"measure": "real_growth_pct",
        "where": [{"column": "debt_ratio_pct", "op": ">=", "value": 90}],
        "weighting": "rows"}
SENTENCE = "periods at or above 90% debt saw average real growth of 0.8% per year."


@pytest.fixture
def panel(tmp_path):
    p = tmp_path / "panel.csv"
    shutil.copy(PANEL, p)
    return p


@pytest.fixture
def saved(tmp_path, panel):
    return save_check("synthetic-high-debt-growth", SENTENCE, "examples/claims/synthetic_claim.json",
                      0.8, SPEC, panel, out_dir=tmp_path / "claims")


def test_save_writes_expected_and_sha(saved, panel):
    check = json.loads(saved.read_text())
    assert saved.name == "synthetic-high-debt-growth.json"
    assert check["expected"] == pytest.approx(1.644, abs=5e-4)
    assert check["n_rows"] == 28
    assert check["stated"] == 0.8 and check["tolerance"] == 0.05
    assert check["data"]["sha256"] == sha256_of(panel)
    assert check["saved_at"].endswith("Z")


def test_save_then_run_matches_and_claim_does_not_hold(saved):
    r = run_check(saved)
    assert r["status"] == "matches"
    assert r["claim_holds"] is False
    assert r["data_changed"] is False
    assert "stated +0.80 | data says +1.64 | gap +0.84" in r["claim_message"]


def test_claim_holds_when_stated_matches_data(tmp_path, panel):
    path = save_check("honest", SENTENCE, "", 1.64, SPEC, panel, out_dir=tmp_path / "c")
    assert run_check(path)["claim_holds"] is True


def test_changed_value_drifts(saved, panel):
    df = pd.read_csv(panel)
    row = df.index[df.debt_ratio_pct >= 90][0]
    df.loc[row, "real_growth_pct"] -= 28 * 0.12      # moves the 28-row mean by 0.12
    df.to_csv(panel, index=False)
    r = run_check(saved)
    assert r["status"] == "drifted"
    assert r["data_changed"] is True
    assert r["recomputed"] == pytest.approx(r["expected"] - 0.12, abs=1e-6)
    assert r["difference"] == pytest.approx(-0.12, abs=1e-6)
    assert r["message"] == ("synthetic-high-debt-growth: expected 1.64, the data now produces 1.52. "
                            "That exceeds the allowed difference of 0.05.")


def test_change_within_tolerance_still_matches_but_data_changed(saved, panel):
    df = pd.read_csv(panel)
    row = df.index[df.debt_ratio_pct >= 90][0]
    df.loc[row, "real_growth_pct"] += 28 * 0.01
    df.to_csv(panel, index=False)
    r = run_check(saved)
    assert r["status"] == "matches" and r["data_changed"] is True


def test_deleted_data_is_blocked(saved, panel):
    panel.unlink()
    r = run_check(saved)
    assert r["status"] == "blocked"
    assert r["blocked"].startswith("missing_file:")
    assert r["claim_holds"] is None


def test_missing_column_is_blocked(saved, panel):
    pd.read_csv(panel).drop(columns=["real_growth_pct"]).to_csv(panel, index=False)
    r = run_check(saved)
    assert r["status"] == "blocked"
    assert r["blocked"] == "missing_column:real_growth_pct"


def test_no_rows_is_blocked(saved, panel):
    df = pd.read_csv(panel)
    df[df.debt_ratio_pct < 90].to_csv(panel, index=False)
    assert run_check(saved)["blocked"] == "no_rows"


def test_save_refuses_a_blocked_calculation(tmp_path, panel):
    with pytest.raises(ValueError, match="missing_column:nope"):
        save_check("x", "s", "", 0.0, {**SPEC, "measure": "nope"}, panel, out_dir=tmp_path)


def test_crlf_and_lf_hash_the_same(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_bytes(b"x,y\n1,2\n")
    b.write_bytes(b"x,y\r\n1,2\r\n")
    assert sha256_of(a) == sha256_of(b)


def test_generated_pytest_one_pass_one_fail(saved, tmp_path):
    out = write_pytest(saved, tmp_path / "generated")
    proc = subprocess.run([sys.executable, "-m", "pytest", str(out), "-q", "-p", "no:cacheprovider",
                           "--rootdir", str(out.parent)],
                          capture_output=True, text=True, cwd=tmp_path)
    text = proc.stdout + proc.stderr
    assert proc.returncode == 1, text
    assert "1 failed, 1 passed" in text
    assert "FAILED" in text and "test_stated_claim_holds" in text
    assert "stated +0.80 | data says +1.64 | gap +0.84" in text


def test_command_exit_codes(tmp_path, panel, saved, capsys):
    folder = saved.parent
    assert main(["run", str(folder)]) == 0
    assert "matches" in capsys.readouterr().out

    drifted = tmp_path / "drifted.csv"
    df = pd.read_csv(panel)
    df.loc[df.debt_ratio_pct >= 90, "real_growth_pct"] += 1.0
    df.to_csv(drifted, index=False)
    check = json.loads(saved.read_text())
    check["id"], check["data"]["path"] = "drifted-copy", drifted.as_posix()
    (folder / "drifted-copy.json").write_text(json.dumps(check))
    assert main(["run", str(folder)]) == 1
    assert "drifted" in capsys.readouterr().out

    panel.unlink()
    assert main(["run", str(folder)]) == 2
    assert "blocked" in capsys.readouterr().out


def test_command_save_and_pytest(tmp_path, panel, capsys):
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps(SPEC))
    out = tmp_path / "c"
    assert main(["save", "--id", "cli", "--sentence", SENTENCE, "--stated", "0.8",
                 "--spec", str(spec_file), "--data", str(panel), "--out", str(out)]) == 0
    assert "expected 1.644 from 28 rows" in capsys.readouterr().out
    assert main(["pytest", str(out / "cli.json"), "--out", str(tmp_path / "g")]) == 0
    assert (tmp_path / "g" / "test_claim_cli.py").exists()


def test_empty_folder_is_not_a_pass(tmp_path):
    assert main(["run", str(tmp_path)]) == 2


def test_committed_check_matches():
    """The check CI runs: it must match on main. The claim not holding is reported, not a failure."""
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        r = run_check(SAVED)
    finally:
        os.chdir(cwd)
    assert r["status"] == "matches"
    assert r["claim_holds"] is False
    assert r["data_changed"] is False


def test_workflow_is_valid_and_short():
    path = ROOT / ".github" / "workflows" / "claims.yml"
    text = path.read_text()
    assert len(text.strip().splitlines()) < 25
    wf = yaml.safe_load(text)
    on = wf.get("on", wf.get(True))       # YAML 1.1 reads a bare `on` key as True
    assert "pull_request" in on and on["push"]["branches"] == ["main"]
    assert "secrets." not in text
    runs = [s.get("run", "") for s in wf["jobs"]["claims"]["steps"]]
    assert "uv run python -m referee.claims.check run claims/" in runs
