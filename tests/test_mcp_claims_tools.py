"""The deterministic claim tools an agent can call over MCP: referee_stress and referee_compare."""
import json
from pathlib import Path

import pytest

from referee import mcp_server
from referee.llm import MockLLM
from tests.test_mcp_server import Served, call

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "examples" / "claims" / "synthetic_panel.csv"
CLAIM = json.loads((ROOT / "examples" / "claims" / "synthetic_claim.json").read_text())
HIGH = [{"column": "debt_ratio_pct", "op": ">=", "value": 90}]


def paper(name, published, outcome="mean real growth", **spec):
    return {"paper": name, "sentence": "s", "published": published, "source": "test", "outcome": outcome,
            "unit": "percent per year", "spec": {"measure": "real_growth_pct", "where": HIGH, "group": "unit", **spec}}


def test_do_stress_returns_rows_and_sentences():
    out = mcp_server.do_stress(str(PANEL), json.dumps(CLAIM))
    assert out["rows"][0]["value"] == pytest.approx(1.644, abs=0.001)
    assert out["rows"][1]["label"] == "every unit counts equally"
    assert "No single change lands on the stated value." in out["sentences"]


def test_do_stress_never_raises():
    assert "error" in mcp_server.do_stress(str(PANEL), "not json")
    assert "error" in mcp_server.do_stress(str(PANEL), json.dumps({"changes": []}))
    assert "error" in mcp_server.do_stress(str(PANEL.with_name("missing.csv")), json.dumps(CLAIM))


def test_do_compare_reports_blocked_reasons():
    ok = mcp_server.do_compare(str(PANEL), paper("A", 0.8, weighting="groups"), paper("B", 1.6))
    assert ok["comparison"]["comparable"] is True and len(ok["comparison"]["steps"]) == 2
    blocked = mcp_server.do_compare(str(PANEL), paper("A", 0.8), paper("B", 60.0, outcome="mean debt ratio"))
    assert blocked["comparison"]["comparable"] is False
    assert "different_outcome" in blocked["comparison"]["blocked"]
    assert "error" in mcp_server.do_compare(str(PANEL), "{", "{")


def test_agent_can_call_both_tools_over_mcp_without_a_model():
    llm = MockLLM([])          # any model call would fail: these tools must not make one
    with Served(mcp_server.build_server(llm, mode="gate")) as srv:
        stress = json.loads(call(srv.url, "referee_stress", {"data_path": str(PANEL), "claim_json": json.dumps(CLAIM)}))
        cmp_ = json.loads(call(srv.url, "referee_compare", {
            "data_path": str(PANEL),
            "paper_a_json": json.dumps(paper("A", 0.8, weighting="groups")),
            "paper_b_json": json.dumps(paper("B", 1.6))}))
    assert stress["rows"][0]["n_rows"] == 28 and len(stress["sentences"]) >= 4
    assert cmp_["comparison"]["b"]["rerun"] == pytest.approx(1.644, abs=0.001)
    assert llm.calls == []
