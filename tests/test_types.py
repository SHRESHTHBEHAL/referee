import json
from pathlib import Path

from referee.types import (
    Draft,
    Finding,
    GateResult,
    Suspicion,
    TaskInput,
    Usage,
    Verdict,
    from_json,
    to_json,
)


def _finding(n: int = 0) -> Finding:
    return Finding(
        kind="unit_mismatch",
        evidence=f"row {n} value 1200 vs 1.2",
        check_cell="def check():\n    return True\n",
        repair_cell=None,
        corrected_answers={"x": 1.2},
        source="skeptic",
    )


def test_verdict_roundtrip():
    usage = Usage(input_tokens=10, output_tokens=5, cost_usd=0.01, latency_s=1.5, calls=2)
    sus = Suspicion(check="units", file="a.csv", location="col v", detail="x1000", hint_kind=None)
    gr = GateResult(finding=_finding(1), kept=False, reason="check_failed", stdout="out")
    verdict = Verdict(
        action="revise",
        findings=[_finding(0)],
        dropped=[gr],
        suspicions=[sus],
        capsules=[Path("/tmp/caps/test_unit_mismatch_0.py")],
        corrected_answers={"x": 1.2},
        usage=usage,
    )
    d = to_json(verdict)
    # JSON-safe: survives a real dump/load cycle
    d2 = json.loads(json.dumps(d))
    assert d2["capsules"] == ["/tmp/caps/test_unit_mismatch_0.py"]
    back = from_json(Verdict, d2)
    assert back == verdict
    assert isinstance(back.capsules[0], Path)
    assert isinstance(back.findings[0], Finding)
    assert isinstance(back.dropped[0].finding, Finding)
    assert isinstance(back.usage, Usage)

    task = TaskInput(
        workdir=Path("/tmp/w"), prompt="p", answer_fields={"x": "float"}, allowed_issue_kinds=["unit_mismatch"]
    )
    td = json.loads(json.dumps(to_json(task)))
    assert td["workdir"] == "/tmp/w"
    assert from_json(TaskInput, td) == task

    draft = Draft(answers={"x": 1}, issues=[{"kind": "k", "evidence": "e"}], abstain=False, confidence=0.7, notes="n")
    assert from_json(Draft, json.loads(json.dumps(to_json(draft)))) == draft

    for obj in (usage, sus, gr, _finding(2)):
        assert from_json(type(obj), json.loads(json.dumps(to_json(obj)))) == obj
