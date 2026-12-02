import json
import sys
import types

import pytest

from referee.llm import MockLLM
from integrations.instruction import assemble
from referee.review import review, suspicion_to_finding
from referee.types import Draft, Suspicion, TaskInput, Verdict, from_json, to_json

from tests.test_gate import CLEAN, DUP_CHECK, DUP_REPAIR, EVIDENCE, FLAWED

KINDS = ["data_leakage", "unit_mismatch"]
SUSPICION = Suspicion(
    check="duplicates", file="readings.csv", location="rows 21, 22, 43",
    detail="readings.csv: 3 exact duplicate rows (sample_id S005, S014, S031)", hint_kind="data_leakage",
)
VALIDATOR_CELL = """
import pandas as pd

def check():
    df = pd.read_csv("readings.csv")
    n = int(df.duplicated().sum())
    print("exact duplicate rows:", n, sorted(df[df.duplicated()].sample_id))
    return n > 0
"""


@pytest.fixture
def validators(monkeypatch):
    """Stands in for referee.validators (written by another lane)."""
    fake = types.ModuleType("referee.validators")
    fake.suspicions = []
    fake.cells = {}
    fake.run_validators = lambda workdir: list(fake.suspicions)
    fake.cell_for = lambda s: fake.cells.get(s.check)
    monkeypatch.setitem(sys.modules, "referee.validators", fake)
    return fake


def _task(workdir):
    return TaskInput(workdir=workdir, prompt="Report the mean of value.",
                     answer_fields={"mean_value": "mean of value"}, allowed_issue_kinds=KINDS)


def _draft():
    return Draft(answers={"mean_value": 50.2044}, issues=[], abstain=False, confidence=0.9, notes="")


def _finish(*findings):
    return json.dumps({"action": "finish", "findings": list(findings)})


def _dup(corrected={"mean_value": 49.793}, repair=DUP_REPAIR, check=DUP_CHECK):
    return {"kind": "data_leakage", "evidence": EVIDENCE, "check_cell": check,
            "repair_cell": repair, "corrected_answers": corrected}


RUN_PROFILE = json.dumps({"action": "run", "purpose": "profile",
                          "code": "import pandas as pd\nprint(pd.read_csv('readings.csv').describe())\n"})
RUN_TEST = json.dumps({"action": "run", "purpose": "test",
                       "code": "import pandas as pd\nprint('MEAN', pd.read_csv('readings.csv').value.mean())\n"})


def _llm(*findings, **extra):
    """A skeptic that profiles, tests, then finishes; with findings it confirms them after the pre-flight run."""
    fin = json.dumps({"action": "finish", "findings": list(findings), **extra})
    return MockLLM([RUN_PROFILE, RUN_TEST, fin] + ([fin] if findings else []))


BOGUS = {
    "kind": "unit_mismatch",
    "evidence": "value column mixes units: 43 rows affected",
    "check_cell": "def check():\n    print('43 rows affected')\n    return True\n",
    "repair_cell": None,
    "corrected_answers": {"mean_value": 1.0},
}


def test_clean_fixture_gate_mode_passes(validators, tmp_path):
    out = tmp_path / "caps"
    v = review(_task(CLEAN), _draft(), llm=_llm(), mode="gate", out_dir=out)
    assert v.action == "pass"
    assert v.findings == [] and v.capsules == [] and v.corrected_answers is None
    assert not out.exists()


def test_clean_fixture_gate_overrides_an_insistent_model(validators, tmp_path):
    # The model reports two flaws on clean data; neither reproduces, so the verdict is "pass".
    v = review(_task(CLEAN), _draft(), llm=_llm(_dup(), BOGUS), mode="gate", out_dir=tmp_path / "c")
    assert v.action == "pass"
    assert v.findings == [] and v.capsules == []
    assert [d.reason for d in v.dropped] == ["check_failed", "check_reads_no_data"]


def test_flawed_fixture_revise_with_one_capsule(validators, tmp_path):
    out = tmp_path / "caps"
    v = review(_task(FLAWED), _draft(), llm=_llm(_dup(), BOGUS), mode="gate", out_dir=out)
    assert v.action == "revise"
    assert [f.kind for f in v.findings] == ["data_leakage"]
    assert v.corrected_answers == {"mean_value": 49.793}
    assert [p.name for p in v.capsules] == ["test_data_leakage_1.py"]
    assert v.capsules[0].is_file()
    assert [d.reason for d in v.dropped] == ["check_reads_no_data"]
    assert v.usage.calls == 4  # profile, test, finish, finish after the pre-flight run
    assert from_json(Verdict, json.loads(json.dumps(to_json(v)))) == v


def test_finding_without_corrected_answers_withholds(validators, tmp_path):
    v = review(_task(FLAWED), _draft(), llm=_llm(_dup(corrected=None)), mode="gate", out_dir=tmp_path)
    assert v.action == "withhold"
    assert len(v.findings) == 1 and len(v.capsules) == 1
    assert v.corrected_answers is None


def test_partial_corrected_answers_withhold(validators, tmp_path):
    v = review(_task(FLAWED), _draft(), llm=_llm(_dup(corrected={"other": 1})), mode="gate", out_dir=tmp_path)
    assert v.action == "withhold"


def test_conflicting_corrections_withhold(validators, tmp_path):
    a, b = _dup(), _dup(corrected={"mean_value": 12.0}, repair=None)
    v = review(_task(FLAWED), _draft(), llm=_llm(a, b), mode="gate", out_dir=tmp_path)
    assert len(v.findings) == 2
    assert v.action == "withhold" and v.corrected_answers is None


def test_gate_mode_without_out_dir_still_writes_capsules(validators):
    v = review(_task(FLAWED), _draft(), llm=_llm(_dup()), mode="gate")
    assert len(v.capsules) == 1 and v.capsules[0].is_file()
    assert FLAWED not in v.capsules[0].parents


def test_validators_mode_is_suspicions_only(validators):
    validators.suspicions = [SUSPICION]
    validators.cells = {"duplicates": VALIDATOR_CELL}
    llm = MockLLM([])
    v = review(_task(FLAWED), _draft(), llm=llm, mode="validators")
    assert v.action == "pass" and v.findings == [] and v.suspicions == [SUSPICION]
    assert llm.calls == [] and v.usage.calls == 0


def test_skeptic_mode_is_ungated(validators, tmp_path):
    validators.suspicions = [SUSPICION]
    validators.cells = {"duplicates": VALIDATOR_CELL}
    llm = _llm(_dup(), BOGUS)
    v = review(_task(CLEAN), _draft(), llm=llm, mode="skeptic", out_dir=tmp_path / "c")
    assert v.action == "revise"
    assert [f.kind for f in v.findings] == ["data_leakage", "unit_mismatch"]
    assert all(f.source == "skeptic" for f in v.findings)
    assert v.dropped == [] and v.capsules == []
    assert "3 exact duplicate rows" in llm.calls[0]["messages"][0]["content"]  # skeptic saw the suspicions

    v2 = review(_task(CLEAN), _draft(), llm=_llm(), mode="skeptic")
    assert v2.action == "pass" and v2.findings == []


def test_validator_finding_goes_through_the_gate(validators, tmp_path):
    validators.suspicions = [SUSPICION]
    validators.cells = {"duplicates": VALIDATOR_CELL}
    llm = _llm()
    v = review(_task(FLAWED), _draft(), llm=llm, mode="gate", out_dir=tmp_path / "f")
    assert [(f.kind, f.source) for f in v.findings] == [("data_leakage", "validator")]
    assert v.action == "withhold"  # a validator finding has no corrected answers
    assert len(v.capsules) == 1
    assert "3 exact duplicate rows" in llm.calls[0]["messages"][0]["content"]

    # The same suspicion raised (wrongly) on clean data does not survive the gate.
    v = review(_task(CLEAN), _draft(), llm=_llm(), mode="gate", out_dir=tmp_path / "c")
    assert v.action == "pass" and v.findings == []
    assert [(d.finding.source, d.reason) for d in v.dropped] == [("validator", "check_failed")]


def test_validator_finding_does_not_block_a_corrected_skeptic_finding_of_the_same_kind(validators, tmp_path):
    validators.suspicions = [SUSPICION]
    validators.cells = {"duplicates": VALIDATOR_CELL}
    v = review(_task(FLAWED), _draft(), llm=_llm(_dup()), mode="gate", out_dir=tmp_path)
    assert [f.source for f in v.findings] == ["skeptic", "validator"]
    assert v.action == "revise" and v.corrected_answers == {"mean_value": 49.793}


def test_validator_finding_with_disallowed_kind_is_ignored(validators, tmp_path):
    validators.suspicions = [Suspicion("duplicates", "readings.csv", "rows", SUSPICION.detail, "not_allowed")]
    validators.cells = {"duplicates": VALIDATOR_CELL}
    v = review(_task(FLAWED), _draft(), llm=_llm(), mode="gate", out_dir=tmp_path)
    assert v.action == "pass" and v.findings == [] and v.dropped == []


def test_suspicion_to_finding(validators):
    validators.cells = {"duplicates": VALIDATOR_CELL}
    f = suspicion_to_finding(SUSPICION)
    assert (f.source, f.kind, f.evidence, f.check_cell) == ("validator", "data_leakage", SUSPICION.detail, VALIDATOR_CELL)
    assert f.repair_cell is None and f.corrected_answers is None
    assert suspicion_to_finding(Suspicion("duplicates", "f", "l", "d", None)) is None   # no kind
    assert suspicion_to_finding(Suspicion("other", "f", "l", "d", "data_leakage")) is None  # no cell


def test_validator_crash_does_not_kill_review(validators):
    def boom(workdir):
        raise RuntimeError("validator bug")
    validators.run_validators = boom
    v = review(_task(CLEAN), _draft(), llm=_llm(), mode="gate")
    assert v.action == "pass" and v.suspicions == []


def test_malformed_model_output_means_pass(validators):
    v = review(_task(FLAWED), _draft(), llm=MockLLM(["nonsense", "more nonsense"]), mode="gate")
    assert v.action == "pass" and v.findings == []


def test_unknown_mode_raises(validators):
    with pytest.raises(ValueError):
        review(_task(CLEAN), _draft(), llm=MockLLM([]), mode="everything")


def _host_draft():
    return Draft(answers={"mean_value": 50.2044}, issues=[{"kind": "data_leakage", "evidence": "some rows look repeated"}],
                 abstain=False, confidence=0.9, notes="")


def test_host_issue_that_reproduces_is_kept_with_computed_evidence(validators, tmp_path):
    draft = _host_draft()
    llm = _llm({**_dup(corrected=None, repair=None), "host_issue": "H1"})
    v = review(_task(FLAWED), draft, llm=llm, mode="gate", out_dir=tmp_path)
    first = llm.calls[0]["messages"][0]["content"]
    assert "H1 [data_leakage]: some rows look repeated" in first
    assert [(f.kind, f.source) for f in v.findings] == [("data_leakage", "skeptic")]
    # The draft raised this itself and still answered: confirming it does not force a withhold.
    assert v.action == "revise" and v.corrected_answers == draft.answers
    sub = assemble(draft, v, "gate")
    assert sub["issues"] == [{"kind": "data_leakage", "evidence": EVIDENCE}]  # the skeptic's computed evidence
    assert sub["abstain"] is False and sub["answers"] == draft.answers


def test_host_issue_that_does_not_reproduce_is_dropped(validators, tmp_path):
    draft = _host_draft()
    # The skeptic tested it and says so.
    v = review(_task(CLEAN), draft, llm=_llm(not_reproduced=["H1"]), mode="gate", out_dir=tmp_path / "a")
    assert v.action == "pass" and v.findings == []
    assert assemble(draft, v, "gate")["issues"] == []
    # The skeptic insists, but its check does not reproduce on the data: the gate drops it.
    v = review(_task(CLEAN), draft, llm=_llm({**_dup(corrected=None), "host_issue": "H1"}), mode="gate",
               out_dir=tmp_path / "b")
    assert v.action == "pass" and v.findings == []
    assert [d.reason for d in v.dropped] == ["check_failed"]
    sub = assemble(draft, v, "gate")
    assert sub["issues"] == [] and sub["abstain"] is False


def test_kept_finding_of_another_kind_than_the_hosts_still_withholds(validators, tmp_path):
    draft = Draft(answers={"mean_value": 50.2044}, issues=[{"kind": "unit_mismatch", "evidence": "units?"}],
                  abstain=False, confidence=0.9, notes="")
    v = review(_task(FLAWED), draft, llm=_llm(_dup(corrected=None), not_reproduced=["H1"]), mode="gate", out_dir=tmp_path)
    assert [f.kind for f in v.findings] == ["data_leakage"] and v.action == "withhold"
    assert [i["kind"] for i in assemble(draft, v, "gate")["issues"]] == ["data_leakage"]
