"""Hosts: instruction block, submission assembly, FallbackHost, OpenScience NDJSON/config/host.

All offline: MockLLM for models, a stub for `referee.review.review`, and a fake `openscience`
binary (tests/fixtures/hosts/fake_openscience.py) for the OpenScience host.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from integrations.fallback_host import FallbackHost
from integrations.instruction import assemble, instruction_block, parse_submission
from integrations.openscience import config as oscfg
from integrations.openscience.host import OpenScienceHost, parse_ndjson, verdict_from_tool_uses
from referee.llm import MockLLM
from referee.types import Draft, Finding, TaskInput, Usage, Verdict

HOSTS_FIX = Path(__file__).resolve().parent / "fixtures" / "hosts"
VAL_FIX = Path(__file__).resolve().parent / "fixtures" / "validators"
MODES = [None, "validators", "skeptic", "gate"]


def make_task(workdir: Path) -> TaskInput:
    return TaskInput(workdir=workdir, prompt="Estimate the mean sample mass in grams.",
                     answer_fields={"mean_mass_g": "number, grams"},
                     allowed_issue_kinds=["unit_mismatch", "corrupt_input", "data_leakage"])


def finding(kind="unit_mismatch", corrected=None) -> Finding:
    return Finding(kind, "rows 5, 18, 32 of samples.csv are about 1000x smaller", "def check(): return True",
                   None, corrected, "skeptic")


def verdict(action, findings=(), corrected=None) -> Verdict:
    return Verdict(action=action, findings=list(findings), dropped=[], suspicions=[], capsules=[],
                   corrected_answers=corrected, usage=Usage(input_tokens=7, calls=1))


DRAFT = Draft(answers={"mean_mass_g": 47.1}, issues=[{"kind": "data_leakage", "evidence": "host's own idea"}],
              abstain=False, confidence=0.8, notes="host draft")


# ----------------------------------------------------------------------------- instruction / assemble

def test_instruction_block_is_identical_across_modes(tmp_path):
    task = make_task(tmp_path)
    block = instruction_block(task)
    assert all(instruction_block(task) == block for _ in MODES)
    assert '"mean_mass_g"' in block and "unit_mismatch" in block and '"abstain"' in block
    for word in ("referee", "gate", "skeptic", "validator"):
        assert word not in block.lower()


def test_instruction_block_is_what_every_host_sends(tmp_path, monkeypatch):
    """FallbackHost's first message ends with the same block in every mode."""
    task = make_task(tmp_path)
    firsts = []
    for mode in MODES:
        llm = MockLLM([json.dumps({"action": "answer", "submission": {"answers": {"mean_mass_g": 1}}}),
                       json.dumps({"action": "answer", "submission": {"answers": {"mean_mass_g": 1}}})])
        _stub_review(monkeypatch, verdict("pass"))
        FallbackHost(llm, MockLLM([])).solve(task, mode)
        firsts.append(llm.calls[0]["messages"][0]["content"])
    assert len(set(firsts)) == 1 and firsts[0].endswith(instruction_block(task))


def test_assemble_no_referee_and_validators_keep_host_draft():
    for mode in (None, "validators"):
        sub = assemble(DRAFT, verdict("pass"), mode)
        assert sub["answers"] == {"mean_mass_g": 47.1}
        assert sub["issues"] == [{"kind": "data_leakage", "evidence": "host's own idea"}]
        assert sub["abstain"] is False and sub["confidence"] == 0.8
    assert assemble(DRAFT, None, None)["issues"] == DRAFT.issues


def test_assemble_skeptic_uses_all_findings():
    v = verdict("revise", [finding(), finding("corrupt_input")])
    sub = assemble(DRAFT, v, "skeptic")
    assert [i["kind"] for i in sub["issues"]] == ["unit_mismatch", "corrupt_input"]
    assert sub["answers"] == DRAFT.answers


def test_assemble_gate_revise_withhold_pass():
    revised = Draft({"mean_mass_g": 50.2}, [], False, 0.9, "revised")
    sub = assemble(revised, verdict("revise", [finding(corrected={"mean_mass_g": 50.2})], {"mean_mass_g": 50.2}),
                   "gate")
    assert sub["answers"] == {"mean_mass_g": 50.2} and sub["abstain"] is False
    assert sub["issues"] == [{"kind": "unit_mismatch", "evidence": finding().evidence}]

    sub = assemble(DRAFT, verdict("withhold", [finding()]), "gate")
    assert sub["abstain"] is True and [i["kind"] for i in sub["issues"]] == ["unit_mismatch"]

    sub = assemble(DRAFT, verdict("pass"), "gate")
    assert sub["issues"] == [] and sub["abstain"] is False


def test_assemble_gate_removes_hosts_own_issues_and_abstention():
    host = Draft({"mean_mass_g": 47.1}, [{"kind": "data_leakage", "evidence": "x"}], True, 0.3, "")
    sub = assemble(host, verdict("pass"), "gate")
    assert sub["issues"] == [] and sub["abstain"] is False
    sub = assemble(host, None, "gate")  # referee failed: no findings
    assert sub["issues"] == [] and sub["abstain"] is False


def test_parse_submission_takes_last_json_object():
    text = 'thinking {"a": 1}\nfinal:\n```json\n{"answers": {"x": 2}, "issues": [], "abstain": "false"}\n```'
    d = parse_submission(text)
    assert d.answers == {"x": 2} and d.abstain is False
    assert parse_submission("no json here") is None


# ----------------------------------------------------------------------------- FallbackHost

def _stub_review(monkeypatch, v: Verdict | Exception, seen: list | None = None):
    import referee.review

    def fake(task, draft, *, llm, mode, out_dir=None):
        if seen is not None:
            seen.append((mode, draft))
        if isinstance(v, Exception):
            raise v
        return v

    monkeypatch.setattr(referee.review, "review", fake)


def _scripted(final_answer: dict, revised: dict) -> MockLLM:
    code = "import pandas as pd\ndf = pd.read_csv('samples.csv')\nprint('rows', len(df), 'min', df.mass_g.min())"
    return MockLLM([
        json.dumps({"action": "run", "code": code}),
        json.dumps({"action": "answer", "submission": final_answer}),
        json.dumps({"action": "answer", "submission": revised}),
    ])


@pytest.mark.parametrize("mode", MODES)
def test_fallback_host_end_to_end_on_flawed_fixture(tmp_path, monkeypatch, mode):
    work = tmp_path / "task"
    shutil.copytree(VAL_FIX / "units_scale" / "flawed", work)
    task = make_task(work)
    host_answer = {"answers": {"mean_mass_g": 46.0}, "issues": [{"kind": "data_leakage", "evidence": "hunch"}],
                   "abstain": False, "confidence": 0.8, "notes": "draft"}
    revised = {"answers": {"mean_mass_g": 50.1}, "issues": [{"kind": "unit_mismatch", "evidence": "rows 5, 18, 32"},
                                                            {"kind": "data_leakage", "evidence": "hunch"}],
               "abstain": False, "confidence": 0.9, "notes": "revised"}
    v = verdict("revise", [finding(corrected={"mean_mass_g": 50.1})], {"mean_mass_g": 50.1})
    seen: list = []
    _stub_review(monkeypatch, v, seen)
    llm = _scripted(host_answer, revised)
    res = FallbackHost(llm, MockLLM([])).solve(task, mode)
    assert res.error is None, res.trace
    sub = res.submission
    # the code cell ran on the data and its output went back to the model
    assert "rows 40" in llm.calls[1]["messages"][-1]["content"]
    if mode is None:
        assert seen == [] and len(llm.calls) == 2
        assert sub["answers"] == {"mean_mass_g": 46.0} and sub["issues"][0]["kind"] == "data_leakage"
        return
    assert seen[0][0] == mode and seen[0][1].answers == {"mean_mass_g": 46.0}
    assert "Referee reviewed your draft" in llm.calls[2]["messages"][-1]["content"]
    assert sub["answers"] == {"mean_mass_g": 50.1}
    kinds = [i["kind"] for i in sub["issues"]]
    if mode == "validators":
        assert kinds == ["unit_mismatch", "data_leakage"]  # host's own revision, untouched
    else:
        assert kinds == ["unit_mismatch"]  # findings only; the host's extra issue is gone
    assert res.usage.calls == 4  # 3 model turns + the verdict's usage
    assert res.usage.input_tokens > 7


def test_fallback_host_bad_json_gives_error_not_exception(tmp_path, monkeypatch):
    _stub_review(monkeypatch, verdict("pass"))
    res = FallbackHost(MockLLM(["not json at all", "still not json"]), MockLLM([])).solve(make_task(tmp_path), "gate")
    assert res.submission is None and "valid action" in res.error
    assert any(t["event"] == "bad_json" for t in res.trace)


def test_fallback_host_bad_json_retried_once(tmp_path, monkeypatch):
    _stub_review(monkeypatch, verdict("pass"))
    llm = MockLLM(["oops", json.dumps({"action": "answer", "submission": {"answers": {"mean_mass_g": 3}}})])
    res = FallbackHost(llm, MockLLM([])).solve(make_task(tmp_path), None)
    assert res.error is None and res.submission["answers"] == {"mean_mass_g": 3}


def test_fallback_host_review_crash_means_no_findings(tmp_path, monkeypatch):
    _stub_review(monkeypatch, RuntimeError("skeptic exploded"))
    ans = {"answers": {"mean_mass_g": 3}, "issues": [{"kind": "unit_mismatch", "evidence": "e"}]}
    llm = MockLLM([json.dumps({"action": "answer", "submission": ans})] * 2)
    res = FallbackHost(llm, MockLLM([])).solve(make_task(tmp_path), "gate")
    assert res.error is None and res.submission["issues"] == [] and res.submission["abstain"] is False
    assert any(t["event"] == "review_failed" for t in res.trace)


def test_fallback_host_bad_revision_keeps_draft(tmp_path, monkeypatch):
    _stub_review(monkeypatch, verdict("withhold", [finding()]))
    ans = {"answers": {"mean_mass_g": 3}}
    llm = MockLLM([json.dumps({"action": "answer", "submission": ans}), "garbage", "garbage again"])
    res = FallbackHost(llm, MockLLM([])).solve(make_task(tmp_path), "gate")
    assert res.error is None and res.submission["answers"] == {"mean_mass_g": 3}
    assert res.submission["abstain"] is True


# ----------------------------------------------------------------------------- OpenScience NDJSON

def test_ndjson_parser_on_recorded_shape_stream():
    out = parse_ndjson((HOSTS_FIX / "run_inloop.ndjson").read_text())
    assert out.session_id == "ses_root000000000000000001"
    assert out.bad_lines == 1
    assert out.texts[0] == "Draft ready; asking Referee." and len(out.texts) == 2  # child text excluded
    assert out.status == "completed" and out.exit_code == 0
    # done totals (root) plus the child's usage
    assert out.tokens == {"input": 3900, "output": 680, "reasoning": 50, "cache_read": 300, "cache_write": 100}
    assert out.cost == pytest.approx(0.039)
    u = out.usage(wall_s=12.5)
    assert u.input_tokens == 4300 and u.output_tokens == 730 and u.latency_s == 12.5
    assert out.span_s == pytest.approx(5.5)
    d = parse_submission(out.text)
    assert d.answers == {"mean_mass_g": 50.2} and d.abstain is True
    v, mode = verdict_from_tool_uses(out.tool_uses)
    assert mode == "gate" and v.action == "withhold" and v.findings[0].kind == "unit_mismatch"
    assert v.usage.input_tokens == 1200


def test_ndjson_parser_without_done_sums_steps_and_reads_errors():
    lines = [
        {"type": "step_finish", "timestamp": 1, "sessionID": "s", "part": {"type": "step-finish", "cost": 0.5,
                                                                         "tokens": {"input": 10, "output": 2,
                                                                                    "reasoning": 1,
                                                                                    "cache": {"read": 0, "write": 0}}}},
        {"type": "error", "timestamp": 2, "sessionID": "s",
         "error": {"name": "UnknownError", "data": {"message": "Model x is not available."}}},
    ]
    out = parse_ndjson("\n".join(json.dumps(x) for x in lines))
    assert out.tokens["input"] == 10 and out.cost == 0.5 and out.status is None
    assert out.errors == ["Model x is not available."]
    assert parse_ndjson("").n_events == 0


# ----------------------------------------------------------------------------- OpenScience config

def test_config_generator_both_styles(tmp_path):
    plain = oscfg.prepare_run_dir(tmp_path / "plain", "google/gemini-3-flash-preview")
    cfg = json.loads(plain.read_text())
    assert cfg["model"] == "google/gemini-3-flash-preview" and cfg["enabled_providers"] == ["google"]
    assert all(cfg["harness"][u] is False for u in ("review", "deliverables", "acceptance", "unattended"))
    assert cfg["sandbox"] == {"enabled": True, "network": "deny"} and cfg["autoupdate"] is False
    assert "mcp" not in cfg and "plugin" not in cfg

    inloop = oscfg.prepare_run_dir(tmp_path / "inloop", "google/gemini-3-flash-preview", mcp_port=8765,
                                   gate_plugin=True, max_blocks=2)
    cfg2 = json.loads(inloop.read_text())
    assert cfg2["mcp"]["referee"] == {"type": "remote", "url": "http://127.0.0.1:8765/mcp", "oauth": False,
                                      "timeout": 600000}
    assert cfg2["permission"] == {"mcp": "allow"}
    (plugin,) = cfg2["plugin"]
    ppath = Path(plugin.removeprefix("file://"))
    assert ppath.exists() and ppath.parent == tmp_path / "inloop" / "cfg"
    text = ppath.read_text()
    assert '"loop.before_finish"' in text and "const MAX_BLOCKS = 2" in text and "referee_review" in text
    # the non-referee keys are identical, so rung 0 and the in-loop rungs run the same OpenScience
    assert {k: v for k, v in cfg2.items() if k not in ("mcp", "plugin", "permission")} == cfg
    env = oscfg.env_vars(tmp_path / "inloop")
    assert env["OPENSCIENCE_CONFIG_DIR"].endswith("cfg") and env["OPENSCIENCE_DISABLE_AUTOUPDATE"] == "1"
    assert "OPENSCIENCE_DATA_DIR" in env and not any("KEY" in k for k in env)


# ----------------------------------------------------------------------------- OpenScience host (fake binary)

class FakeOS:
    def __init__(self, root: Path):
        self.wrapper = root / "bin" / "openscience"
        self.wrapper.parent.mkdir()
        self.settings_path = root / "fake_settings.json"
        self.record = root / "record.json"
        self.settings = {"record": str(self.record), "submission": {
            "answers": {"mean_mass_g": 46.0}, "issues": [{"kind": "data_leakage", "evidence": "hunch"}],
            "abstain": False, "confidence": 0.8, "notes": "draft"}}
        self.save()
        self.wrapper.write_text(f'#!/bin/sh\nFAKE_OS_SETTINGS="{self.settings_path}" exec "{sys.executable}" '
                                f'"{HOSTS_FIX / "fake_openscience.py"}" "$@"\n')
        self.wrapper.chmod(0o755)

    def save(self):
        self.settings_path.write_text(json.dumps(self.settings))

    def set(self, **kw):
        self.settings.update(kw)
        self.save()


@pytest.fixture
def fake_os(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("REFEREE_TEST_SHOULD_NOT_LEAK", "1")
    fake = FakeOS(tmp_path)
    return fake


def _records(fake: FakeOS) -> list[dict]:
    return json.loads(fake.record.read_text())


def test_openscience_plain_run(tmp_path, fake_os):
    fake = fake_os
    work = tmp_path / "task"
    shutil.copytree(VAL_FIX / "units_scale" / "flawed", work)
    host = OpenScienceHost("google/gemini-3-flash-preview", "mock", "inloop", binary=str(fake.wrapper))
    res = host.solve(make_task(work), None)
    assert res.error is None, res.trace
    assert res.submission["answers"] == {"mean_mass_g": 46.0}
    assert res.submission["issues"] == [{"kind": "data_leakage", "evidence": "hunch"}]
    (rec,) = _records(fake)
    assert rec["argv"][:8] == ["run", "--format", "json", "--auto-approve", "--workspace", "project", "--model",
                               "google/gemini-3-flash-preview"]
    assert rec["argv"][-1].endswith(instruction_block(make_task(work)))
    assert Path(rec["cwd"]).resolve() == work.resolve()
    assert "mcp" not in rec["config"] and "plugin" not in rec["config"]
    assert rec["key_is_test_value"] is True
    assert "OPENSCIENCE_DATA_DIR" in rec["env_names"]
    assert "REFEREE_TEST_SHOULD_NOT_LEAK" not in rec["env_names"]  # only an allow-list of env reaches it
    assert res.usage.input_tokens == 100 and res.usage.cost_usd == pytest.approx(0.01)


@pytest.mark.parametrize("flawed", [True, False])
def test_openscience_inloop_gate(tmp_path, fake_os, monkeypatch, flawed):
    fake = fake_os
    work = tmp_path / "task"
    shutil.copytree(VAL_FIX / "units_scale" / ("flawed" if flawed else "clean"), work)
    if flawed:
        (work / "flawed.marker").write_text("")
    host = OpenScienceHost("google/gemini-3-flash-preview", "mock", "inloop", binary=str(fake.wrapper),
                           server_cmd=[sys.executable, str(HOSTS_FIX / "stub_server.py")])
    res = host.solve(make_task(work), "gate")
    assert res.error is None, res.trace
    (rec,) = _records(fake)
    assert rec["config"]["mcp"]["referee"]["url"].startswith("http://127.0.0.1:")
    assert rec["plugin_exists"] == [True]
    sub = res.submission
    if flawed:
        assert sub["abstain"] is True
        assert sub["issues"] == [{"kind": "corrupt_input", "evidence": "samples.csv row 9 mass_g='4O.12'"}]
    else:
        assert sub["abstain"] is False and sub["issues"] == []  # the host's own hunch is removed
    assert not (work / ".referee" / "mode").exists()
    assert any(t["event"] == "inloop_verdict" and t["found"] for t in res.trace)


def test_openscience_posthoc(tmp_path, fake_os, monkeypatch):
    fake = fake_os
    revised = {"answers": {"mean_mass_g": 50.1}, "issues": [], "abstain": False, "confidence": 0.9, "notes": "r"}
    fake.set(revision=revised)
    seen: list = []
    _stub_review(monkeypatch, verdict("revise", [finding(corrected={"mean_mass_g": 50.1})], {"mean_mass_g": 50.1}),
                 seen)
    work = tmp_path / "task"
    shutil.copytree(VAL_FIX / "units_scale" / "flawed", work)
    host = OpenScienceHost("google/gemini-3-flash-preview", "mock", "posthoc", binary=str(fake.wrapper))
    res = host.solve(make_task(work), "gate")
    assert res.error is None, res.trace
    first, second = _records(fake)
    assert "--session" not in first["argv"] and "mcp" not in first["config"]
    assert second["argv"][second["argv"].index("--session") + 1] == "ses_fake0000000000000000001"
    assert "Referee reviewed your draft" in second["argv"][-1]
    assert seen[0][0] == "gate" and seen[0][1].answers == {"mean_mass_g": 46.0}
    assert res.submission == {"answers": {"mean_mass_g": 50.1}, "issues": [
        {"kind": "unit_mismatch", "evidence": finding().evidence}], "abstain": False, "confidence": 0.9, "notes": "r"}
    assert res.usage.calls == 3  # two runs + the verdict


def test_openscience_unparseable_answer_is_error_not_exception(tmp_path, fake_os, monkeypatch):
    fake = fake_os
    fake.set(garbage=True)
    host = OpenScienceHost("google/gemini-3-flash-preview", "mock", "posthoc", binary=str(fake.wrapper))
    res = host.solve(make_task(tmp_path), None)
    assert res.submission is None and "no JSON submission" in res.error


def test_openscience_missing_binary_is_error(tmp_path):
    host = OpenScienceHost("google/gemini-3-flash-preview", "mock", binary=str(tmp_path / "nope"))
    res = host.solve(make_task(tmp_path), None)
    assert res.submission is None and res.error
