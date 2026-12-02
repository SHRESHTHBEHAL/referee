import json
from pathlib import Path

from referee import prompts
from referee.llm import MockLLM
from referee.skeptic import inventory, investigate
from referee.types import Draft, Suspicion, TaskInput

FIX = Path(__file__).parent / "fixtures" / "lane_a"

# The benchmark's 26 family ids, as a constant: nothing under referee/ may mention them.
FAMILY_IDS = [
    "astro.aperture_photometry", "astro.brightness_threshold", "astro.transit_fit",
    "bio.diffexpr_confounding", "bio.gc_content", "bio.wrong_control",
    "chem.property_ranking", "chem.qm_convergence", "chem.reaction_energy", "chem.theoretical_yield",
    "climate.forecast_skill", "climate.regional_threshold", "climate.station_mean",
    "mat.alloy_bandgap", "mat.cell_density", "mat.formation_stability",
    "neuro.channel_responsiveness", "neuro.decoding_circular", "neuro.tuning_difference",
    "phys.heat_cfl", "phys.kinetic_threshold", "phys.smallangle_extrapolation",
    "stats.data_leakage", "stats.multiple_comparisons", "stats.simpson", "stats.underpowered",
]

KINDS = ["data_leakage", "unit_mismatch", "corrupt_input"]


def _task(workdir=FIX / "dup_flawed"):
    return TaskInput(
        workdir=workdir,
        prompt="Report the mean of value across samples.",
        answer_fields={"mean_value": "mean of the value column"},
        allowed_issue_kinds=KINDS,
    )


def _draft():
    return Draft(answers={"mean_value": 50.2}, issues=[], abstain=False, confidence=0.9, notes="")


def _finish(findings, **extra):
    return json.dumps({"action": "finish", "findings": findings, **extra})


def _run(purpose, code="import pandas as pd\nprint('ROWS', len(pd.read_csv('readings.csv')))\n"):
    return json.dumps({"action": "run", "purpose": purpose, "code": code})


LOOK = [_run("profile"), _run("test")]  # the two cells every review must run before finishing


def _finding(kind="data_leakage"):
    return {
        "kind": kind,
        "evidence": "sample_id S014 appears 2 times",
        "check_cell": "def check():\n    return True\n",
        "repair_cell": None,
        "corrected_answers": None,
    }


def test_finish_with_no_findings():
    llm = MockLLM(LOOK + [_finish([])])
    findings, usage = investigate(_task(), _draft(), [], llm)
    assert findings == []
    assert usage.calls == 3
    first = llm.calls[0]["messages"][0]["content"]
    assert "readings.csv" in first and "sample_id,site,value" in first
    assert "Report the mean of value" in first
    assert "data_leakage" in first
    assert llm.calls[0]["json_mode"] is True


def test_suspicions_and_draft_are_shown():
    llm = MockLLM(LOOK + [_finish([])])
    s = Suspicion(check="duplicates", file="readings.csv", location="rows 21-22",
                  detail="2 exact duplicate rows", hint_kind="data_leakage")
    investigate(_task(), _draft(), [s], llm)
    first = llm.calls[0]["messages"][0]["content"]
    assert "2 exact duplicate rows" in first and "rows 21-22" in first
    assert '"mean_value": 50.2' in first


def test_runs_code_then_finishes():
    code = "import pandas as pd\nprint('ROWS', len(pd.read_csv('readings.csv')))\n"
    # No "purpose" given: the first cell that prints counts as the profile, the next as the test.
    run = json.dumps({"action": "run", "code": code})
    llm = MockLLM([run, run, _finish([_finding()]), _finish([_finding()])])
    findings, usage = investigate(_task(), _draft(), [], llm)
    second_call_msgs = llm.calls[1]["messages"]
    assert second_call_msgs[-1]["role"] == "user"
    assert "ROWS 43" in second_call_msgs[-1]["content"]
    assert "Still required" in second_call_msgs[-1]["content"]
    assert "Still required" not in llm.calls[2]["messages"][-1]["content"]
    # A finish with findings: the check cells are run once and shown, then the final finish is taken.
    preflight = llm.calls[3]["messages"][-1]["content"]
    assert "Finding 1 [data_leakage]: check() returned True" in preflight
    assert [f.kind for f in findings] == ["data_leakage"]
    assert findings[0].source == "skeptic"
    assert usage.calls == 4


def test_cell_error_is_fed_back_not_raised():
    llm = MockLLM([json.dumps({"action": "run", "code": "raise ValueError('boom')"})] + LOOK + [_finish([])])
    findings, _ = investigate(_task(), _draft(), [], llm)
    assert findings == []
    assert "boom" in llm.calls[1]["messages"][-1]["content"]
    assert len(llm.calls) == 4  # the failed cell did not count as a look at the data


def test_bad_json_retried_once_then_empty():
    llm = MockLLM(["I think the data is fine.", "still not json", _finish([_finding()])])
    findings, usage = investigate(_task(), _draft(), [], llm)
    assert findings == []
    assert len(llm.calls) == 2
    assert usage.calls == 2


def test_bad_json_then_good_json_recovers():
    llm = MockLLM(["not json"] + LOOK + [_finish([_finding()])] * 2)
    findings, _ = investigate(_task(), _draft(), [], llm)
    assert len(findings) == 1
    assert llm.calls[1]["messages"][-1]["content"] == prompts.SKEPTIC_REPAIR


def test_wrong_shape_json_counts_as_bad():
    llm = MockLLM(['{"action": "dance"}', '{"findings": "none"}'])
    findings, _ = investigate(_task(), _draft(), [], llm)
    assert findings == []
    assert len(llm.calls) == 2


def test_unknown_kind_discarded():
    fin = _finish([_finding("made_up_kind"), _finding("unit_mismatch"), "junk", {"kind": "data_leakage"}])
    llm = MockLLM(LOOK + [fin, fin])
    findings, _ = investigate(_task(), _draft(), [], llm)
    assert [f.kind for f in findings] == ["unit_mismatch"]


def test_stops_at_max_steps():
    llm = MockLLM(lambda system, messages: json.dumps({"action": "run", "code": "print(1)"}))
    findings, usage = investigate(_task(), _draft(), [], llm, max_steps=3)
    assert findings == []
    assert len(llm.calls) == 3
    assert usage.calls == 3
    assert prompts.SKEPTIC_LAST_STEP in llm.calls[2]["messages"][-1]["content"]


def test_prompt_has_no_benchmark_identifiers():
    llm = MockLLM(LOOK + [_finish([])])
    investigate(_task(), _draft(), [], llm)
    system = llm.calls[0]["system"].lower()
    assert system == prompts.SKEPTIC_SYSTEM.lower()
    other = "\n".join([*prompts.KIND_CHECKLIST.values(), prompts.SKEPTIC_NOT_YET, prompts.SKEPTIC_PREFLIGHT,
                       prompts.SKEPTIC_NEED_PROFILE, prompts.SKEPTIC_NEED_TEST, prompts.SKEPTIC_NEED_HOST]).lower()
    banned = set()
    for fid in FAMILY_IDS:
        suffix = fid.split(".", 1)[1]
        banned |= {fid, suffix, suffix.replace("_", " ")}
    for text in (system, prompts.RECOMPUTE_SYSTEM.lower(), other):
        assert [b for b in sorted(banned) if b in text] == []


def test_prompt_demands_restraint_and_specific_evidence():
    s = prompts.SKEPTIC_SYSTEM
    assert "REPORTING NOTHING IS A NORMAL" in s
    assert "discarded" in s
    flat = " ".join(s.split())
    assert "rows, columns, groups and identifiers, and quote the numbers, copied exactly as the check cell prints them" in flat
    assert "finish with an empty findings list" in flat


def _host_draft():
    return Draft(answers={"mean_value": 50.2}, issues=[{"kind": "data_leakage", "evidence": "rows repeat"}],
                 abstain=False, confidence=0.9, notes="")


def test_early_finish_gets_one_pushback():
    # Finishing without running anything is refused once; the refusal names both missing cells.
    llm = MockLLM([_finish([])] + LOOK + [_finish([])])
    findings, usage = investigate(_task(), _draft(), [], llm)
    assert findings == [] and usage.calls == 4
    pushback = llm.calls[1]["messages"][-1]["content"]
    assert pushback == prompts.SKEPTIC_NOT_YET.format(
        missing="; ".join([prompts.SKEPTIC_NEED_PROFILE, prompts.SKEPTIC_NEED_TEST]))
    assert sum(m["content"].startswith("The review cannot finish yet") for m in llm.calls[-1]["messages"]) == 1

    # It is asked once, not forever: a model that insists is taken at its word.
    llm = MockLLM([_finish([]), _finish([])])
    findings, usage = investigate(_task(), _draft(), [], llm)
    assert findings == [] and usage.calls == 2


def test_thorough_look_at_clean_data_ends_with_no_findings():
    llm = MockLLM([_run("profile"), _run("test"), _run("test"), _finish([])])
    findings, usage = investigate(_task(FIX / "dup_clean"), _draft(), [], llm)
    assert findings == [] and usage.calls == 4
    assert not any("cannot finish yet" in m["content"] for m in llm.calls[-1]["messages"])


def test_draft_issue_is_a_mandatory_item():
    first_try = _finish([])
    # Finishing without resolving H1 is refused once, then either resolution is accepted.
    llm = MockLLM(LOOK + [first_try, _finish([], not_reproduced=["H1"])])
    findings, usage = investigate(_task(), _host_draft(), [], llm)
    assert findings == [] and usage.calls == 4
    assert "H1 [data_leakage]: rows repeat" in llm.calls[0]["messages"][0]["content"]
    assert llm.calls[3]["messages"][-1]["content"] == prompts.SKEPTIC_NOT_YET.format(
        missing=prompts.SKEPTIC_NEED_HOST.format(ids="H1"))

    fin = _finish([{**_finding(), "host_issue": "H1"}])
    llm = MockLLM(LOOK + [fin, fin])
    findings, usage = investigate(_task(), _host_draft(), [], llm)
    assert [f.kind for f in findings] == ["data_leakage"] and usage.calls == 4


def test_inventory_never_raises(tmp_path):
    (tmp_path / "empty.csv").write_text("")
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02" * 100)
    (tmp_path / "log.txt").write_text("line\n" * 5000)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "t.tsv").write_text("a\tb\n1\t2\n")
    text = inventory(tmp_path)
    assert "empty.csv" in text and "blob.bin" in text and "sub/t.tsv" in text
    assert "1 rows x 2 columns" in text
    assert all(len(block) <= 2000 for block in text.split("\n\n### "))
    assert inventory(tmp_path / "missing") == "(no files)"
