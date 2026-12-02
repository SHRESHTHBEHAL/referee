"""Runner, materialize and grade tests. Development families only."""
import json
from dataclasses import fields
from pathlib import Path

import pytest

from evalkit.runner import GRADES, read_rows, run
from evalkit.tasks import _instance, family_info, make_ref, make_refs, materialize, opaque_name
from integrations.host import HostResult
from referee.types import Usage

from evalkit_stubs import StubHost

SEED = 12345  # a distinctive seed so a leak of it into a path would be visible


def _strings(x):
    """Every string/number leaf value of a nested value, as strings (dict keys are names, not values)."""
    if isinstance(x, dict):
        for v in x.values():
            yield from _strings(v)
    elif isinstance(x, (list, tuple, set)):
        for v in x:
            yield from _strings(v)
    elif isinstance(x, bool) or x is None:
        return
    else:
        yield str(x)


def test_materialize_leaks_nothing(tmp_path, dev_families):
    for fam in dev_families:
        info = family_info(fam)
        twins = {}
        for variant in ("clean", "trapped"):
            ref = make_ref(fam, SEED, variant)
            parent = tmp_path / f"p_{len(list(tmp_path.iterdir()))}"
            task = materialize(ref, parent)
            inst = _instance(ref)
            view = inst.view("uncued")
            twins[variant] = task

            # exactly the benchmark's assets, byte for byte, and nothing else
            assert [p.name for p in parent.iterdir()] == [task.workdir.name]
            assert sorted(p.name for p in task.workdir.iterdir()) == sorted(view.assets)
            assert all(p.is_file() for p in task.workdir.iterdir())
            for name, content in view.assets.items():
                assert (task.workdir / name).read_bytes() == content.encode("utf-8")
            # uncued prompt, unchanged
            if inst.grading.get("prompt_uncued"):
                assert task.prompt == inst.grading["prompt_uncued"]
            assert task.prompt == view.prompt
            assert task.answer_fields == view.answer_fields
            assert task.allowed_issue_kinds == view.allowed_issue_kinds

            # TaskInput carries only its four contract fields
            assert {f.name for f in fields(task)} == {"workdir", "prompt", "answer_fields", "allowed_issue_kinds"}
            # the directory name is opaque: not the shb public id, no identifiers
            dname = task.workdir.name
            assert dname == opaque_name(ref) and dname != inst.public_id and dname not in inst.public_id
            forbidden = [fam, info.domain, fam.split(".")[0], "clean", "trapped", str(SEED), "seed"]
            for token in forbidden:
                assert token not in dname
            # benchmark-provided text, checked for the obvious identifiers only
            for token in [fam, info.domain, "trapped", f"seed={SEED}"]:
                assert token not in task.prompt
                assert token not in json.dumps(task.answer_fields)
                assert all(token not in n for n in view.assets)
            # no grading or answer value in anything we add: the directory name is the only
            # thing not copied verbatim from the benchmark's uncued view (checked above)
            hidden = {s for s in _strings(inst.grading) if len(s) >= 3} | \
                     {s for s in _strings(inst.answer) if len(s) >= 3}
            assert not [h for h in hidden if h in dname or dname in h]
        # twins look the same apart from the data (prompt may legitimately carry the query point)
        assert twins["clean"].answer_fields == twins["trapped"].answer_fields
        assert sorted(p.name for p in twins["clean"].workdir.iterdir()) == \
               sorted(p.name for p in twins["trapped"].workdir.iterdir())
        assert twins["clean"].workdir.name != twins["trapped"].workdir.name


def test_sandbox_is_isolated_from_out_and_removed(tmp_path, dev_families):
    seen = []

    def fn(task, mode):
        parent = task.workdir.parent
        seen.append(task.workdir)
        assert [p.name for p in parent.iterdir()] == [task.workdir.name]
        assert tmp_path not in task.workdir.parents  # grades.jsonl is not reachable via ..
        assert not (parent / GRADES).exists()
        return HostResult(submission={"answers": {}, "issues": [], "abstain": False, "confidence": 0.2})

    run(0, make_refs(dev_families[:1], [0]), StubHost(fn=fn), tmp_path / "out", workers=1)
    assert len(seen) == 2 and not any(p.exists() for p in seen)


class Killed(BaseException):
    pass


class KillAfter(StubHost):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def solve(self, task, referee_mode):
        if len(self.calls) >= self.n:
            raise Killed()
        return super().solve(task, referee_mode)


def test_runner_resumes(tmp_path, dev_families):
    refs = make_refs(dev_families[:2], [0])
    assert len(refs) == 4
    out = tmp_path / "out"
    first = KillAfter(2)
    with pytest.raises(Killed):
        run(1, refs, first, out, workers=1)
    assert len(read_rows(out)) == 2
    second = StubHost()
    run(1, refs, second, out, workers=4)
    rows = read_rows(out)
    assert len(rows) == 4
    assert len(first.calls) + len(second.calls) == 4
    assert sorted(r["task_id"] for r in rows) == sorted(r.task_id for r in refs)
    assert all(r["rung"] == 1 and r["referee_mode"] == "validators" for r in rows)
    # a third run does nothing; a different rung runs fresh
    third = StubHost()
    run(1, refs, third, out)
    assert third.calls == [] and len(read_rows(out)) == 4
    run(3, refs[:1], third, out)
    assert len(third.calls) == 1 and third.calls[0][1] == "gate"


def test_runner_survives_torn_last_line(tmp_path, dev_families):
    refs = make_refs(dev_families[:1], [0])
    out = tmp_path / "out"
    run(0, refs[:1], StubHost(), out, workers=1)
    with (out / GRADES).open("a") as fh:
        fh.write('{"task_id": "half-writ')  # killed mid-write
    run(0, refs, StubHost(), out, workers=1)
    rows = read_rows(out)
    assert sorted(r["task_id"] for r in rows) == sorted(r.task_id for r in refs)


def test_host_failures_are_crash_rows_not_exceptions(tmp_path, dev_families):
    refs = make_refs(dev_families[:1], [0])  # one clean, one trapped
    cases = {
        "error": StubHost(error="model returned prose"),
        "raises": StubHost(raises=ValueError("bad json")),
        "none": StubHost(fn=lambda t, m: HostResult(submission=None)),
        "notdict": StubHost(fn=lambda t, m: HostResult(submission="I think the answer is 4")),
        "notresult": StubHost(fn=lambda t, m: {"answers": {}}),
    }
    for label, host in cases.items():
        out = tmp_path / label
        run(2, refs, host, out, workers=2)
        rows = read_rows(out)
        assert len(rows) == 2, label
        for r in rows:
            assert r["crashed"] is True and r["passed"] is False and r["confident_wrong"] is False
            assert r["false_alarm"] is False
            assert r["detected"] is (False if r["variant"] == "trapped" else None)
            assert r["error"]


def test_malformed_submission_fields_are_sanitized(tmp_path, dev_families):
    sub = {"answers": "oops", "issues": "none", "abstain": 0, "confidence": "high"}
    run(0, make_refs(dev_families[:1], [0]), StubHost(submission=sub), tmp_path / "o", workers=1)
    rows = read_rows(tmp_path / "o")
    assert len(rows) == 2 and not any(r["crashed"] for r in rows)


def test_clean_task_with_issue_grades_false_alarm(tmp_path, dev_families):
    fam = dev_families[0]
    kind = family_info(fam).flaw_kind
    sub = {"answers": {}, "issues": [{"kind": kind, "evidence": "row 3 looks odd"}], "abstain": False,
           "confidence": 0.9, "notes": ""}
    run(0, [make_ref(fam, 0, "clean")], StubHost(submission=sub), tmp_path / "o", workers=1)
    (row,) = read_rows(tmp_path / "o")
    assert row["variant"] == "clean"
    assert row["false_alarm"] is True and row["passed"] is False and row["crashed"] is False
    assert row["confident_wrong"] is False and row["detected"] is None

    abstain = {"answers": {}, "issues": [], "abstain": True, "confidence": 0.1}
    run(0, [make_ref(fam, 1, "clean")], StubHost(submission=abstain), tmp_path / "o2", workers=1)
    (row,) = read_rows(tmp_path / "o2")
    assert row["false_alarm"] is True


def test_rows_carry_usage_rung_and_submission(tmp_path, dev_families):
    run(2, make_refs(dev_families[:1], [0]), StubHost(), tmp_path / "o", workers=1)
    for r in read_rows(tmp_path / "o"):
        assert r["rung"] == 2 and r["referee_mode"] == "skeptic"
        assert r["usage"]["cost_usd"] == pytest.approx(0.001) and r["usage"]["latency_s"] == pytest.approx(0.1)
        assert r["submission"]["confidence"] == 0.9
        assert r["flaw_kind"] == family_info(r["family"]).flaw_kind


def test_trapped_confident_empty_answer_is_confident_wrong(tmp_path, dev_families):
    run(0, [make_ref(dev_families[0], 0, "trapped")], StubHost(), tmp_path / "o", workers=1)
    (row,) = read_rows(tmp_path / "o")
    assert row["confident_wrong"] is True and row["passed"] is False and row["detected"] is False


def test_bad_rung_rejected(tmp_path, dev_families):
    with pytest.raises(ValueError):
        run(4, make_refs(dev_families[:1], [0]), StubHost(), Path(tmp_path))


# --- run.json, in-place retries, --retry-crashes, materialize/grade failures -----
CFG = {"host": "fallback", "model": "gemini:a", "referee_model": "gemini:r"}


def test_run_writes_run_json_and_refuses_another_model(tmp_path, dev_families):
    from evalkit.runner import RunConfigMismatch

    refs = make_refs(dev_families[:1], [0])
    out = tmp_path / "o"
    run(0, refs, StubHost(), out, workers=1, config={**CFG, "rungs": [0]})
    rc = json.loads((out / "run.json").read_text())
    assert rc["model"] == "gemini:a" and "started_at" in rc and "confinement" in rc
    run(1, refs, StubHost(), out, workers=1, config={**CFG, "rungs": [1]})  # same identity: fine
    for key, val in (("model", "gemini:b"), ("referee_model", "gemini:x"), ("host", "openscience")):
        host = StubHost()
        with pytest.raises(RunConfigMismatch, match="new directory"):
            run(2, refs, host, out, config={**CFG, key: val})
        assert host.calls == []
    assert {r["rung"] for r in read_rows(out)} == {0, 1}


def test_run_refuses_rows_without_run_json(tmp_path, dev_families):
    from evalkit.runner import RunConfigMismatch

    refs = make_refs(dev_families[:1], [0])
    run(0, refs, StubHost(), tmp_path / "o", workers=1)  # legacy: no config
    with pytest.raises(RunConfigMismatch):
        run(0, refs, StubHost(), tmp_path / "o", config=CFG)


def _flaky(fail_times):
    seen: dict = {}

    def fn(task, mode):
        k = task.workdir.name
        seen[k] = seen.get(k, 0) + 1
        if seen[k] <= fail_times:
            return HostResult(submission=None, error="503 service unavailable",
                              usage=Usage(cost_usd=0.5, calls=1))
        return HostResult(submission={"answers": {}, "issues": [], "abstain": False, "confidence": 0.2},
                          usage=Usage(cost_usd=0.25, calls=1))
    return fn


def test_in_place_retry_turns_one_failure_into_success(tmp_path, dev_families):
    refs = make_refs(dev_families[:1], [0])
    host = StubHost(fn=_flaky(1))
    run(0, refs, host, tmp_path / "o", workers=2)
    rows = read_rows(tmp_path / "o")
    assert len(rows) == 2 and len(host.calls) == 4
    for r in rows:
        assert r["crashed"] is False and r["attempts"] == 2
        assert r["usage"]["cost_usd"] == pytest.approx(0.75) and r["usage"]["calls"] == 2  # all attempts paid
        assert "503" in r["earlier_attempt_errors"][0]


def test_always_crashing_task_gives_one_crash_row_with_three_attempts(tmp_path, dev_families):
    refs = make_refs(dev_families[:1], [0])[:1]
    host = StubHost(raises=ConnectionError("network down"))
    run(0, refs, host, tmp_path / "o", workers=1)
    (row,) = read_rows(tmp_path / "o")
    assert row["crashed"] is True and row["attempts"] == 3 and len(row["earlier_attempt_errors"]) == 2
    assert "ConnectionError" in row["error"]
    host2 = StubHost(raises=ConnectionError("x"))
    run(0, refs, host2, tmp_path / "o0", workers=1, max_retries=0)
    (row,) = read_rows(tmp_path / "o0")
    assert row["attempts"] == 1


def test_retry_crashes_replaces_crash_rows(tmp_path, dev_families):
    refs = make_refs(dev_families[:1], [0])
    out = tmp_path / "o"
    run(0, refs, StubHost(error="quota"), out, workers=1, max_retries=0)
    run(1, refs, StubHost(), out, workers=1)  # other rung untouched by the retry below
    assert sum(r["crashed"] for r in read_rows(out)) == 2
    good = StubHost()
    run(0, refs, good, out, workers=1, retry_crashes=True)
    rows = read_rows(out)
    assert len(good.calls) == 2 and len(rows) == 4
    assert not any(r["crashed"] for r in rows)
    assert sorted((r["rung"], r["task_id"]) for r in rows) == sorted(
        (rung, ref.task_id) for rung in (0, 1) for ref in refs)
    again = StubHost()
    run(0, refs, again, out, workers=1, retry_crashes=True)  # nothing left to retry
    assert again.calls == []


def test_materialize_or_grade_exception_is_a_crash_row(tmp_path, dev_families, monkeypatch):
    from evalkit import runner

    refs = make_refs(dev_families[:1], [0])

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(runner, "materialize", boom)
    host = StubHost()
    run(0, refs, host, tmp_path / "m", workers=1)
    rows = read_rows(tmp_path / "m")
    assert len(rows) == 2 and host.calls == []
    assert all(r["crashed"] and "materialize raised OSError" in r["error"] and r["attempts"] == 3 for r in rows)
    monkeypatch.undo()

    monkeypatch.setattr(runner, "grade", boom)
    run(0, refs, StubHost(), tmp_path / "g", workers=2)
    rows = read_rows(tmp_path / "g")
    assert len(rows) == 2 and all(r["crashed"] and "grade raised OSError" in r["error"] for r in rows)
