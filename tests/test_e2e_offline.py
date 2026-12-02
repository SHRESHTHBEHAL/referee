"""End-to-end, offline: one development family through all four rungs with the mock model.

FallbackHost + MockLLM + evalkit.runner.run + shb grading, into a tmp dir. The mock's answers
are not meant to be right; the test checks the plumbing: 8 graded rows (2 variants x 4 rungs),
no crash, no missing submission, and that metrics and the heatmap run on the rows.

Family: stats.simpson (flaw kind "confounding", a development kind). Never a held-out kind.
"""
import json

from evalkit.charts import heatmap
from evalkit.metrics import summarize
from evalkit.runner import read_rows, run
from evalkit.split import make_split
from evalkit.tasks import family_info, make_refs
from integrations.fallback_host import SYSTEM as HOST_SYSTEM
from integrations.fallback_host import FallbackHost
from referee.llm import MockLLM

FAMILY = "stats.simpson"
SUBMISSION = {"answers": {}, "issues": [], "abstain": False, "confidence": 0.6, "notes": "mock"}


def _host_reply(system: str, messages: list[dict]) -> str:
    # First turn: run one real cell in the sandbox copy; afterwards (and on revision): answer.
    if len(messages) == 1:
        return json.dumps({"action": "run", "code": "import os\nprint(sorted(os.listdir('.')))"})
    return json.dumps({"action": "answer", "submission": SUBMISSION})


def test_one_family_four_rungs_offline(tmp_path):
    split = make_split()
    assert FAMILY in split["dev_families"]
    assert family_info(FAMILY).flaw_kind not in split["heldout_kinds"]

    systems: list[str] = []

    def host_llm(system, messages):
        assert system == HOST_SYSTEM
        return _host_reply(system, messages)

    def referee_llm(system, messages):
        systems.append(system)
        return json.dumps({"action": "finish", "findings": []})  # skeptic finds nothing

    host = FallbackHost(MockLLM(host_llm), MockLLM(referee_llm), max_steps=3, cell_timeout_s=30)
    refs = make_refs([FAMILY], [0])
    assert len(refs) == 2 and {r.variant for r in refs} == {"clean", "trapped"}

    out = tmp_path / "run"
    for rung in (0, 1, 2, 3):
        run(rung, refs, host, out, workers=1, config={"host": "fallback", "model": "mock", "referee_model": "mock"})

    rows = read_rows(out)
    assert len(rows) == 8
    assert sorted((r["rung"], r["variant"]) for r in rows) == sorted(
        (rung, v) for rung in range(4) for v in ("clean", "trapped"))
    for r in rows:
        assert not r["crashed"], (r["task_id"], r["rung"], r.get("error"), r.get("host_error"))
        assert r["host_error"] is None and r["error"] is None
        assert isinstance(r["submission"], dict)
        assert r["task_id"].startswith(FAMILY + "/seed=0/")
        assert r["rung"] in (0, 1, 2, 3)
        assert isinstance(r["usage"], dict) and r["usage"].get("calls", 0) >= 2
        assert r["attempts"] == 1
    assert systems, "the skeptic was never called on rungs 2-3"

    summary = summarize(rows)
    assert sorted(summary) == [0, 1, 2, 3]
    assert all(summary[k]["n"] == 2 and summary[k]["crash_rate"] == 0.0 for k in summary)

    png = heatmap(rows, split, tmp_path / "heatmap.png")
    assert png.exists() and png.stat().st_size > 1000
