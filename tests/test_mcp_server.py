"""MCP server: real streamable-HTTP round trips with the Python MCP client, offline.

`referee.review.review` and `referee.recompute.recompute_claim` are replaced by stubs so these
tests do not depend on the review/recompute implementations.
"""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import anyio
import pytest
import uvicorn
from mcp.client import Client

from referee import mcp_server
from referee.llm import MockLLM
from referee.types import Draft, Finding, Suspicion, TaskInput, Usage, Verdict, from_json

ROOT = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Served:
    def __init__(self, server):
        self.port = free_port()
        cfg = uvicorn.Config(mcp_server.make_app(server), host="127.0.0.1", port=self.port, log_level="error")
        self.uv = uvicorn.Server(cfg)
        self.thread = threading.Thread(target=self.uv.run, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    def __enter__(self):
        self.thread.start()
        deadline = time.time() + 10
        while not self.uv.started:
            if time.time() > deadline:
                raise RuntimeError("server did not start")
            time.sleep(0.05)
        return self

    def __exit__(self, *exc):
        self.uv.should_exit = True
        self.thread.join(10)


def call(url: str, name: str, args: dict, progress: list | None = None) -> str:
    async def go():
        async with Client(url) as client:
            cb = None
            if progress is not None:
                async def cb(p, total, message):
                    progress.append((p, message))
            res = await client.call_tool(name, args, progress_callback=cb)
            assert not res.is_error, res
            return res.content[0].text

    return anyio.run(go)


@pytest.fixture
def stub_review(monkeypatch):
    seen: dict = {}

    def fake_review(task: TaskInput, draft: Draft, *, llm, mode, out_dir=None):
        seen.update(task=task, draft=draft, mode=mode, delay=seen.get("delay", 0))
        time.sleep(seen["delay"])
        f = Finding(kind="corrupt_input", evidence="row 9 mass_g='4O.12'", check_cell="def check(): return True",
                    repair_cell=None, corrected_answers=None, source="validator")
        s = Suspicion("corrupt.unparsable", "samples.csv", '{"column": "mass_g"}', "row 9 mass_g='4O.12'",
                      "corrupt_input")
        return Verdict(action="withhold", findings=[f], dropped=[], suspicions=[s], capsules=[Path("/tmp/x.py")],
                       corrected_answers=None, usage=Usage(input_tokens=10, calls=1))

    import referee.review

    monkeypatch.setattr(referee.review, "review", fake_review)
    return seen


@pytest.fixture
def stub_recompute(monkeypatch):
    import referee.recompute

    @__import__("dataclasses").dataclass
    class Rec:
        stated: float
        recomputed: float
        gap: float
        cell: str
        stdout: str
        variants: list
        usage: Usage

    def fake(data_dir, claim, llm, *, max_steps=6):
        return Rec(-0.1, 2.17, 2.27, "print(1)", "__CLAIM__ {}", [{"label": "country", "value": 1.93}], Usage())

    monkeypatch.setattr(referee.recompute, "recompute_claim", fake)


DRAFT = {"answers": {"mean_mass": 50.1}, "issues": [], "abstain": False, "confidence": 0.8, "notes": ""}


def test_review_and_recompute_round_trip(tmp_path, stub_review, stub_recompute):
    (tmp_path / "samples.csv").write_text("a,b\n1,2\n")
    task = TaskInput(tmp_path, "Estimate the mean mass.", {"mean_mass": "float, grams"}, ["corrupt_input"])
    mcp_server.write_task_file(task)
    server = mcp_server.build_server(MockLLM(["unused"]), mode="gate")
    with Served(server) as srv:
        out = json.loads(call(srv.url, "referee_review", {"workdir": str(tmp_path), "draft_json": json.dumps(DRAFT)}))
        rec = json.loads(call(srv.url, "referee_recompute", {"data_dir": str(tmp_path), "claim": "growth was -0.1%"}))
    v = from_json(Verdict, out["verdict"])
    assert isinstance(v, Verdict) and v.action == "withhold"
    assert v.findings[0].kind == "corrupt_input"
    assert "abstain=true" in out["instruction"] and "4O.12" in out["instruction"]
    assert stub_review["mode"] == "gate"
    assert stub_review["task"].prompt == "Estimate the mean mass."
    assert stub_review["task"].allowed_issue_kinds == ["corrupt_input"]
    assert stub_review["draft"].answers == {"mean_mass": 50.1}
    assert rec["recomputation"]["recomputed"] == 2.17


def test_mode_file_overrides_per_call(tmp_path, stub_review):
    (tmp_path / "REFEREE_MODE").write_text("skeptic\n")
    server = mcp_server.build_server(MockLLM(["unused"]), mode="gate")
    with Served(server) as srv:
        out = json.loads(call(srv.url, "referee_review", {"workdir": str(tmp_path), "draft_json": json.dumps(DRAFT)}))
    assert stub_review["mode"] == "skeptic" and out["mode"] == "skeptic"
    # without task.json, answer fields come from the draft
    assert list(stub_review["task"].answer_fields) == ["mean_mass"]


def test_progress_notifications_while_working(tmp_path, stub_review):
    stub_review["delay"] = 0.8
    server = mcp_server.build_server(MockLLM(["unused"]), mode="gate", progress_interval_s=0.2)
    progress: list = []
    with Served(server) as srv:
        call(srv.url, "referee_review", {"workdir": str(tmp_path), "draft_json": json.dumps(DRAFT)}, progress)
    assert len(progress) >= 2
    assert "referee working" in progress[0][1]


def test_review_error_becomes_report_as_drafted(tmp_path, monkeypatch):
    import referee.review

    def boom(*a, **k):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(referee.review, "review", boom)
    server = mcp_server.build_server(MockLLM(["unused"]), mode="gate")
    with Served(server) as srv:
        out = json.loads(call(srv.url, "referee_review", {"workdir": str(tmp_path), "draft_json": "not json"}))
    assert out["verdict"] is None and "report your answers as drafted" in out["instruction"].lower()


def test_parse_draft_is_lenient():
    d = mcp_server.parse_draft('```json\n{"answers": {"x": 1}, "issues": "oops", "confidence": "high"}\n```')
    assert d.answers == {"x": 1} and d.issues == [] and d.confidence == 0.5 and d.abstain is False


def test_cli_serves_on_loopback_and_lists_tools():
    port = free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "referee.mcp_server", "--port", str(port), "--llm", "mock", "--mode", "gate"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    try:
        url = f"http://127.0.0.1:{port}/mcp"

        async def tools():
            async with Client(url) as client:
                return sorted(t.name for t in (await client.list_tools()).tools)

        names = None
        deadline = time.time() + 20
        while time.time() < deadline and names is None:
            try:
                names = anyio.run(tools)
            except Exception:  # noqa: BLE001 - server still starting
                time.sleep(0.3)
        assert names == ["referee_compare", "referee_recompute", "referee_review", "referee_stress"]
        out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"], capture_output=True, text=True)
        if out.returncode == 0:
            assert "127.0.0.1" in out.stdout and "*:" not in out.stdout
    finally:
        proc.terminate()
        proc.wait(10)
