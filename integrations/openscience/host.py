"""OpenScience host: runs `openscience run` headless in the task directory.

Styles:
- `inloop`: Referee runs as a loopback MCP server; a global plugin stops the agent from finishing
  until it has called the review tool. The verdict is read back from the tool's output in the
  NDJSON stream.
- `posthoc`: draft run -> `referee.review.review` in this process -> a second run on the same
  session with the verdict text, for the revision.
With `referee_mode=None` (rung 0) both styles are one plain run: no MCP server, no plugin.

The provider key reaches the OpenScience subprocess only through its environment. Nothing here
logs or records environment values.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from integrations.host import HostResult
from integrations.instruction import assemble, instruction_block, parse_submission, verdict_text
from integrations.openscience.config import (
    MCP_SERVER_NAME,
    REVIEW_TOOL,
    env_vars,
    find_binary,
    prepare_run_dir,
)
from referee.types import Draft, RefereeMode, TaskInput, Usage, Verdict, from_json

ROOT = Path(__file__).resolve().parents[2]
KEY_VARS = ("GEMINI_API_KEY",)  # read by OpenScience's google provider (with GOOGLE_* aliases)
_BASE_ENV = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "USER", "SHELL")


# ----------------------------------------------------------------------------- NDJSON

@dataclass
class RunOutput:
    session_id: str | None = None
    texts: list[str] = field(default_factory=list)          # finished text parts of the root session
    tool_uses: list[dict] = field(default_factory=list)     # {"tool", "status", "input", "output", "child"}
    tokens: dict = field(default_factory=lambda: {"input": 0, "output": 0, "reasoning": 0,
                                                  "cache_read": 0, "cache_write": 0})
    cost: float = 0.0
    status: str | None = None                              # done.status: completed | error | rejected
    exit_code: int | None = None                           # done.exitCode
    errors: list[str] = field(default_factory=list)
    span_s: float = 0.0                                    # last minus first event timestamp
    n_events: int = 0
    bad_lines: int = 0

    @property
    def text(self) -> str:
        return "\n".join(self.texts)

    def usage(self, wall_s: float) -> Usage:
        t = self.tokens
        return Usage(input_tokens=t["input"] + t["cache_read"] + t["cache_write"],
                     output_tokens=t["output"] + t["reasoning"], cost_usd=self.cost, latency_s=wall_s, calls=1)


def _add_tokens(acc: dict, tok: dict | None) -> None:
    if not isinstance(tok, dict):
        return
    cache = tok.get("cache") if isinstance(tok.get("cache"), dict) else {}
    for k, v in (("input", tok.get("input")), ("output", tok.get("output")), ("reasoning", tok.get("reasoning")),
                 ("cache_read", cache.get("read")), ("cache_write", cache.get("write"))):
        if isinstance(v, (int, float)):
            acc[k] += int(v)


def parse_ndjson(stream: str) -> RunOutput:
    """Parse `openscience run --format json` stdout (one JSON event per line; see run-events.ts).

    Text comes from root-session `text` events. Usage comes from the `done` event (root steps plus
    every child in `children`); if the stream has no `done`, `step_finish` events are summed.
    """
    out = RunOutput()
    step_tokens = {k: 0 for k in out.tokens}
    step_cost = 0.0
    first_ts = last_ts = None
    done = None
    for line in stream.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            out.bad_lines += 1
            continue
        if not isinstance(ev, dict):
            out.bad_lines += 1
            continue
        out.n_events += 1
        ts = ev.get("timestamp")
        if isinstance(ts, (int, float)):
            first_ts = ts if first_ts is None else min(first_ts, ts)
            last_ts = ts if last_ts is None else max(last_ts, ts)
        child = bool(ev.get("parentID"))
        if out.session_id is None and not child and isinstance(ev.get("sessionID"), str):
            out.session_id = ev["sessionID"]
        typ = ev.get("type")
        part = ev.get("part") if isinstance(ev.get("part"), dict) else {}
        if typ == "text" and not child:
            if isinstance(part.get("text"), str) and not part.get("synthetic") and not part.get("ignored"):
                out.texts.append(part["text"])
        elif typ == "tool_use":
            state = part.get("state") if isinstance(part.get("state"), dict) else {}
            out.tool_uses.append({"tool": part.get("tool"), "status": state.get("status"),
                                  "input": state.get("input"), "output": state.get("output"),
                                  "error": state.get("error"), "child": child})
        elif typ == "step_finish":
            _add_tokens(step_tokens, part.get("tokens"))
            if isinstance(part.get("cost"), (int, float)):
                step_cost += float(part["cost"])
        elif typ == "error":
            err = ev.get("error") if isinstance(ev.get("error"), dict) else {}
            data = err.get("data") if isinstance(err.get("data"), dict) else {}
            out.errors.append(str(data.get("message") or err.get("name") or "error"))
        elif typ == "done":
            done = ev
    if done is not None:
        out.status = done.get("status")
        out.exit_code = done.get("exitCode") if isinstance(done.get("exitCode"), int) else None
        _add_tokens(out.tokens, done.get("tokens"))
        out.cost = float(done.get("cost") or 0.0)
        for ch in done.get("children") or []:
            if isinstance(ch, dict):
                _add_tokens(out.tokens, ch.get("tokens"))
                out.cost += float(ch.get("cost") or 0.0)
    else:
        out.tokens, out.cost = step_tokens, step_cost
    if first_ts is not None:
        out.span_s = (last_ts - first_ts) / 1000.0
    return out


def verdict_from_tool_uses(tool_uses: list[dict]) -> tuple[Verdict | None, str | None]:
    """The verdict of the last successful review-tool call (root session), and its mode."""
    for tu in reversed(tool_uses):
        if tu.get("child") or not str(tu.get("tool") or "").endswith(REVIEW_TOOL) or tu.get("status") != "completed":
            continue
        try:
            payload = json.loads(tu.get("output") or "")
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict) and isinstance(payload.get("verdict"), dict):
            try:
                return from_json(Verdict, payload["verdict"]), payload.get("mode")
            except Exception:  # noqa: BLE001
                continue
    return None, None


# ----------------------------------------------------------------------------- helpers

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_port(port: int, proc: subprocess.Popen, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        with socket.socket() as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.2)
    return False


def _stop(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(5)
    except (ProcessLookupError, PermissionError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()


def provider_key_env() -> dict[str, str]:
    """Provider key(s) from the environment or `.env`; values are passed on, never printed."""
    found = {k: os.environ[k] for k in KEY_VARS if os.environ.get(k)}
    if len(found) < len(KEY_VARS):
        try:
            from dotenv import dotenv_values

            vals = dotenv_values(ROOT / ".env")
            for k in KEY_VARS:
                if k not in found and vals.get(k):
                    found[k] = str(vals[k])
        except Exception:  # noqa: BLE001
            pass
    return found


# ----------------------------------------------------------------------------- host

class OpenScienceHost:
    def __init__(
        self,
        model: str,
        referee_llm_spec: str,
        style: Literal["inloop", "posthoc"] = "inloop",
        *,
        binary: str | None = None,
        timeout_s: float = 1800.0,
        runs_root: Path | None = None,
        keep_runs: bool = False,
        extra_args: tuple[str, ...] = (),
        server_cmd: list[str] | None = None,
        max_blocks: int = 3,
    ):
        if style not in ("inloop", "posthoc"):
            raise ValueError("style must be 'inloop' or 'posthoc'")
        self.model = model
        self.referee_llm_spec = referee_llm_spec
        self.style = style
        self.binary = binary
        self.timeout_s = timeout_s
        self.runs_root = Path(runs_root) if runs_root else None
        self.keep_runs = keep_runs
        self.extra_args = tuple(extra_args)
        self.server_cmd = server_cmd
        self.max_blocks = max_blocks
        self.name = f"openscience-{style}"

    # -- one headless run ---------------------------------------------------------------------------

    def _env(self, run_dir: Path) -> dict[str, str]:
        env = {k: os.environ[k] for k in _BASE_ENV if k in os.environ}
        env.update(env_vars(run_dir))
        env.update(provider_key_env())
        return env

    def run_once(self, task: TaskInput, run_dir: Path, message: str, *, session: str | None = None,
                 trace: list[dict]) -> tuple[RunOutput, float]:
        binary = find_binary(self.binary)
        if binary is None:
            raise RuntimeError("openscience binary not found (npm install in integrations/openscience/.npm)")
        cmd = [binary, "run", "--format", "json", "--auto-approve", "--workspace", "project",
               "--model", self.model, *self.extra_args]
        if session:
            cmd += ["--session", session]
        cmd.append(message)
        start = time.monotonic()
        proc = subprocess.Popen(cmd, cwd=task.workdir, env=self._env(run_dir), stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        timed_out = False
        try:
            stdout, stderr = proc.communicate(timeout=self.timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            stdout, stderr = proc.communicate()
        wall = time.monotonic() - start
        text = stdout.decode("utf-8", errors="replace")
        if self.keep_runs:
            (run_dir / f"stdout_{len(trace)}.ndjson").write_text(text)
            (run_dir / f"stderr_{len(trace)}.log").write_bytes(stderr[-200_000:])
        out = parse_ndjson(text)
        trace.append({"event": "openscience_run", "session": out.session_id, "resumed": session,
                      "returncode": proc.returncode, "timed_out": timed_out, "status": out.status,
                      "exit_code": out.exit_code, "errors": out.errors[:5], "n_events": out.n_events,
                      "bad_lines": out.bad_lines, "tokens": out.tokens, "cost": out.cost,
                      "span_s": out.span_s, "wall_s": wall,
                      "tools": [t.get("tool") for t in out.tool_uses]})
        if timed_out:
            raise RuntimeError(f"openscience run timed out after {self.timeout_s:.0f}s")
        return out, wall

    # -- MCP server -------------------------------------------------------------------------------------

    def _start_server(self, port: int, mode: str, run_dir: Path) -> subprocess.Popen:
        cmd = self.server_cmd or [sys.executable, "-m", "referee.mcp_server", "--llm", self.referee_llm_spec]
        cmd = [*cmd, "--port", str(port), "--mode", mode, "--out-dir", str(run_dir / "capsules")]
        env = dict(os.environ)
        env.update(provider_key_env())
        log = open(run_dir / "referee_server.log", "wb")
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                start_new_session=True)
        log.close()
        if not _wait_port(port, proc, 60):
            _stop(proc)
            raise RuntimeError("referee MCP server did not start")
        return proc

    # -- Host protocol ------------------------------------------------------------------------------------

    def solve(self, task: TaskInput, referee_mode: RefereeMode | None) -> HostResult:
        trace: list[dict] = []
        usage = Usage()
        if self.runs_root:
            self.runs_root.mkdir(parents=True, exist_ok=True)
        run_dir = Path(tempfile.mkdtemp(prefix="openscience_run_", dir=self.runs_root))
        server = None
        wrote_referee_files = False
        try:
            prompt = f"{task.prompt}\n\n{instruction_block(task)}"
            inloop = referee_mode is not None and self.style == "inloop"
            port = _free_port() if inloop else None
            prepare_run_dir(run_dir, self.model, mcp_port=port, gate_plugin=inloop, max_blocks=self.max_blocks)
            if inloop:
                from referee.mcp_server import write_task_file

                wrote_referee_files = True
                write_task_file(task)
                (Path(task.workdir) / ".referee" / "mode").write_text(str(referee_mode))
                server = self._start_server(port, str(referee_mode), run_dir)

            out, wall = self.run_once(task, run_dir, prompt, trace=trace)
            usage = usage + out.usage(wall)
            draft = parse_submission(out.text)
            if out.status not in (None, "completed") and draft is None:
                raise RuntimeError(f"openscience run ended with status {out.status}: {'; '.join(out.errors[:3])}")
            if draft is None:
                raise RuntimeError("no JSON submission in the agent's final text")

            verdict: Verdict | None = None
            if referee_mode is not None and inloop:
                verdict, used_mode = verdict_from_tool_uses(out.tool_uses)
                trace.append({"event": "inloop_verdict", "found": verdict is not None, "mode": used_mode,
                              "action": verdict.action if verdict else None})
                if verdict is not None:
                    usage = usage + verdict.usage
            elif referee_mode is not None:
                verdict, draft, usage = self._posthoc(task, run_dir, draft, out, referee_mode, usage, trace)
            return HostResult(submission=assemble(draft, verdict, referee_mode), usage=usage, trace=trace)
        except Exception as exc:  # noqa: BLE001 - hosts report errors, they never raise
            trace.append({"event": "error", "error": f"{type(exc).__name__}: {exc}"})
            return HostResult(submission=None, usage=usage, trace=trace, error=f"{type(exc).__name__}: {exc}")
        finally:
            _stop(server)
            if wrote_referee_files:
                for name in ("mode", "task.json"):
                    (Path(task.workdir) / ".referee" / name).unlink(missing_ok=True)
            if not self.keep_runs:
                shutil.rmtree(run_dir, ignore_errors=True)

    def _posthoc(self, task: TaskInput, run_dir: Path, draft: Draft, first: RunOutput, mode: RefereeMode,
                 usage: Usage, trace: list[dict]) -> tuple[Verdict | None, Draft, Usage]:
        from referee.llm import load_llm
        from referee.review import review

        verdict: Verdict | None = None
        try:
            verdict = review(task, draft, llm=load_llm(self.referee_llm_spec), mode=mode,
                             out_dir=run_dir / "capsules")
            usage = usage + verdict.usage
            trace.append({"event": "posthoc_verdict", "action": verdict.action, "findings": len(verdict.findings)})
        except Exception as exc:  # noqa: BLE001 - a failed review means no findings
            trace.append({"event": "review_failed", "error": f"{type(exc).__name__}: {exc}"})
        message = (f"Referee reviewed your draft before you report. {verdict_text(verdict, mode)}\n\n"
                   f"{instruction_block(task)}")
        try:
            second, wall = self.run_once(task, run_dir, message, session=first.session_id, trace=trace)
            usage = usage + second.usage(wall)
            revised = parse_submission(second.text)
            if revised is not None:
                draft = revised
            else:
                trace.append({"event": "revision_unparsed"})
        except Exception as exc:  # noqa: BLE001 - keep the draft if the revision run fails
            trace.append({"event": "revision_failed", "error": f"{type(exc).__name__}: {exc}"})
        return verdict, draft, usage


__all__ = ["OpenScienceHost", "RunOutput", "parse_ndjson", "verdict_from_tool_uses", "MCP_SERVER_NAME"]
