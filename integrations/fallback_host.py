"""A small tool-loop agent of our own (the last-resort host), on the same model and with the same
instruction block as every other host.

Each turn the model replies with JSON: `{"action": "run", "code": "..."}` runs a Python cell on a
copy of the task directory (output fed back), `{"action": "answer", "submission": {...}}` ends the
draft. With a referee mode, the draft goes to `referee.review.review`, and one more model turn sees
the verdict and revises. Malformed model output gets one repair retry; after that the run ends with
`HostResult.error` set, never an exception.
"""
from __future__ import annotations

import time

from integrations.host import HostResult
from integrations.instruction import assemble, draft_from_dict, instruction_block, verdict_text
from referee.llm import LLM, parse_json
from referee.sandbox import run_cell
from referee.types import Draft, RefereeMode, TaskInput, Usage, Verdict

SYSTEM = (
    "You are a careful data scientist. You can run Python on the task's data files: the working directory "
    "is a copy of the task directory, pandas and numpy are available. Reply with exactly one JSON object per "
    'turn: {"action": "run", "code": "<python>"} to run code (you will see its output), or '
    '{"action": "answer", "submission": <the final JSON object>} when you are done.'
)
MAX_OUTPUT_CHARS = 6000


class HostError(Exception):
    pass


def _inventory(task: TaskInput) -> str:
    try:
        names = sorted(
            p.relative_to(task.workdir).as_posix()
            for p in task.workdir.rglob("*")
            if p.is_file() and not any(part.startswith(".") for part in p.relative_to(task.workdir).parts)
        )
    except OSError:
        names = []
    return "Files in the task directory: " + (", ".join(names) or "(none)")


class FallbackHost:
    name = "fallback"

    def __init__(self, llm: LLM, referee_llm: LLM, *, max_steps: int = 12, cell_timeout_s: float = 60.0):
        self.llm = llm
        self.referee_llm = referee_llm
        self.max_steps = max_steps
        self.cell_timeout_s = cell_timeout_s

    # -- model turns --------------------------------------------------------------------------------

    def _turn(self, messages: list[dict], usage: list[Usage], trace: list[dict]) -> dict:
        """One model reply parsed as a JSON object, with one repair retry."""
        for attempt in range(2):
            resp = self.llm.complete(SYSTEM, messages, json_mode=True)
            usage.append(resp.usage)
            messages.append({"role": "assistant", "content": resp.text})
            try:
                val = parse_json(resp.text)
                if isinstance(val, dict) and val.get("action") in ("run", "answer"):
                    return val
                raise ValueError("reply is not a run/answer action")
            except ValueError as exc:
                trace.append({"event": "bad_json", "attempt": attempt, "text": resp.text[:500]})
                if attempt == 1:
                    raise HostError(f"model output was not a valid action after one retry: {exc}") from exc
                messages.append({"role": "user", "content": (
                    'That was not a valid reply. Reply with one JSON object: {"action": "run", "code": "..."} '
                    'or {"action": "answer", "submission": {...}}.')})
        raise HostError("unreachable")

    def _draft(self, task: TaskInput, usage: list[Usage], trace: list[dict]) -> tuple[Draft, list[dict]]:
        messages = [{"role": "user", "content": f"{task.prompt}\n\n{_inventory(task)}\n\n{instruction_block(task)}"}]
        for step in range(self.max_steps):
            action = self._turn(messages, usage, trace)
            if action["action"] == "answer":
                sub = action.get("submission")
                if not isinstance(sub, dict):
                    raise HostError("answer action without a submission object")
                trace.append({"event": "draft", "step": step, "submission": sub})
                return draft_from_dict(sub), messages
            code = str(action.get("code", ""))
            res = run_cell(code, task.workdir, timeout_s=self.cell_timeout_s)
            out = (res.stdout + ("\n[stderr]\n" + res.stderr if res.stderr else ""))[:MAX_OUTPUT_CHARS]
            trace.append({"event": "cell", "step": step, "ok": res.ok, "timed_out": res.timed_out})
            messages.append({"role": "user", "content": f"Output:\n{out or '(no output)'}"})
        messages.append({"role": "user", "content": "Step limit reached. Give your final answer now."})
        action = self._turn(messages, usage, trace)
        if action["action"] != "answer" or not isinstance(action.get("submission"), dict):
            raise HostError("no answer within the step limit")
        return draft_from_dict(action["submission"]), messages

    def _revise(self, task: TaskInput, draft: Draft, messages: list[dict], verdict: Verdict | None,
                mode: RefereeMode, usage: list[Usage], trace: list[dict]) -> Draft:
        messages.append({"role": "user", "content": (
            f"Before you report, Referee reviewed your draft. {verdict_text(verdict, mode)}\n\n"
            'Reply with {"action": "answer", "submission": <your final JSON object>}.\n\n' + instruction_block(task))})
        try:
            action = self._turn(messages, usage, trace)
        except HostError:
            trace.append({"event": "revision_failed"})
            return draft
        sub = action.get("submission")
        if action["action"] != "answer" or not isinstance(sub, dict):
            trace.append({"event": "revision_failed"})
            return draft
        trace.append({"event": "revision", "submission": sub})
        return draft_from_dict(sub)

    # -- Host protocol ------------------------------------------------------------------------------

    def solve(self, task: TaskInput, referee_mode: RefereeMode | None) -> HostResult:
        usage: list[Usage] = []
        trace: list[dict] = []
        start = time.monotonic()

        def total() -> Usage:
            u = sum(usage, Usage())
            u.latency_s = time.monotonic() - start
            return u

        try:
            draft, messages = self._draft(task, usage, trace)
            verdict: Verdict | None = None
            if referee_mode is not None:
                from referee.review import review

                try:
                    verdict = review(task, draft, llm=self.referee_llm, mode=referee_mode)
                    usage.append(verdict.usage)
                    trace.append({"event": "verdict", "action": verdict.action,
                                  "findings": len(verdict.findings), "suspicions": len(verdict.suspicions)})
                except Exception as exc:  # noqa: BLE001 - a failed review means no findings
                    trace.append({"event": "review_failed", "error": f"{type(exc).__name__}: {exc}"})
                draft = self._revise(task, draft, messages, verdict, referee_mode, usage, trace)
            return HostResult(submission=assemble(draft, verdict, referee_mode), usage=total(), trace=trace)
        except Exception as exc:  # noqa: BLE001 - hosts report errors, they never raise
            trace.append({"event": "error", "error": f"{type(exc).__name__}: {exc}"})
            return HostResult(submission=None, usage=total(), trace=trace, error=f"{type(exc).__name__}: {exc}")


__all__ = ["FallbackHost", "HostError"]
