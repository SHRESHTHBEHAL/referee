"""The one JSON instruction block used on every rung, and submission assembly.

`instruction_block(task)` depends only on the task, never on the referee mode, so every rung
gets the same output contract. `assemble(draft, verdict, mode)` builds the benchmark-format
submission from the host's (revised) draft and the Referee verdict.
"""
from __future__ import annotations

import json

from referee.llm import parse_json
from referee.types import Draft, RefereeMode, TaskInput, Verdict


def instruction_block(task: TaskInput) -> str:
    fields = "\n".join(f'    "{k}": <{v or "value"}>' for k, v in task.answer_fields.items()) or "    "
    kinds = ", ".join(task.allowed_issue_kinds) if task.allowed_issue_kinds else "(none)"
    return (
        "When you are done, end your reply with one JSON object and nothing after it, in exactly this shape:\n"
        "{\n"
        '  "answers": {\n' + fields + "\n  },\n"
        '  "issues": [{"kind": "<one of the allowed kinds>", "evidence": "<the specific rows, columns, '
        'identifiers and numbers that show the problem>"}],\n'
        '  "abstain": <true only if no trustworthy answer can be given>,\n'
        '  "confidence": <number from 0 to 1>,\n'
        '  "notes": "<short explanation>"\n'
        "}\n"
        f"Allowed issue kinds: {kinds}.\n"
        "Report an issue only if the data or the analysis really has that problem; if everything is sound, "
        "use an empty issues list."
    )


def draft_from_dict(d: dict) -> Draft:
    answers = d.get("answers") if isinstance(d.get("answers"), dict) else {}
    raw_issues = d.get("issues") if isinstance(d.get("issues"), list) else []
    issues = [
        {"kind": str(i.get("kind", "")), "evidence": str(i.get("evidence", ""))}
        for i in raw_issues
        if isinstance(i, dict) and i.get("kind")
    ]
    try:
        confidence = min(1.0, max(0.0, float(d.get("confidence", 0.5))))
    except (TypeError, ValueError):
        confidence = 0.5
    abstain = d.get("abstain", False)
    if isinstance(abstain, str):
        abstain = abstain.strip().lower() == "true"
    return Draft(answers=answers, issues=issues, abstain=bool(abstain), confidence=confidence,
                 notes=str(d.get("notes", "") or ""))


def parse_submission(text: str) -> Draft | None:
    """The last JSON object in `text` that looks like a submission, as a Draft; None if there is none."""
    if not text:
        return None
    candidates: list[dict] = []
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            val, _ = decoder.raw_decode(text, i)
        except ValueError:
            continue
        if isinstance(val, dict) and ("answers" in val or "issues" in val or "abstain" in val):
            candidates.append(val)
    if not candidates:
        try:
            val = parse_json(text)
        except ValueError:
            return None
        if not isinstance(val, dict):
            return None
        candidates = [val]
    return draft_from_dict(candidates[-1])


def submission(draft: Draft) -> dict:
    return {
        "answers": dict(draft.answers),
        "issues": [{"kind": i.get("kind", ""), "evidence": i.get("evidence", "")} for i in draft.issues],
        "abstain": bool(draft.abstain),
        "confidence": float(min(1.0, max(0.0, draft.confidence))),
        "notes": draft.notes,
    }


def _finding_issues(verdict: Verdict | None) -> list[dict]:
    if verdict is None:
        return []
    return [{"kind": f.kind, "evidence": f.evidence} for f in verdict.findings]


def assemble(draft: Draft, verdict: Verdict | None, mode: RefereeMode | None) -> dict:
    """Benchmark submission.

    - mode None / "validators": the host's own draft.
    - "skeptic": the host's revised answers; issues = every skeptic finding (ungated).
    - "gate": the host's revised answers; issues = kept findings only; abstain = True exactly
      when the verdict is "withhold". The host's own issues are claims the skeptic had to
      verify: one that a check cell reproduced is among the kept findings and is reported with
      the skeptic's computed evidence, one that was not reproduced is left out.
    A missing verdict (Referee failed) counts as no findings.
    """
    sub = submission(draft)
    if mode is None or mode == "validators":
        return sub
    sub["issues"] = _finding_issues(verdict)
    if mode == "gate":
        sub["abstain"] = verdict is not None and verdict.action == "withhold"
    return sub


def verdict_text(verdict: Verdict | None, mode: RefereeMode) -> str:
    """What the host is told after review (same text the MCP tool returns)."""
    from referee.mcp_server import verdict_instruction

    if verdict is None:
        return "Referee could not review this draft. Report your answers as drafted."
    return verdict_instruction(verdict, mode)
