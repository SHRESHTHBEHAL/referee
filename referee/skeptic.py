"""The skeptic: a short tool loop that investigates a draft and proposes findings.

Every finding carries a check cell. Whether a finding counts is decided later by the gate,
never here. Malformed model output gets one repair retry and then means "no findings".
"""
from __future__ import annotations

import json
from pathlib import Path

from referee import prompts
from referee.llm import LLM, parse_json
from referee.sandbox import run_cell
from referee.types import Draft, Finding, Suspicion, TaskInput, Usage

PER_FILE_CHARS = 2000
MAX_FILES = 40
FEEDBACK_CHARS = 6000
_TABLE_SUFFIXES = {".csv": ",", ".tsv": "\t"}


def _describe_file(path: Path, rel: str) -> str:
    try:
        size = path.stat().st_size
        raw = path.read_bytes()[: PER_FILE_CHARS * 4]
    except OSError as exc:
        return f"### {rel}\n(unreadable: {exc.__class__.__name__})"
    if b"\x00" in raw[:1024]:
        return f"### {rel}\n({size} bytes, binary)"
    text = raw.decode("utf-8", errors="replace")
    head = f"### {rel} ({size} bytes"
    sep = _TABLE_SUFFIXES.get(path.suffix.lower())
    if sep is not None:
        try:
            import pandas as pd

            df = pd.read_csv(path, sep=sep)
            head += f", {df.shape[0]} rows x {df.shape[1]} columns"
        except Exception:  # noqa: BLE001 - an unparsable table is described as text
            pass
    head += ")\n"
    return (head + text)[:PER_FILE_CHARS]


def inventory(workdir: Path) -> str:
    """Names, shapes and first rows of every file, at most 2,000 characters per file. Never raises."""
    workdir = Path(workdir)
    try:
        files = sorted(
            p for p in workdir.rglob("*")
            if p.is_file() and not any(part.startswith(".") for part in p.relative_to(workdir).parts)
        )
    except OSError:
        return "(working directory could not be listed)"
    if not files:
        return "(no files)"
    parts = [_describe_file(p, str(p.relative_to(workdir))) for p in files[:MAX_FILES]]
    if len(files) > MAX_FILES:
        parts.append(f"... and {len(files) - MAX_FILES} more files not shown")
    return "\n\n".join(parts)


def _render_suspicions(suspicions: list[Suspicion]) -> str:
    if not suspicions:
        return "(none)"
    lines = []
    for s in suspicions:
        hint = f" [possible kind: {s.hint_kind}]" if s.hint_kind else ""
        lines.append(f"- {s.check}: {s.file} @ {s.location}: {s.detail}{hint}")
    return "\n".join(lines)


def render_task(task: TaskInput, draft: Draft, suspicions: list[Suspicion]) -> str:
    fields = "\n".join(f"- {k}: {v}" for k, v in task.answer_fields.items()) or "(none)"
    draft_json = json.dumps(
        {
            "answers": draft.answers,
            "issues": draft.issues,
            "abstain": draft.abstain,
            "confidence": draft.confidence,
            "notes": draft.notes,
        },
        indent=2,
        default=str,
    )
    return (
        f"## Task prompt\n{task.prompt}\n\n"
        f"## Answer fields\n{fields}\n\n"
        f"## Data files (the working directory of every cell)\n{inventory(task.workdir)}\n\n"
        f"## Draft under review\n{draft_json}\n\n"
        f"## Automatic pre-check suspicions (heuristic; verify, do not trust)\n"
        f"{_render_suspicions(suspicions)}\n\n"
        f"## Allowed issue kinds\n{json.dumps(list(task.allowed_issue_kinds))}\n"
    )


def _parse_action(text: str) -> dict | None:
    try:
        val = parse_json(text)
    except ValueError:
        return None
    if not isinstance(val, dict):
        return None
    if val.get("action") == "run" and isinstance(val.get("code"), str) and val["code"].strip():
        return val
    if val.get("action") == "finish" and isinstance(val.get("findings"), list):
        return val
    return None


def _to_findings(raw: list, allowed: list[str]) -> list[Finding]:
    out: list[Finding] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        kind, evidence, check_cell = item.get("kind"), item.get("evidence"), item.get("check_cell")
        if not isinstance(kind, str) or kind not in allowed:
            continue
        if not isinstance(evidence, str) or not evidence.strip():
            continue
        if not isinstance(check_cell, str) or not check_cell.strip():
            continue
        repair = item.get("repair_cell")
        if not isinstance(repair, str) or not repair.strip():
            repair = None
        corrected = item.get("corrected_answers")
        if not isinstance(corrected, dict) or not corrected:
            corrected = None
        out.append(
            Finding(
                kind=kind,
                evidence=evidence.strip(),
                check_cell=check_cell,
                repair_cell=repair,
                corrected_answers=corrected,
                source="skeptic",
            )
        )
    return out


def _feedback(res, steps_left: int) -> str:
    status = "timed out" if res.timed_out else ("ok" if res.ok else f"failed (exit {res.returncode})")
    msg = f"Cell {status}.\nstdout:\n{res.stdout[:FEEDBACK_CHARS] or '(empty)'}\n"
    if res.stderr.strip():
        msg += f"stderr:\n{res.stderr[-2000:]}\n"
    if steps_left <= 1:
        msg += "\n" + prompts.SKEPTIC_LAST_STEP
    else:
        msg += f"\nYou have {steps_left} replies left, including the final finish."
    return msg


def investigate(
    task: TaskInput,
    draft: Draft,
    suspicions: list[Suspicion],
    llm: LLM,
    *,
    max_steps: int = 8,
    timeout_s: float = 30.0,
) -> tuple[list[Finding], Usage]:
    """Returns the skeptic's proposed findings (ungated) and the model usage.

    At most `max_steps` model calls are made, repair retries included. Running out of steps
    without a finish, or two unparsable replies in a row, yields no findings.
    """
    usage = Usage()
    messages: list[dict] = [{"role": "user", "content": render_task(task, draft, suspicions)}]
    calls = 0
    just_repaired = False
    while calls < max_steps:
        resp = llm.complete(prompts.SKEPTIC_SYSTEM, messages, json_mode=True)
        calls += 1
        usage = usage + resp.usage
        action = _parse_action(resp.text)
        if action is None:
            if just_repaired:
                return [], usage
            just_repaired = True
            messages.append({"role": "assistant", "content": resp.text})
            messages.append({"role": "user", "content": prompts.SKEPTIC_REPAIR})
            continue
        just_repaired = False
        if action["action"] == "finish":
            return _to_findings(action["findings"], list(task.allowed_issue_kinds)), usage
        res = run_cell(action["code"], Path(task.workdir), timeout_s=timeout_s)
        messages.append({"role": "assistant", "content": resp.text})
        messages.append({"role": "user", "content": _feedback(res, max_steps - calls)})
    return [], usage
