"""The skeptic: a short tool loop that investigates a draft and proposes findings.

Every finding carries a check cell. Whether a finding counts is decided later by the gate,
never here. Malformed model output gets one repair retry and then means "no findings".

The loop does not accept a finish until the model has looked: at least one executed cell that
profiles the data files and one that tests the analysis, and a resolution for every issue the
draft itself raised (a finding that reproduces it, or "not reproduced"). Each missing step is
asked for once. Nothing here forces a finding: after the investigation an empty list is
accepted as it is. When a finish carries findings, their check cells are run once and shown
to the model, which then sends the final finish.
"""
from __future__ import annotations

import json
from pathlib import Path

from referee import prompts
from referee.llm import LLM, parse_json
from referee.sandbox import check_once, run_cell
from referee.types import Draft, Finding, Suspicion, TaskInput, Usage

PER_FILE_CHARS = 2000
MAX_FILES = 40
FEEDBACK_CHARS = 6000
PREFLIGHT_CHARS = 1500
DEFAULT_MAX_STEPS = 12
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


def host_issues(draft: Draft, allowed: list[str]) -> list[tuple[str, str, str]]:
    """(id, kind, evidence) for every issue the draft raised under an allowed kind. Ids are H1, H2, ..."""
    out: list[tuple[str, str, str]] = []
    for issue in draft.issues or []:
        if not isinstance(issue, dict):
            continue
        kind = issue.get("kind")
        if isinstance(kind, str) and kind in allowed:
            out.append((f"H{len(out) + 1}", kind, str(issue.get("evidence", "") or "").strip()))
    return out


def _render_host_issues(issues: list[tuple[str, str, str]]) -> str:
    if not issues:
        return "(none)"
    return "\n".join(f"- {hid} [{kind}]: {evidence or '(no evidence given)'}" for hid, kind, evidence in issues)


def _render_kinds(allowed: list[str]) -> str:
    if not allowed:
        return "(none)"
    return "\n".join(f"- {k}: {prompts.KIND_CHECKLIST.get(k, '(no checklist entry; judge by the name)')}" for k in allowed)


def render_task(task: TaskInput, draft: Draft, suspicions: list[Suspicion]) -> str:
    fields = "\n".join(f"- {k}: {v}" for k, v in task.answer_fields.items()) or "(none)"
    allowed = list(task.allowed_issue_kinds)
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
        f"## Issues the draft raised (claims to verify: reproduce each in code, or mark it not reproduced)\n"
        f"{_render_host_issues(host_issues(draft, allowed))}\n\n"
        f"## Automatic pre-check suspicions (heuristic; verify, do not trust)\n"
        f"{_render_suspicions(suspicions)}\n\n"
        f"## Allowed issue kinds, and what to test for each (the checklist)\n{_render_kinds(allowed)}\n\n"
        f"Allowed kinds as a list: {json.dumps(allowed)}\n"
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


def _unresolved(action: dict, issues: list[tuple[str, str, str]]) -> list[str]:
    """Ids of draft issues the finish neither reproduces (by id or by kind) nor marks not reproduced."""
    raw = action.get("findings") or []
    by_id = {str(f.get("host_issue")).strip().upper() for f in raw if isinstance(f, dict) and f.get("host_issue")}
    kinds = {f.get("kind") for f in raw if isinstance(f, dict)}
    nr = action.get("not_reproduced")
    declined = {str(x).strip().upper() for x in nr} if isinstance(nr, list) else set()
    return [hid for hid, kind, _ in issues if hid not in by_id and hid not in declined and kind not in kinds]


def _todo(profiled: bool, tested: bool, unresolved: list[str]) -> dict[str, str]:
    """What is still missing before a finish is accepted: step name -> the sentence asking for it."""
    todo: dict[str, str] = {}
    if not profiled:
        todo["profile"] = prompts.SKEPTIC_NEED_PROFILE
    if not tested:
        todo["test"] = prompts.SKEPTIC_NEED_TEST
    if unresolved:
        todo["host"] = prompts.SKEPTIC_NEED_HOST.format(ids=", ".join(unresolved))
    return todo


def _feedback(res, steps_left: int, todo: dict[str, str] | None = None) -> str:
    status = "timed out" if res.timed_out else ("ok" if res.ok else f"failed (exit {res.returncode})")
    msg = f"Cell {status}.\nstdout:\n{res.stdout[:FEEDBACK_CHARS] or '(empty)'}\n"
    if res.stderr.strip():
        msg += f"stderr:\n{res.stderr[-2000:]}\n"
    if steps_left <= 1:
        msg += "\n" + prompts.SKEPTIC_LAST_STEP
    else:
        msg += f"\nYou have {steps_left} replies left, including the final finish."
        if todo:
            msg += " Still required before a finish is accepted: " + "; ".join(todo.values()) + "."
    return msg


def _preflight(findings: list[Finding], workdir: Path, timeout_s: float) -> str:
    """Runs each proposed check cell once on a copy of the data and reports what happened."""
    parts = []
    for i, f in enumerate(findings, 1):
        try:
            run = check_once(f.check_cell, workdir, timeout_s=timeout_s)
            res = run.result
            if res.timed_out:
                outcome = "timed out"
            elif run.reproduced is None:
                outcome = "failed to run or did not define check()"
            else:
                outcome = f"check() returned {bool(run.reproduced)}"
            text = f"Finding {i} [{f.kind}]: {outcome}.\nstdout:\n{res.stdout[:PREFLIGHT_CHARS] or '(empty)'}\n"
            if run.reproduced is None and res.stderr.strip():
                text += f"stderr:\n{res.stderr[-800:]}\n"
        except Exception as exc:  # noqa: BLE001 - a sandbox failure is reported, not raised
            text = f"Finding {i} [{f.kind}]: could not be run ({exc.__class__.__name__}).\n"
        parts.append(text)
    return prompts.SKEPTIC_PREFLIGHT.format(results="\n".join(parts))


def investigate(
    task: TaskInput,
    draft: Draft,
    suspicions: list[Suspicion],
    llm: LLM,
    *,
    max_steps: int = DEFAULT_MAX_STEPS,
    timeout_s: float = 30.0,
) -> tuple[list[Finding], Usage]:
    """Returns the skeptic's proposed findings (ungated) and the model usage.

    At most `max_steps` model calls are made, repair retries and push-backs included. Running
    out of steps without a finish, or two unparsable replies in a row, yields no findings.
    """
    usage = Usage()
    allowed = list(task.allowed_issue_kinds)
    issues = host_issues(draft, allowed)
    messages: list[dict] = [{"role": "user", "content": render_task(task, draft, suspicions)}]
    calls = 0
    just_repaired = False
    profiled = tested = preflighted = False
    asked: set[str] = set()  # missing steps already asked for; each is asked for once
    while calls < max_steps:
        resp = llm.complete(prompts.SKEPTIC_SYSTEM, messages, json_mode=True)
        calls += 1
        usage = usage + resp.usage
        left = max_steps - calls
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
            todo = _todo(profiled, tested, _unresolved(action, issues))
            new = {k: v for k, v in todo.items() if k not in asked}
            if new and left >= 2:
                asked |= set(new)
                messages.append({"role": "assistant", "content": resp.text})
                messages.append({"role": "user", "content": prompts.SKEPTIC_NOT_YET.format(missing="; ".join(new.values()))})
                continue
            findings = _to_findings(action["findings"], allowed)
            if findings and not preflighted and left >= 1:
                preflighted = True
                messages.append({"role": "assistant", "content": resp.text})
                messages.append({"role": "user", "content": _preflight(findings, Path(task.workdir), timeout_s)})
                continue
            return findings, usage
        res = run_cell(action["code"], Path(task.workdir), timeout_s=timeout_s)
        if res.ok and res.stdout.strip():
            purpose = action.get("purpose")
            if purpose not in ("profile", "test"):
                purpose = "test" if profiled else "profile"
            profiled = profiled or purpose == "profile"
            tested = tested or purpose == "test"
        messages.append({"role": "assistant", "content": resp.text})
        messages.append({"role": "user", "content": _feedback(res, left, _todo(profiled, tested, []))})
    return [], usage
