"""`review`: validators -> skeptic -> gate -> capsules -> verdict.

The verdict's action is computed from the gate's results alone. Model output can propose
findings; it cannot keep one, and it cannot change the action.

Issues the draft raised itself are claims the skeptic must verify (see `referee.skeptic`).
In gate mode one survives only as a kept finding, that is, when a check cell reproduced it;
it is then reported with the skeptic's computed evidence, and the draft's answers stand
unless a kept finding corrects them. A draft issue nobody reproduced is not in the verdict.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from referee.capsule import write_capsules
from referee.gate import gate
from referee.llm import LLM
from referee.skeptic import investigate
from referee.types import Draft, Finding, RefereeMode, Suspicion, TaskInput, Usage, Verdict

MODES = ("validators", "skeptic", "gate")


def _suspicions(workdir: Path) -> list[Suspicion]:
    from referee.validators import run_validators

    try:
        return [s for s in run_validators(Path(workdir)) if isinstance(s, Suspicion)]
    except Exception:  # noqa: BLE001 - a validator bug must not kill a run
        return []


def suspicion_to_finding(s: Suspicion) -> Finding | None:
    """A validator suspicion as a finding with the validator's own deterministic check cell.

    Returns None when the suspicion names no issue kind or has no check cell.
    """
    from referee.validators import cell_for

    if not s.hint_kind:
        return None
    try:
        cell = cell_for(s)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(cell, str) or not cell.strip():
        return None
    return Finding(
        kind=s.hint_kind,
        evidence=s.detail,
        check_cell=cell,
        repair_cell=None,
        corrected_answers=None,
        source="validator",
    )


def _covers(finding: Finding, fields: set[str]) -> bool:
    return fields <= set(finding.corrected_answers or {})


def _merge_corrections(findings: list[Finding]) -> tuple[dict, bool]:
    """All corrected answers merged; the flag is True when two findings disagree on a field."""
    merged: dict = {}
    conflict = False
    for f in findings:
        for key, value in (f.corrected_answers or {}).items():
            if key in merged and merged[key] != value:
                conflict = True
            merged.setdefault(key, value)
    return merged, conflict


def _host_kinds(draft: Draft, fields: set[str]) -> set[str]:
    """Kinds the draft itself raised while still giving a full, non-abstaining answer."""
    if draft.abstain or not fields <= set(draft.answers or {}):
        return set()
    return {i.get("kind") for i in draft.issues or [] if isinstance(i, dict) and i.get("kind")}


def _gate_action(kept: list[Finding], fields: set[str], draft: Draft | None = None) -> tuple[str, dict | None]:
    if not kept:
        return "pass", None
    host_kinds = _host_kinds(draft, fields) if draft is not None else set()
    corrected_kinds = {f.kind for f in kept if f.corrected_answers is not None and _covers(f, fields)}
    for f in kept:
        if f.corrected_answers is not None and _covers(f, fields):
            continue
        # A validator finding carries no correction of its own. It does not force a withhold
        # when a kept finding of the same kind already supplies the full corrected answers.
        if f.source == "validator" and f.kind in corrected_kinds:
            continue
        # A kept finding that reproduces an issue the draft raised itself: the draft's answers
        # were given with that issue in view, so the finding confirms the draft, it does not
        # overturn it. Without a correction of its own it does not force a withhold.
        if f.corrected_answers is None and f.kind in host_kinds:
            continue
        return "withhold", None
    merged, conflict = _merge_corrections(kept)
    if conflict:
        return "withhold", None
    # Only confirmed draft issues were kept: the answers stand as drafted.
    return "revise", merged or dict(draft.answers)


def review(
    task: TaskInput,
    draft: Draft,
    *,
    llm: LLM,
    mode: RefereeMode,
    out_dir: Path | None = None,
) -> Verdict:
    if mode not in MODES:
        raise ValueError(f"unknown referee mode: {mode!r}")
    workdir = Path(task.workdir)
    suspicions = _suspicions(workdir)
    if mode == "validators":
        return Verdict("pass", [], [], suspicions, [], None, Usage())

    proposed, usage = investigate(task, draft, suspicions, llm)
    if mode == "skeptic":
        merged, _ = _merge_corrections(proposed)
        return Verdict(
            action="revise" if proposed else "pass",
            findings=proposed,
            dropped=[],
            suspicions=suspicions,
            capsules=[],
            corrected_answers=merged or None,
            usage=usage,
        )

    allowed = set(task.allowed_issue_kinds)
    candidates = list(proposed)
    seen = {(f.kind, f.check_cell) for f in candidates}
    for s in suspicions:
        f = suspicion_to_finding(s)
        if f is None or f.kind not in allowed or (f.kind, f.check_cell) in seen:
            continue
        seen.add((f.kind, f.check_cell))
        candidates.append(f)

    results = gate(candidates, workdir)
    kept = [r.finding for r in results if r.kept]
    dropped = [r for r in results if not r.kept]
    capsules: list[Path] = []
    if kept:
        target = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="referee_capsules_"))
        capsules = write_capsules(kept, workdir, target)
    action, corrected = _gate_action(kept, set(task.answer_fields), draft)
    return Verdict(
        action=action,
        findings=kept,
        dropped=dropped,
        suspicions=suspicions,
        capsules=capsules,
        corrected_answers=corrected,
        usage=usage,
    )
