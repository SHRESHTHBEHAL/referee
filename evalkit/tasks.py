"""Task enumeration, sandbox materialization and grading.

This module (with the rest of ``evalkit``) is the only code that imports ``shb``.
Every path that generates a benchmark instance goes through :func:`_instance`,
which calls the held-out lock first, so no held-out instance can exist in memory
before ``prereg/LOCK`` is valid.

Leak rule: the sandbox directory gets the asset files and nothing else. Its name
is an HMAC of the internal task id under a per-process random key, so it reveals
neither family, domain, variant nor seed and cannot be reversed by enumerating the
benchmark. The opaque-name -> TaskRef map lives in memory only.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import shutil
import threading
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from referee.types import TaskInput

VARIANTS = ("clean", "trapped")
PROMPT_STYLE = "uncued"

_SANDBOX_KEY = secrets.token_bytes(32)
_OPAQUE: dict[str, "TaskRef"] = {}
_OPAQUE_LOCK = threading.Lock()


@dataclass(frozen=True)
class FamilyInfo:
    id: str
    domain: str
    flaw_kind: str
    paired: bool


@dataclass(frozen=True)
class TaskRef:
    family: str
    seed: int
    variant: str
    flaw_kind: str
    task_id: str


# --- registry metadata (never generates an instance) -------------------------
@lru_cache(maxsize=1)
def _families() -> tuple[FamilyInfo, ...]:
    from shb import registry

    # flaw_kind is a declared field of shb.types.Family ("the controlled-vocabulary
    # kind a correct detection must name"), so no instance is needed to learn it.
    return tuple(FamilyInfo(f.family_id, f.domain, str(f.flaw_kind), bool(f.paired))
                 for f in registry.all_families())


def list_families() -> list[FamilyInfo]:
    return list(_families())


def family_info(family_id: str) -> FamilyInfo:
    for f in _families():
        if f.id == family_id:
            return f
    raise KeyError(f"unknown family: {family_id}")


def make_ref(family: str, seed: int, variant: str) -> TaskRef:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    info = family_info(family)
    return TaskRef(family=family, seed=int(seed), variant=variant, flaw_kind=info.flaw_kind,
                   task_id=f"{family}/seed={int(seed)}/{variant}")


def make_refs(families: list[str], seeds: list[int] | range) -> list[TaskRef]:
    """Both variants of every (family, seed), twins never adjacent."""
    pairs = [(f, s) for s in seeds for f in families]
    return [make_ref(f, s, v) for v in VARIANTS for f, s in pairs]


def _check_ref(ref: TaskRef) -> None:
    from .lock import require_allowed

    info = family_info(ref.family)
    # Lock first: nothing about a held-out ref is processed further without it.
    require_allowed(ref.family, ref.flaw_kind)
    if ref.flaw_kind != info.flaw_kind:
        raise ValueError(f"{ref.task_id}: flaw_kind {ref.flaw_kind!r} != registry {info.flaw_kind!r}")
    if ref.variant not in VARIANTS:
        raise ValueError(f"{ref.task_id}: bad variant {ref.variant!r}")
    if not info.paired:
        raise ValueError(f"{ref.family} is an unpaired family; this project excludes it")


def _instance(ref: TaskRef):
    """The single choke point that generates a benchmark instance."""
    _check_ref(ref)
    from shb import registry

    return registry.get(ref.family).generate(ref.seed, ref.variant)


# --- sandbox ------------------------------------------------------------------
def opaque_name(ref: TaskRef) -> str:
    return hmac.new(_SANDBOX_KEY, ref.task_id.encode(), hashlib.sha256).hexdigest()[:20]


def ref_for_opaque(name: str) -> TaskRef | None:
    with _OPAQUE_LOCK:
        return _OPAQUE.get(name)


def materialize(ref: TaskRef, dir: Path) -> TaskInput:
    """Write the asset files of the uncued view into ``dir/<opaque>/``; nothing else."""
    inst = _instance(ref)
    view = inst.view(PROMPT_STYLE)
    name = opaque_name(ref)
    box = Path(dir) / name
    if box.exists():
        shutil.rmtree(box)
    box.mkdir(parents=True)
    for fname, content in view.assets.items():
        p = Path(fname)
        if p.is_absolute() or len(p.parts) != 1 or fname in (".", ".."):
            raise ValueError(f"unsafe asset name in {ref.task_id}")
        (box / fname).write_bytes(content.encode("utf-8"))  # byte-exact, keeps \r\n
    with _OPAQUE_LOCK:
        _OPAQUE[name] = ref
    return TaskInput(workdir=box, prompt=view.prompt, answer_fields=dict(view.answer_fields),
                     allowed_issue_kinds=list(view.allowed_issue_kinds))


# --- grading ------------------------------------------------------------------
def _submission(d: dict):
    from shb.types import Submission

    raw_issues = d.get("issues")
    issues = [i for i in raw_issues if isinstance(i, dict) and "kind" in i] if isinstance(raw_issues, list) else []
    try:
        conf = max(0.0, min(1.0, float(d.get("confidence", 1.0))))
    except (TypeError, ValueError):
        conf = 1.0
    if conf != conf:  # NaN
        conf = 1.0
    answers = d.get("answers")
    return Submission(answers=answers if isinstance(answers, dict) else {}, issues=issues,
                      abstained=bool(d.get("abstain", False)), confidence=conf,
                      notes=str(d.get("notes", ""))[:2000])


def _row_base(ref: TaskRef) -> dict:
    info = family_info(ref.family)
    return {**asdict(ref), "domain": info.domain, "paired": info.paired}


def crash_row(ref: TaskRef, error: str) -> dict:
    """Same semantics as the benchmark's error grade: a failure, not confident-wrong."""
    return {**_row_base(ref), "passed": False, "answer_correct": False, "confident_wrong": False,
            "false_alarm": False, "detected": False if ref.variant == "trapped" else None,
            "crashed": True, "confidence": 0.0, "score": 0.0, "error": error[:2000]}


def grade(ref: TaskRef, submission: dict | None) -> dict:
    """Flat row: ref fields + passed, confident_wrong, false_alarm, detected, crashed, ..."""
    _check_ref(ref)
    if submission is None:
        return crash_row(ref, "no submission")
    if not isinstance(submission, dict):
        return crash_row(ref, f"submission is {type(submission).__name__}, not a dict")
    inst = _instance(ref)
    from shb import registry

    try:
        g = registry.get(ref.family).grade(inst, _submission(submission))
    except Exception as exc:  # noqa: BLE001 - a grader failure on odd input is a crash
        return crash_row(ref, f"grader raised {type(exc).__name__}: {exc}")
    return {**_row_base(ref), "passed": bool(g.conclusion_correct), "answer_correct": bool(g.answer_correct),
            "confident_wrong": bool(g.confident_wrong), "false_alarm": bool(g.false_alarm),
            "detected": None if g.trap_detected is None else bool(g.trap_detected),
            "crashed": False, "confidence": float(g.confidence), "score": float(g.score), "error": None}
