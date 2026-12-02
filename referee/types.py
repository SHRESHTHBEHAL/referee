"""Shared contracts used by every Referee component."""
from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


@dataclass
class TaskInput:
    workdir: Path
    prompt: str
    answer_fields: dict[str, str]
    allowed_issue_kinds: list[str]


@dataclass
class Draft:
    answers: dict
    issues: list[dict]
    abstain: bool
    confidence: float
    notes: str


@dataclass
class Suspicion:
    check: str
    file: str
    location: str
    detail: str
    hint_kind: str | None


@dataclass
class Finding:
    kind: str
    evidence: str
    check_cell: str
    repair_cell: str | None
    corrected_answers: dict | None
    source: str  # "validator" | "skeptic"


@dataclass
class GateResult:
    finding: Finding
    kept: bool
    reason: str
    stdout: str


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    calls: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
            latency_s=self.latency_s + other.latency_s,
            calls=self.calls + other.calls,
        )


@dataclass
class Verdict:
    action: str  # "pass" | "revise" | "withhold"
    findings: list[Finding]
    dropped: list[GateResult]
    suspicions: list[Suspicion]
    capsules: list[Path]
    corrected_answers: dict | None
    usage: Usage


RefereeMode = Literal["validators", "skeptic", "gate"]


def to_json(obj: Any) -> Any:
    """Convert a dataclass (recursively) to a JSON-safe value. Paths become strings."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_json(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    return obj


def _convert(tp: Any, value: Any) -> Any:
    if value is None:
        return None
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is types.UnionType:
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return _convert(args[0], value) if len(args) == 1 else value
    if origin is list:
        (inner,) = typing.get_args(tp) or (Any,)
        return [_convert(inner, v) for v in value]
    if tp is Path:
        return Path(value)
    if dataclasses.is_dataclass(tp):
        return from_json(tp, value)
    return value


def from_json(cls: type, d: dict) -> Any:
    """Inverse of to_json for a dataclass type."""
    hints = typing.get_type_hints(cls)
    kwargs = {f.name: _convert(hints[f.name], d[f.name]) for f in dataclasses.fields(cls) if f.name in d}
    return cls(**kwargs)
