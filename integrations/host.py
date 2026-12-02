"""Host contract shared by every host and by the evaluation runner.

A host takes one task and returns a benchmark-format submission. It never
receives the family id, the domain, the variant or any grading field.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from referee.types import RefereeMode, TaskInput, Usage


@dataclass
class HostResult:
    submission: dict | None
    usage: Usage = field(default_factory=Usage)
    trace: list[dict] = field(default_factory=list)
    error: str | None = None


class Host(Protocol):
    name: str

    def solve(self, task: TaskInput, referee_mode: RefereeMode | None) -> HostResult: ...
