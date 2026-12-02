"""Stub hosts for evalkit tests."""
from __future__ import annotations

from integrations.host import HostResult
from referee.types import Usage


class StubHost:
    """Returns a fixed submission (or a callable's result) and records every completed call."""

    name = "stub"

    def __init__(self, submission=None, *, error=None, raises=None, fn=None):
        self.submission = submission if submission is not None else {
            "answers": {}, "issues": [], "abstain": False, "confidence": 0.9, "notes": ""}
        self.error, self.raises, self.fn = error, raises, fn
        self.calls: list = []

    def solve(self, task, referee_mode):
        if self.raises is not None:
            raise self.raises
        result = self.fn(task, referee_mode) if self.fn else HostResult(
            submission=self.submission, usage=Usage(input_tokens=10, output_tokens=5, cost_usd=0.001,
                                                    latency_s=0.1, calls=1), error=self.error)
        self.calls.append((task, referee_mode))
        return result
