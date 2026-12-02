"""Head-to-head: do two papers still disagree once both methods run on the same data?

Each paper's method is a ``ClaimSpec``. Both are re-run on one shared table. If the two claims do not
measure the same thing, the comparison says which rerun is blocked and why, instead of producing a number.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from referee.claims.calc import ClaimSpec, compute, spec_from_dict, spec_to_dict

STEP_FIELDS = ("where", "exclude", "weighting")      # the order changes are applied from paper A to paper B
ROUNDING = 0.15       # two published figures rounded to one decimal can differ from their reruns by this much


@dataclass(frozen=True)
class PaperClaim:
    paper: str
    sentence: str
    published: float
    source: str             # where the paper describes the method
    outcome: str            # what is measured, in words; must match to compare
    unit: str               # must match to compare
    spec: ClaimSpec


def paper_from_dict(d: dict) -> PaperClaim:
    return PaperClaim(paper=str(d["paper"]), sentence=str(d["sentence"]), published=float(d["published"]),
                      source=str(d.get("source", "")), outcome=str(d["outcome"]), unit=str(d["unit"]),
                      spec=spec_from_dict(d["spec"]))


def _side(p: PaperClaim, df: pd.DataFrame) -> dict:
    r = compute(p.spec, df)
    return {"paper": p.paper, "sentence": p.sentence, "source": p.source, "published": p.published,
            "rerun": r.value, "n_rows": r.n_rows, "n_groups": r.n_groups, "blocked": r.blocked,
            "rerun_minus_published": None if r.value is None else r.value - p.published}


def head_to_head(a: PaperClaim, b: PaperClaim, df: pd.DataFrame) -> dict:
    blocked: list[str] = []
    if a.outcome.strip().lower() != b.outcome.strip().lower():
        blocked.append("different_outcome")
    if a.unit.strip().lower() != b.unit.strip().lower():
        blocked.append("different_unit")

    side_a, side_b = _side(a, df), _side(b, df)
    for side in (side_a, side_b):
        if side["blocked"]:
            blocked.append(f"{side['paper']}: {side['blocked']}")

    comparable = not blocked
    result = {"a": side_a, "b": side_b, "comparable": comparable, "blocked": blocked, "steps": [], "summary": []}

    if not comparable:
        why = ", ".join(blocked)
        result["summary"].append(f"We do not have enough to compare these two claims: {why}.")
        return result

    # Walk from paper A's method to paper B's, one field at a time, on the same rows.
    current = spec_to_dict(a.spec)
    target = spec_to_dict(b.spec)
    current["group"] = current["group"] or target["group"]
    value = compute(spec_from_dict(current), df)
    result["steps"].append({"label": f"{a.paper}'s method", "value": value.value, "n_rows": value.n_rows, "moved": 0.0})
    for name in STEP_FIELDS:
        if current[name] == target[name]:
            continue
        before = value.value
        current[name] = target[name]
        if name == "weighting":
            current["group"] = target["group"] or current["group"]
        value = compute(spec_from_dict(current), df)
        if value.value is None:
            result["steps"].append({"label": f"use {b.paper}'s {name}", "value": None, "n_rows": 0,
                                    "moved": None, "blocked": value.blocked})
            break
        result["steps"].append({"label": f"use {b.paper}'s {name}", "value": value.value, "n_rows": value.n_rows,
                                "moved": value.value - before})

    published_gap = abs(a.published - b.published)
    rerun_gap = abs(side_a["rerun"] - side_b["rerun"])
    result["published_gap"], result["rerun_gap"] = published_gap, rerun_gap
    if rerun_gap < published_gap - ROUNDING:
        verdict = "The disagreement shrinks on common data"
    elif rerun_gap > published_gap + ROUNDING:
        verdict = "The disagreement grows on common data"
    else:
        verdict = "The disagreement is about the same on common data"
    result["summary"].append(f"{verdict}: {published_gap:.2f} points as published, {rerun_gap:.2f} when both "
                             f"methods are re-run on the same {len(df)} rows.")
    return result
