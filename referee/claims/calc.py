"""A claim as a calculation anyone can read: what is averaged, which rows count, how they are weighted.

The calculator is deliberately small. It computes a filtered average with one of two weightings:

- ``rows``: every row counts equally;
- ``groups``: every group counts equally (the mean of each group's mean).

It never raises on bad input. A calculation that cannot run returns ``blocked`` with a fixed reason,
so a caller can say exactly why a number is missing instead of guessing one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

OPS = (">=", ">", "<=", "<", "==", "!=", "in", "not_in")
WEIGHTINGS = ("rows", "groups")


@dataclass(frozen=True)
class ClaimSpec:
    measure: str                    # column that is averaged
    where: tuple = ()               # conditions, all must hold: {"column", "op", "value"}
    weighting: str = "rows"         # "rows" | "groups"
    group: str | None = None        # required when weighting == "groups"
    exclude: tuple = ()             # condition-lists; a row is left out if every condition in any one list holds
    label: str = ""


@dataclass(frozen=True)
class CalcResult:
    value: float | None             # None when blocked
    n_rows: int                     # observations used
    n_groups: int | None
    blocked: str | None             # None, "missing_column:<name>", "no_rows", "group_required", "bad_spec:<why>"


def _freeze(value: Any) -> Any:
    """Lists become tuples so a spec is hashable and two equal specs compare equal."""
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def _cond(d: dict) -> tuple:
    return (str(d["column"]), str(d["op"]), _freeze(d["value"]))


def _cond_dict(c: tuple) -> dict:
    column, op, value = c
    return {"column": column, "op": op, "value": list(value) if isinstance(value, tuple) else value}


def spec_from_dict(d: dict) -> ClaimSpec:
    return ClaimSpec(
        measure=str(d["measure"]),
        where=tuple(_cond(c) for c in d.get("where", ())),
        weighting=str(d.get("weighting", "rows")),
        group=d.get("group"),
        exclude=tuple(tuple(_cond(c) for c in group) for group in d.get("exclude", ())),
        label=str(d.get("label", "")),
    )


def spec_to_dict(spec: ClaimSpec) -> dict:
    return {
        "measure": spec.measure,
        "where": [_cond_dict(c) for c in spec.where],
        "weighting": spec.weighting,
        "group": spec.group,
        "exclude": [[_cond_dict(c) for c in group] for group in spec.exclude],
        "label": spec.label,
    }


def _columns(spec: ClaimSpec) -> list[str]:
    cols = [spec.measure]
    cols += [c[0] for c in spec.where]
    cols += [c[0] for group in spec.exclude for c in group]
    if spec.weighting == "groups" and spec.group:
        cols.append(spec.group)
    return cols


def _mask(df: pd.DataFrame, cond: tuple) -> pd.Series:
    column, op, value = cond
    s = df[column]
    if op == ">=":
        return s >= value
    if op == ">":
        return s > value
    if op == "<=":
        return s <= value
    if op == "<":
        return s < value
    if op == "==":
        return s == value
    if op == "!=":
        return s != value
    values = list(value) if isinstance(value, (tuple, list)) else [value]
    return s.isin(values) if op == "in" else ~s.isin(values)


def _blocked(reason: str) -> CalcResult:
    return CalcResult(value=None, n_rows=0, n_groups=None, blocked=reason)


def compute(spec: ClaimSpec, df: pd.DataFrame) -> CalcResult:
    if spec.weighting not in WEIGHTINGS:
        return _blocked(f"bad_spec:weighting={spec.weighting}")
    for cond in list(spec.where) + [c for group in spec.exclude for c in group]:
        if cond[1] not in OPS:
            return _blocked(f"bad_spec:op={cond[1]}")
    if spec.weighting == "groups" and not spec.group:
        return _blocked("group_required")
    for col in _columns(spec):
        if col not in df.columns:
            return _blocked(f"missing_column:{col}")

    try:
        keep = pd.Series(True, index=df.index)
        for cond in spec.where:
            keep &= _mask(df, cond)
        for group in spec.exclude:
            if not group:
                continue
            out = pd.Series(True, index=df.index)
            for cond in group:
                out &= _mask(df, cond)
            keep &= ~out
        used = df[keep]
        used = used[pd.to_numeric(used[spec.measure], errors="coerce").notna()]
        values = pd.to_numeric(used[spec.measure], errors="coerce")
    except (TypeError, ValueError) as exc:          # e.g. comparing text with a number
        return _blocked(f"bad_spec:{type(exc).__name__}")

    if len(used) == 0:
        return _blocked("no_rows")

    n_groups = int(used[spec.group].nunique()) if spec.group and spec.group in used.columns else None
    if spec.weighting == "groups":
        value = float(values.groupby(used[spec.group]).mean().mean())
    else:
        value = float(values.mean())
    return CalcResult(value=value, n_rows=int(len(used)), n_groups=n_groups, blocked=None)
