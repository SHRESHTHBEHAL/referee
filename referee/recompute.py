"""Claim recomputation: recompute a stated number from the raw rows and report the gap.

Every value in the result is parsed from the output of a sandboxed cell. Text written by the
model is never used as a value, and a value counts only if it is tied to the data: it is not
written as a number in the cell, and it changes when the cell runs on a perturbed copy.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from referee import prompts
from referee.gate import perturbed_copy, source_numbers
from referee.llm import LLM, parse_json
from referee.sandbox import run_cell
from referee.skeptic import inventory
from referee.types import Usage

CLAIM_SENTINEL = "__CLAIM__"
VARIANT_SENTINEL = "__VARIANT__"
MAX_VARIANTS = 4
_NUMBER = re.compile(r"\d+(?:\.\d+)?|\.\d+")


class RecomputeFailed(Exception):
    """No cell produced a usable `__CLAIM__` line within the step budget."""


@dataclass
class Recomputation:
    stated: float
    recomputed: float
    gap: float
    cell: str
    stdout: str
    variants: list[dict]
    usage: Usage
    # Deterministic second opinion from referee.claims: does the calculator reach the same number from
    # the cell's own description of its calculation, and which single choice moves it. None if not run.
    stress: dict | None = None


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _sentinel_payloads(stdout: str, sentinel: str) -> list[dict]:
    out = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith(sentinel):
            continue
        try:
            val = json.loads(line[len(sentinel):])
        except ValueError:
            continue
        if isinstance(val, dict):
            out.append(val)
    return out


def _stated_in_claim(stated: float, claim: str) -> bool:
    """The stated value must be a number that is written in the claim (sign aside)."""
    for tok in _NUMBER.findall(claim.replace(",", "")):
        if math.isclose(abs(stated), float(tok), rel_tol=1e-9, abs_tol=1e-12):
            return True
    return False


def _same(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def _written_in_source(value: float, cell: str, allowed: int = 0) -> bool:
    """The value is written as a number in the cell's source more than `allowed` times."""
    return sum(1 for lit in source_numbers(cell) if _same(abs(value), lit)) > allowed


def _claim_payload(res) -> tuple[tuple[float, float] | None, str]:
    payloads = _sentinel_payloads(res.stdout, CLAIM_SENTINEL)
    if len(payloads) != 1:
        return None, f"expected exactly one {CLAIM_SENTINEL} line with a JSON object, found {len(payloads)}"
    stated, recomputed = _number(payloads[0].get("stated")), _number(payloads[0].get("recomputed"))
    if stated is None or recomputed is None:
        return None, f'the {CLAIM_SENTINEL} line needs finite numbers for "stated" and "recomputed"'
    return (stated, recomputed), ""


def _run_claim_cell(
    cell: str, data_dir: Path, claim: str, timeout_s: float, perturbed: Path | None = None
) -> tuple[tuple[float, float, str] | None, str]:
    """((stated, recomputed, stdout), "") on success, else (None, a description of the problem).

    The recomputed value must come from the data: it may not be written as a number in the
    cell (the stated value may appear once, for a claim that is exactly right), and it must
    change when the same cell runs on `perturbed` (rows shuffled, numeric columns rescaled).
    """
    res = run_cell(cell, data_dir, timeout_s=timeout_s)
    if res.timed_out:
        return None, f"the cell timed out after {timeout_s:g} s"
    if not res.ok:
        return None, "the cell raised an error:\n" + res.stderr[-1500:]
    values, problem = _claim_payload(res)
    if values is None:
        return None, problem
    stated, recomputed = values
    if not _stated_in_claim(stated, claim):
        return None, f'"stated" was {stated!r}, which is not a number written in the claim'
    if _written_in_source(recomputed, cell, allowed=1 if _same(abs(recomputed), abs(stated)) else 0):
        return None, (
            f'"recomputed" was {recomputed!r}, a number that is written in the cell itself; '
            "it must be computed from the data files, never hard-coded"
        )
    if perturbed is not None:
        other, _ = _claim_payload(run_cell(cell, perturbed, timeout_s=timeout_s))
        if other is None or _same(other[1], recomputed):
            return None, (
                '"recomputed" did not change when the cell was re-run on a copy of the data with the '
                "rows shuffled and every numeric column rescaled, so it does not depend on the data"
            )
    return (stated, recomputed, res.stdout), ""


def _variant_cells(text: str) -> list[str] | None:
    try:
        val = parse_json(text)
    except ValueError:
        return None
    if isinstance(val, dict):
        val = val.get("variants")
    if not isinstance(val, list):
        return None
    cells = []
    for item in val:
        if isinstance(item, dict):
            item = item.get("cell")
        if isinstance(item, str) and item.strip():
            cells.append(item)
    return cells[:MAX_VARIANTS]


def _variant_payload(res) -> dict | None:
    if not res.ok:
        return None
    for payload in _sentinel_payloads(res.stdout, VARIANT_SENTINEL):
        value, rows = _number(payload.get("value")), _number(payload.get("rows_used"))
        label = payload.get("label")
        if value is None or rows is None or not isinstance(label, str) or not label.strip():
            continue
        return {"label": label.strip(), "value": value, "rows_used": int(rows)}
    return None


def _run_variant(cell: str, data_dir: Path, timeout_s: float, perturbed: Path | None = None) -> dict | None:
    """A variant whose value is hard-coded, or unchanged on the perturbed copy, is skipped."""
    variant = _variant_payload(run_cell(cell, data_dir, timeout_s=timeout_s))
    if variant is None or _written_in_source(variant["value"], cell):
        return None
    if perturbed is not None:
        other = _variant_payload(run_cell(cell, perturbed, timeout_s=timeout_s))
        if other is None or _same(other["value"], variant["value"]):
            return None
    return {**variant, "cell": cell}


def recompute_claim(
    data_dir: Path,
    claim: str,
    llm: LLM,
    *,
    max_steps: int = 6,
    timeout_s: float = 60.0,
) -> Recomputation:
    """Raises RecomputeFailed when no claim cell works within `max_steps` model calls.

    The last model call is reserved for the variants request, so at most `max_steps - 1`
    attempts are made at the claim cell. Variants are optional: a malformed variants reply
    or a failing variant cell is skipped.
    """
    data_dir = Path(data_dir)
    tmp = Path(tempfile.mkdtemp(prefix="referee_perturbed_"))
    try:
        # No tabular file means nothing to perturb: the data-dependence re-run is skipped.
        perturbed = tmp / "data" if perturbed_copy(data_dir, tmp / "data") else None
        return _recompute(data_dir, claim, llm, max_steps, timeout_s, perturbed)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _second_opinion(spec_payload, data_dir: Path, stated: float, recomputed: float) -> dict | None:
    """Run the deterministic calculator on the cell's own description. Never raises, never calls a model."""
    if spec_payload is None:
        return None
    from referee.claims.crosscheck import cross_check

    return cross_check(spec_payload, data_dir, stated, recomputed)


def _recompute(
    data_dir: Path, claim: str, llm: LLM, max_steps: int, timeout_s: float, perturbed: Path | None
) -> Recomputation:
    usage = Usage()
    messages: list[dict] = [{
        "role": "user",
        "content": f"## Claim\n{claim}\n\n## Data files (the working directory of every cell)\n{inventory(data_dir)}\n",
    }]
    attempts = max(1, max_steps - 1)
    found: tuple[float, float, str] | None = None
    cell = ""
    spec_payload = None
    problem = "no attempt was made"
    for _ in range(attempts):
        resp = llm.complete(prompts.RECOMPUTE_SYSTEM, messages, json_mode=True)
        usage = usage + resp.usage
        try:
            val = parse_json(resp.text)
            cell = val.get("cell") if isinstance(val, dict) else None
            spec_payload = val.get("spec") if isinstance(val, dict) else None
        except ValueError:
            cell = None
            spec_payload = None
        if isinstance(cell, str) and cell.strip():
            found, problem = _run_claim_cell(cell, data_dir, claim, timeout_s, perturbed)
        else:
            problem = 'the reply was not a JSON object with a "cell" string'
        if found is not None:
            break
        messages.append({"role": "assistant", "content": resp.text})
        messages.append({"role": "user", "content": prompts.RECOMPUTE_REPAIR.format(problem=problem)})
    if found is None:
        raise RecomputeFailed(f"no usable claim cell after {attempts} attempts; last problem: {problem}")
    stated, recomputed, stdout = found

    variants: list[dict] = []
    if max_steps >= 2:
        messages.append({"role": "assistant", "content": json.dumps({"cell": cell})})
        messages.append({"role": "user", "content": prompts.RECOMPUTE_VARIANTS_ASK.format(stdout=stdout[:4000])})
        resp = llm.complete(prompts.RECOMPUTE_SYSTEM, messages, json_mode=True)
        usage = usage + resp.usage
        for vcell in _variant_cells(resp.text) or []:
            variant = _run_variant(vcell, data_dir, timeout_s, perturbed)
            if variant is not None:
                variants.append(variant)

    return Recomputation(
        stated=stated,
        recomputed=recomputed,
        gap=recomputed - stated,
        cell=cell,
        stdout=stdout,
        variants=variants,
        usage=usage,
        stress=_second_opinion(spec_payload, data_dir, stated, recomputed),
    )
