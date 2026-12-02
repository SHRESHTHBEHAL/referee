"""Stress test: change one analysis choice at a time and show what it does to the number.

    uv run python -m referee.claims.stress examples/claims/synthetic_claim.json examples/claims/synthetic_panel.csv

Every sentence printed is built from the computed numbers. Nothing here calls a model.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from referee.claims.calc import ClaimSpec, compute, spec_from_dict, spec_to_dict

EXPLAINS_WITHIN = 0.05      # a change "lands on" the stated value only if it comes this close


def _apply(base: ClaimSpec, fields: dict) -> ClaimSpec:
    d = spec_to_dict(base)
    d.update(fields)
    return spec_from_dict(d)


def one_at_a_time(base: ClaimSpec, changes: list[dict], df: pd.DataFrame) -> list[dict]:
    """Row 0 is the baseline. Each later row applies its own change to the baseline; changes never stack.

    A change that sets two fields at once is marked ``combined`` so it is never described as a single choice.
    """
    b = compute(base, df)
    rows = [{"label": base.label or "baseline", "value": b.value, "diff_from_base": 0.0 if b.value is not None else None,
             "n_rows": b.n_rows, "n_groups": b.n_groups, "sign_changed": False, "blocked": b.blocked, "combined": False}]
    for change in changes:
        r = compute(_apply(base, change.get("set", {})), df)
        ok = r.value is not None and b.value is not None
        rows.append({
            "label": str(change.get("label", "change")),
            "value": r.value,
            "diff_from_base": (r.value - b.value) if ok else None,
            "n_rows": r.n_rows,
            "n_groups": r.n_groups,
            "sign_changed": bool(ok and (r.value > 0) != (b.value > 0)),
            "blocked": r.blocked,
            # a change that sets more than one field is a combination, and is reported as one
            "combined": len(change.get("set", {})) > 1,
        })
    return rows


def _sign(x: float) -> str:
    return "positive" if x > 0 else ("negative" if x < 0 else "zero")


def explain(rows: list[dict], stated: float | None = None) -> list[str]:
    out: list[str] = []
    base = rows[0]
    if base["value"] is None:
        return [f"The baseline could not be computed ({base['blocked']}), so nothing can be compared."]
    for r in rows[1:]:
        if r["value"] is None:
            out.append(f"{r['label']}: could not be computed ({r['blocked']}).")
            continue
        moved = abs(r["diff_from_base"])
        tail = (f"The sign changes from {_sign(base['value'])} to {_sign(r['value'])}." if r["sign_changed"]
                else f"The sign stays {_sign(base['value'])}.")
        out.append(f"{r['label']}: changes the estimate by {moved:.2f} percentage points "
                   f"({base['value']:+.2f} to {r['value']:+.2f}, {r['n_rows']} observations). {tail}")
    if stated is not None:
        out.append(f"The gap from the stated {stated:+.2f} is {abs(base['value'] - stated):.2f} percentage points.")
        done = [r for r in rows[1:] if r["value"] is not None]
        single = [r for r in done if not r.get("combined") and abs(r["value"] - stated) <= EXPLAINS_WITHIN]
        if single:
            out.append("One change alone lands on the stated value: " + "; ".join(r["label"] for r in single) + ".")
        else:
            out.append("No single change lands on the stated value.")
        combos = [r for r in done if r.get("combined")]
        if combos:
            best = min(combos, key=lambda r: abs(r["value"] - stated))
            out.append(f"The closest combination is \"{best['label']}\": {best['value']:+.2f}, "
                       f"{abs(best['value'] - stated):.2f} points from the stated value.")
    return out


def render(rows: list[dict]) -> str:
    def num(x, fmt):
        return "blocked" if x is None else format(x, fmt)
    width = max(len(r["label"]) for r in rows)
    lines = [f"{'setting'.ljust(width)}  {'value':>8}  {'diff':>7}  {'rows':>5}  {'groups':>6}"]
    for r in rows:
        groups = "" if r["n_groups"] is None else str(r["n_groups"])
        lines.append(f"{r['label'].ljust(width)}  {num(r['value'], '+8.2f'):>8}  {num(r['diff_from_base'], '+7.2f'):>7}"
                     f"  {r['n_rows']:>5}  {groups:>6}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m referee.claims.stress <claim.json> <data.csv>", file=sys.stderr)
        return 2
    claim = json.loads(Path(argv[0]).read_text())
    df = pd.read_csv(argv[1])
    rows = one_at_a_time(spec_from_dict(claim["spec"]), claim.get("changes", []), df)
    if claim.get("sentence"):
        print(f"Claim: {claim['sentence']}\n")
    print(render(rows))
    print()
    for line in explain(rows, claim.get("stated")):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
