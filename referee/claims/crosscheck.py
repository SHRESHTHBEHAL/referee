"""Check a recomputed number a second way, and stress-test it, without a model.

When a recomputation cell arrives with a description of its own calculation (a claim spec), the
deterministic calculator re-runs that description on the same file. Two things come out:

- a cross-check: does the calculator reach the number the cell printed? If not, the cell and its
  own description disagree, and the caller should not trust either without looking;
- a stress test: the same calculation with one choice changed at a time.

Nothing here raises. Anything that cannot be done is reported as ``unavailable`` with the reason.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from referee.claims.calc import compute, spec_from_dict, spec_to_dict
from referee.claims.stress import explain, one_at_a_time

AGREE_ABS = 0.01        # the cell and the calculator agree if they are this close...
AGREE_REL = 0.005       # ...or within half a percent of each other
MAX_CHANGES = 8
TABLE_SUFFIXES = (".csv", ".tsv")


def _unavailable(why: str) -> dict:
    return {"status": "unavailable", "reason": why, "calculator_value": None, "spec": None,
            "file": None, "rows": [], "sentences": []}


def _pick_file(data_dir: Path, name: str | None) -> Path | None:
    data_dir = Path(data_dir)
    if name:
        path = (data_dir / str(name)).resolve()
        # only a file directly inside the data directory; never a path that climbs out of it
        return path if path.parent == data_dir.resolve() and path.is_file() else None
    tables = sorted(p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in TABLE_SUFFIXES)
    return tables[0] if len(tables) == 1 else None


def _changes(payload: dict, spec) -> list[dict]:
    out: list[dict] = []
    for c in payload.get("changes") or []:
        if isinstance(c, dict) and isinstance(c.get("set"), dict) and c["set"]:
            out.append({"label": str(c.get("label") or "alternative"), "set": c["set"]})
    # the one alternative that applies to any grouped table: flip the weighting
    if spec.group and not any("weighting" in c["set"] and len(c["set"]) == 1 for c in out):
        other = "groups" if spec.weighting == "rows" else "rows"
        label = f"every {spec.group} counts equally" if other == "groups" else "every row counts equally"
        out.insert(0, {"label": label, "set": {"weighting": other}})
    return out[:MAX_CHANGES]


def cross_check(payload, data_dir: Path, stated: float | None, recomputed: float | None) -> dict:
    """``payload`` is {"spec": {...}, "file"?: name, "changes"?: [...]}, or a bare spec dict."""
    try:
        if not isinstance(payload, dict):
            return _unavailable("the cell came with no description of its calculation")
        spec_dict = payload["spec"] if isinstance(payload.get("spec"), dict) else payload
        if "measure" not in spec_dict:
            return _unavailable("the description does not say what is measured")
        spec = spec_from_dict(spec_dict)
        path = _pick_file(Path(data_dir), payload.get("file"))
        if path is None:
            return _unavailable("could not tell which data file the description refers to")
        df = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",")

        base = compute(spec, df)
        result = {"file": path.name, "spec": spec_to_dict(spec), "calculator_value": base.value,
                  "n_rows": base.n_rows, "rows": [], "sentences": []}
        if base.blocked:
            return {**result, "status": "blocked", "reason": base.blocked}

        if recomputed is None:
            status, reason = "unavailable", "there is no recomputed value to compare with"
        else:
            diff = abs(base.value - recomputed)
            agrees = diff <= max(AGREE_ABS, AGREE_REL * max(abs(base.value), abs(recomputed)))
            status = "agrees" if agrees else "disagrees"
            reason = (f"the calculator gives {base.value:+.4f} and the cell printed {recomputed:+.4f}"
                      + ("" if agrees else "; the cell does not do what its description says"))

        rows = one_at_a_time(spec, _changes(payload, spec), df)
        return {**result, "status": status, "reason": reason, "rows": rows, "sentences": explain(rows, stated)}
    except Exception as exc:  # noqa: BLE001 - a second opinion must never break the first
        return _unavailable(f"{type(exc).__name__}: {exc}")
