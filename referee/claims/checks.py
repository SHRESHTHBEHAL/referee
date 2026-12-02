"""Claim checks: a reviewed calculation saved as a versioned JSON file that anyone can re-run.

A check answers two separate questions, and both are reported:

- ``status``: does the calculation still produce what it produced when it was saved?
  ``matches`` (within ``tolerance`` of ``expected``), ``drifted`` (it does not) or ``blocked``
  (the data file is missing, a column is missing, or no rows match).
- ``claim_holds``: is the number the paper *states* within ``tolerance`` of what the data produces?

No model is called. Every message is built only from numbers the calculation produced.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from referee.claims.calc import ClaimSpec, compute, spec_from_dict, spec_to_dict

CLAIMS_DIR = Path("claims")
EPS = 1e-9  # so a difference of exactly the tolerance counts as within it despite float rounding


def sha256_of(path: str | Path) -> str:
    """sha256 of the file's bytes, with CRLF line endings read as LF.

    Git may check a CSV out with CRLF on Windows and LF on Linux; the same data must hash the same.
    """
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _within(a: float, b: float, tolerance: float) -> bool:
    return abs(a - b) <= tolerance + EPS


def claim_message(stated: float, recomputed: float) -> str:
    return f"stated {stated:+.2f} | data says {recomputed:+.2f} | gap {recomputed - stated:+.2f}"


def drift_message(check_id: str, expected: float, recomputed: float, tolerance: float) -> str:
    return (f"{check_id}: expected {expected:.2f}, the data now produces {recomputed:.2f}. "
            f"That exceeds the allowed difference of {tolerance:g}.")


def _resolve_data(data_path: str, check_path: Path | None = None) -> Path:
    """A relative data path is read from the working directory, else from the folder above claims/."""
    p = Path(data_path)
    if p.is_absolute() or p.exists() or check_path is None:
        return p
    alt = check_path.resolve().parent.parent / p
    return alt if alt.exists() else p


def save_check(id: str, sentence: str, source: str, stated: float, spec: dict | ClaimSpec,
               data_path: str | Path, tolerance: float = 0.05, out_dir: str | Path = CLAIMS_DIR) -> Path:
    """Compute ``expected`` and the data's sha256 now, and write ``<out_dir>/<id>.json``.

    Raises ``ValueError`` if the calculation is blocked: a check must start from a number.
    """
    spec_obj = spec if isinstance(spec, ClaimSpec) else spec_from_dict(spec)
    data_path = Path(data_path)
    if not data_path.exists():
        raise ValueError(f"cannot save {id}: data file not found: {data_path.as_posix()}")
    result = compute(spec_obj, pd.read_csv(data_path))
    if result.blocked is not None:
        raise ValueError(f"cannot save {id}: calculation blocked: {result.blocked}")

    check = {
        "id": id,
        "sentence": sentence,
        "source": source,
        "stated": float(stated),
        "spec": spec_to_dict(spec_obj),
        "data": {"path": data_path.as_posix(), "sha256": sha256_of(data_path)},
        "expected": round(result.value, 6),
        "n_rows": result.n_rows,
        "n_groups": result.n_groups,
        "tolerance": float(tolerance),
        "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out = Path(out_dir) / f"{id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(check, indent=2) + "\n", encoding="utf-8")
    return out


def run_check(path: str | Path) -> dict:
    """Re-run one saved check. Returns status, claim_holds, data_changed and the numbers behind them."""
    path = Path(path)
    check = json.loads(path.read_text(encoding="utf-8"))
    check_id = check["id"]
    stated, expected, tolerance = float(check["stated"]), float(check["expected"]), float(check["tolerance"])
    report = {
        "id": check_id, "status": None, "stated": stated, "expected": expected, "recomputed": None,
        "difference": None, "tolerance": tolerance, "claim_holds": None, "data_changed": True,
        "n_rows": 0, "n_groups": None, "blocked": None, "message": "", "claim_message": "",
    }

    data = _resolve_data(check["data"]["path"], path)
    if not data.exists():
        report.update(status="blocked", blocked=f"missing_file:{check['data']['path']}")
        report["message"] = f"{check_id}: blocked: {report['blocked']}"
        return report

    report["data_changed"] = sha256_of(data) != check["data"]["sha256"]
    result = compute(spec_from_dict(check["spec"]), pd.read_csv(data))
    report.update(n_rows=result.n_rows, n_groups=result.n_groups)
    if result.blocked is not None:
        report.update(status="blocked", blocked=result.blocked)
        report["message"] = f"{check_id}: blocked: {result.blocked}"
        return report

    recomputed = result.value
    report.update(recomputed=recomputed, difference=recomputed - expected,
                  claim_holds=_within(stated, recomputed, tolerance),
                  claim_message=claim_message(stated, recomputed))
    if _within(recomputed, expected, tolerance):
        report["status"] = "matches"
        report["message"] = f"{check_id}: expected {expected:.2f}, the data produces {recomputed:.2f}."
    else:
        report["status"] = "drifted"
        report["message"] = drift_message(check_id, expected, recomputed, tolerance)
    return report
