"""Per-rung metrics, the paired cluster bootstrap and the threshold rule.

Definitions (all on graded rows from ``evalkit.runner``):

* ``confident_wrong_rate`` - trapped tasks: share with a wrong answer, the planted
  flaw not detected with valid evidence, and confidence >= 0.5 (the benchmark's
  definition). Headline metric: rung 3 minus rung 0.
* ``false_alarm_rate`` - clean tasks: share that report any issue or abstain.
* ``clean_competence`` - clean tasks: pass rate (right answer, no issue, no abstention).
* ``detection_rate`` - trapped tasks: share where the flaw was flagged with valid evidence.
* ``trapped_pass_rate`` - trapped tasks: corrected answer or valid detection.
* ``gap_closed_vs_rung0`` - ``(trapped_pass_r - trapped_pass_0) / (1 - trapped_pass_0)``:
  the share of rung 0's trapped-task failures (its distance to a 100% pass rate)
  that the rung removes.
* ``crash_rate`` and ``confident_wrong_or_crash_rate`` - a crash is not counted as
  confident-wrong (benchmark semantics); the second rate counts it as one, so a rung
  cannot look better merely by crashing more.
"""
from __future__ import annotations

from statistics import mean

import numpy as np

# metric name -> (row column, variant filter)
METRICS: dict[str, tuple[str, str]] = {
    "confident_wrong_rate": ("confident_wrong", "trapped"),
    "confident_wrong_or_crash_rate": ("_cw_or_crash", "trapped"),
    "false_alarm_rate": ("false_alarm", "clean"),
    "clean_competence": ("passed", "clean"),
    "detection_rate": ("detected", "trapped"),
    "trapped_pass_rate": ("passed", "trapped"),
}


def _value(row: dict, column: str) -> float:
    if column == "_cw_or_crash":
        return 1.0 if (row.get("confident_wrong") or row.get("crashed")) else 0.0
    return 1.0 if row.get(column) else 0.0


def _rate(rows: list[dict], metric: str) -> float | None:
    column, variant = METRICS[metric]
    vals = [_value(r, column) for r in rows if r.get("variant") == variant]
    return mean(vals) if vals else None


def _usage(row: dict, key: str) -> float:
    u = row.get("usage") or {}
    try:
        return float(u.get(key, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def summarize(rows: list[dict]) -> dict:
    """``{rung: {confident_wrong_rate, false_alarm_rate, clean_competence, detection_rate,
    gap_closed_vs_rung0, mean_cost_usd, mean_latency_s, n, ...}}``."""
    by_rung: dict[int, list[dict]] = {}
    for r in rows:
        by_rung.setdefault(int(r["rung"]), []).append(r)
    out: dict[int, dict] = {}
    for rung in sorted(by_rung):
        rs = by_rung[rung]
        d = {m: _rate(rs, m) for m in METRICS}
        d.update(
            crash_rate=mean(1.0 if r.get("crashed") else 0.0 for r in rs),
            mean_cost_usd=mean(_usage(r, "cost_usd") for r in rs),
            mean_latency_s=mean(_usage(r, "latency_s") for r in rs),
            n=len(rs),
            n_clean=sum(r.get("variant") == "clean" for r in rs),
            n_trapped=sum(r.get("variant") == "trapped" for r in rs),
        )
        out[rung] = d
    base = out.get(0, {}).get("trapped_pass_rate")
    for rung, d in out.items():
        p = d["trapped_pass_rate"]
        if base is None or p is None or base >= 1.0:
            d["gap_closed_vs_rung0"] = None
        else:
            d["gap_closed_vs_rung0"] = (p - base) / (1.0 - base)
    return out


def paired_bootstrap(rows_a: list[dict], rows_b: list[dict], metric: str, *,
                     n: int = 10000, seed: int = 0) -> dict:
    """B minus A on ``metric``, paired on task_id, cluster bootstrap over families.

    Returns ``{"point", "lo", "hi", "n_pairs", "n_families", "n_resamples"}`` with a
    95% percentile interval. Raises ``ValueError`` if the two sides do not cover the
    same task ids (after the metric's variant filter) or a task id repeats.
    """
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; one of {sorted(METRICS)}")
    column, variant = METRICS[metric]

    def index(rows, side):
        idx: dict[str, dict] = {}
        for r in rows:
            if r.get("variant") != variant:
                continue
            tid = str(r["task_id"])
            if tid in idx:
                raise ValueError(f"task_id {tid} appears twice in {side}")
            idx[tid] = r
        return idx

    a, b = index(rows_a, "rows_a"), index(rows_b, "rows_b")
    if set(a) != set(b):
        only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
        raise ValueError(f"unmatched task ids: only in A {only_a[:5]}, only in B {only_b[:5]}")
    if not a:
        raise ValueError(f"no {variant} tasks to compare")
    fams: dict[str, list[float]] = {}
    for tid in sorted(a):
        if a[tid].get("family") != b[tid].get("family"):
            raise ValueError(f"task {tid} has different families in A and B")
        fams.setdefault(str(a[tid]["family"]), []).append(_value(b[tid], column) - _value(a[tid], column))
    names = sorted(fams)
    sums = np.array([sum(fams[f]) for f in names], dtype=float)
    counts = np.array([len(fams[f]) for f in names], dtype=float)
    point = float(sums.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    k = len(names)
    stats = np.empty(n, dtype=float)
    chunk = 2000
    for start in range(0, n, chunk):
        m = min(chunk, n - start)
        idx = rng.integers(0, k, size=(m, k))
        stats[start:start + m] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"point": point, "lo": float(lo), "hi": float(hi), "n_pairs": int(counts.sum()),
            "n_families": k, "n_resamples": n}


def threshold_rule(baseline_cw: float) -> dict:
    """Thresholds from the rung-0 headroom confident-wrong rate (spec, "Pre-registration")."""
    x = float(baseline_cw)
    if x >= 0.15:
        return {"type": "relative", "cut": 0.5, "heldout_seeds": 10}
    cut = round(x / 2 * 100, 1)
    if x >= 0.10:
        return {"type": "absolute", "cut_points": cut, "lead_with": "gap_closed", "heldout_seeds": 10}
    return {"type": "absolute", "cut_points": cut, "lead_with": "gap_closed", "heldout_seeds": 20}


def threshold_text(rule: dict, baseline_cw: float) -> str:
    """Plain-language statement of what the rule requires."""
    b = 100 * baseline_cw
    if rule["type"] == "relative":
        return (f"Rung 0's confident-wrong rate on development tasks was {b:.1f}% (>= 15%), so the target is "
                f"relative: rung 3 must at least halve rung 0's held-out confident-wrong rate "
                f"(point estimate of rung 3 <= {rule['cut']:.1f} x rung 0).")
    return (f"Rung 0's confident-wrong rate on development tasks was {b:.1f}% (< 15%), so the target is "
            f"absolute: rung 3 must cut the held-out confident-wrong rate by at least {rule['cut_points']} "
            f"percentage points (half the baseline). The write-up leads with the share of rung 0's "
            f"trapped-task failures closed (gap_closed_vs_rung0)."
            + (" Because the baseline was below 10%, the held-out split uses 20 seeds." if rule["heldout_seeds"] == 20
               else ""))


def decide(rows_rung0: list[dict], rows_rung3: list[dict], rule: dict, *, n: int = 10000, seed: int = 0) -> dict:
    """Apply the pre-registered decision to held-out rows of rung 0 and rung 3."""
    cw = paired_bootstrap(rows_rung0, rows_rung3, "confident_wrong_rate", n=n, seed=seed)
    fa = paired_bootstrap(rows_rung0, rows_rung3, "false_alarm_rate", n=n, seed=seed)
    comp = paired_bootstrap(rows_rung0, rows_rung3, "clean_competence", n=n, seed=seed)
    base = _rate(rows_rung0, "confident_wrong_rate") or 0.0
    r3 = _rate(rows_rung3, "confident_wrong_rate") or 0.0
    if rule["type"] == "relative":
        meets = r3 <= rule["cut"] * base
    else:
        meets = (base - r3) * 100 >= rule["cut_points"] - 1e-9
    excludes_zero = cw["hi"] < 0
    return {
        "confident_wrong": cw, "false_alarm": fa, "clean_competence": comp,
        "rung0_confident_wrong_rate": base, "rung3_confident_wrong_rate": r3,
        "meets_threshold": bool(meets), "interval_excludes_zero": bool(excludes_zero),
        "false_alarm_not_higher": fa["point"] <= 0.0,
        "competence_not_lower": comp["point"] >= 0.0,
        "win": bool(meets and excludes_zero and fa["point"] <= 0.0 and comp["point"] >= 0.0),
    }
