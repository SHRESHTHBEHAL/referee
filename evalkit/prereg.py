"""Render the pre-registration from ``prereg/TEMPLATE.md`` and its machine-readable twin.

Every ``{{name}}`` placeholder must be filled; an unfilled one raises, so a
pre-registration with a hole in it cannot be produced. ``prereg_config`` builds the
dict written to ``prereg/prereg.json``; the ``heldout`` command takes its whole
design (rungs, seeds, families, host, models, crash retries) from that file as it
is in the locked commit.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .metrics import threshold_rule, threshold_text

TEMPLATE = Path(__file__).resolve().parents[1] / "prereg" / "TEMPLATE.md"
DEV_SEEDS = [0, 1, 2]
HELDOUT_RUNGS = [0, 3]
CRASH_RETRIES = 2  # extra in-place attempts for a crashed task; same value as runner.DEFAULT_CRASH_RETRIES
BOOTSTRAP = {"resamples": 10000, "seed": 0, "interval": 0.95, "cluster": "family", "paired_by": "task_id"}
HELDOUT_DIR = "runs/heldout"
CONFIG_VERSION = 1
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_PLACEHOLDER = re.compile(r"\{\{\s*([a-z_0-9]+)\s*\}\}")


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * float(x):.1f}%"


def _list(xs) -> str:
    xs = list(xs)
    return ", ".join(f"`{x}`" for x in xs) if xs else "none"


def headroom_cw(headroom: dict) -> float:
    for k in ("confident_wrong_rate", "baseline_cw", "baseline_confident_wrong"):
        if headroom.get(k) is not None:
            return float(headroom[k])
    raise KeyError("headroom needs 'confident_wrong_rate'")


def prereg_config(split: dict, headroom: dict, models: dict, code_commit: str) -> dict:
    """The machine-readable pre-registration (written to ``prereg/prereg.json``)."""
    for k in ("host", "model", "referee_model"):
        if not models.get(k):
            raise ValueError(f"pre-registration needs models[{k!r}]")
    if not _HEX40.match(str(code_commit)):
        raise ValueError("code_commit must be a full 40-character lowercase commit hash")
    cw = headroom_cw(headroom)
    rule = threshold_rule(cw)
    cfg = {
        "version": CONFIG_VERSION,
        "split_seed_used": split.get("seed_used", split["seed_str"]),
        "heldout_kinds": list(split["heldout_kinds"]),
        "heldout_families": list(split["heldout_families"]),
        "heldout_seeds": list(range(int(rule["heldout_seeds"]))),
        "rungs": list(HELDOUT_RUNGS),
        "host": models["host"],
        "model": models["model"],
        "referee_model": models["referee_model"],
        "baseline_confident_wrong_rate": cw,
        "thresholds": rule,
        "bootstrap": dict(BOOTSTRAP),
        "crash_retries": CRASH_RETRIES,
        "output_dir": HELDOUT_DIR,
        "code_commit": code_commit,
    }
    if models.get("openscience_style"):
        cfg["openscience_style"] = models["openscience_style"]
    return cfg


def render_prereg(split: dict, headroom: dict, models: dict, code_commit: str,
                  *, template: Path | None = None) -> str:
    cw = headroom_cw(headroom)
    rule = threshold_rule(cw)
    n_seeds = int(rule["heldout_seeds"])
    seeds = list(range(n_seeds))
    per_kind = split.get("paired_families_by_kind", {})
    values = {
        "seed_str": split["seed_str"],
        "suffix": split.get("suffix") or "(none)",
        "seed_used": split.get("seed_used", split["seed_str"]),
        "heldout_kinds": _list(split["heldout_kinds"]),
        "n_heldout_kinds": len(split["heldout_kinds"]),
        "heldout_families": _list(split["heldout_families"]),
        "n_heldout_families": len(split["heldout_families"]),
        "dev_kinds": _list(split["dev_kinds"]),
        "n_dev_kinds": len(split["dev_kinds"]),
        "dev_families": _list(split["dev_families"]),
        "n_dev_families": len(split["dev_families"]),
        "excluded_families": _list(split.get("excluded_unpaired_families", [])),
        "empty_kinds": _list(k for k, v in per_kind.items() if not v),
        "dev_seeds": ", ".join(map(str, DEV_SEEDS)),
        "heldout_seeds": f"{seeds[0]}–{seeds[-1]}",
        "n_heldout_seeds": n_seeds,
        "n_heldout_tasks": n_seeds * len(split["heldout_families"]) * 2,
        "headroom_n_trapped": headroom.get("n_trapped", "?"),
        "headroom_n_clean": headroom.get("n_clean", "?"),
        "headroom_seeds": ", ".join(map(str, headroom.get("seeds", []))) or "?",
        "headroom_cw": _pct(cw),
        "headroom_fa": _pct(headroom.get("false_alarm_rate")),
        "headroom_comp": _pct(headroom.get("clean_competence")),
        "headroom_cost": ("n/a" if headroom.get("mean_cost_usd") is None
                          else f"${float(headroom['mean_cost_usd']):.4f}"),
        "threshold_json": json.dumps(rule, sort_keys=True),
        "threshold_text": threshold_text(rule, cw),
        "models": "\n".join(f"- **{k}:** `{v}`" for k, v in models.items()) or "- (none given)",
        "code_commit": code_commit,
        "crash_retries": CRASH_RETRIES,
        "crash_attempts": CRASH_RETRIES + 1,
        "heldout_rungs": " and ".join(map(str, HELDOUT_RUNGS)),
        "heldout_dir": HELDOUT_DIR,
    }
    text = (template or TEMPLATE).read_text(encoding="utf-8")

    def sub(m):
        key = m.group(1)
        if key not in values:
            raise KeyError(f"template placeholder {{{{{key}}}}} has no value")
        return str(values[key])

    out = _PLACEHOLDER.sub(sub, text)
    if _PLACEHOLDER.search(out):
        raise ValueError("unfilled placeholder in pre-registration")
    return out
