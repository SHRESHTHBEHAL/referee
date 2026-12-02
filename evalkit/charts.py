"""Heatmap: rung x flaw kind, colour = pass rate on trapped tasks, plus cost per task.

Built for a projector: large type, a value printed in every cell, one sequential hue
(light = low pass rate, dark = high), held-out kinds behind a thick divider under a
"HELD-OUT" banner and starred, cells with no data in grey with a dash.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

RUNG_LABELS = {0: "0  host only", 1: "1  + validators", 2: "2  + skeptic", 3: "3  + gate (Referee)"}
_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
_INK, _MUTED, _NODATA = "#1f1f1f", "#6b6b6b", "#e6e6e3"


def heatmap(rows: list[dict], split: dict, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    per_kind = split.get("paired_families_by_kind") or {}
    has_tasks = (lambda k: bool(per_kind.get(k))) if per_kind else (lambda k: True)
    dev = [k for k in split["dev_kinds"] if has_tasks(k)]
    held = [k for k in split["heldout_kinds"] if has_tasks(k)]
    kinds = dev + held
    rungs = sorted({int(r["rung"]) for r in rows}) or [0, 1, 2, 3]

    vals = np.full((len(rungs), len(kinds)), np.nan)
    ns = np.zeros((len(rungs), len(kinds)), dtype=int)
    cost = []
    for i, rung in enumerate(rungs):
        rr = [r for r in rows if int(r["rung"]) == rung]
        costs = [float((r.get("usage") or {}).get("cost_usd", 0.0) or 0.0) for r in rr]
        cost.append(sum(costs) / len(costs) if costs else None)
        for j, k in enumerate(kinds):
            t = [r for r in rr if r.get("flaw_kind") == k and r.get("variant") == "trapped"]
            if t:
                vals[i, j] = sum(1.0 for r in t if r.get("passed")) / len(t)
                ns[i, j] = len(t)

    plt.rcParams.update({"font.size": 15, "font.family": "DejaVu Sans"})
    width = max(12.0, 1.45 * len(kinds) + 6.0)
    fig = plt.figure(figsize=(width, 2.2 + 1.05 * len(rungs)), dpi=150)
    gs = fig.add_gridspec(1, 2, width_ratios=[len(kinds), 1.6], wspace=0.04)
    ax, axc = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

    cmap = LinearSegmentedColormap.from_list("seq_blue", _RAMP).with_extremes(bad=_NODATA)
    ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(rungs)):
        for j in range(len(kinds)):
            v = vals[i, j]
            if np.isnan(v):
                ax.text(j, i, "–", ha="center", va="center", color=_MUTED, fontsize=18)
            else:
                ax.text(j, i, f"{100 * v:.0f}%", ha="center", va="center", fontsize=17, fontweight="bold",
                        color="white" if v >= 0.5 else _INK)
    ax.set_xticks(range(len(kinds)))
    ax.set_xticklabels([("★ " if k in held else "") + k.replace("_", " ") for k in kinds],
                       rotation=35, ha="right", fontsize=14)
    for lbl, k in zip(ax.get_xticklabels(), kinds):
        if k in held:
            lbl.set_fontweight("bold")
    ax.set_yticks(range(len(rungs)))
    ax.set_yticklabels([RUNG_LABELS.get(r, str(r)) for r in rungs], fontsize=15)
    ax.set_xticks(np.arange(-0.5, len(kinds)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rungs)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if held and dev:
        ax.axvline(len(dev) - 0.5, color=_INK, linewidth=4)
    if dev:
        ax.text((len(dev) - 1) / 2, -0.75, "DEVELOPMENT", ha="center", va="bottom", fontsize=14, color=_MUTED)
    if held:
        ax.text(len(dev) + (len(held) - 1) / 2, -0.75, "★ HELD-OUT", ha="center", va="bottom",
                fontsize=15, fontweight="bold", color=_INK)

    axc.set_xlim(0, 1)
    axc.set_ylim(len(rungs) - 0.5, -0.5)
    axc.axis("off")
    axc.text(0.5, -0.75, "cost / task", ha="center", va="bottom", fontsize=14, color=_MUTED)
    for i, c in enumerate(cost):
        axc.text(0.5, i, "–" if c is None else f"${c:.3f}", ha="center", va="center", fontsize=16, color=_INK)

    fig.suptitle("Pass rate on trapped tasks, by flaw kind and rung", fontsize=19, fontweight="bold",
                 x=0.02, ha="left", y=1.08)
    fig.text(0.02, 1.02, "darker = more trapped tasks passed (corrected answer or verified flaw report);"
             " ★ = held-out flaw kind", fontsize=13, color=_MUTED, ha="left")
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out
