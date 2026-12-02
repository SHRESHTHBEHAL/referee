"""Unit and scale consistency.

1. Scale clusters: a numeric column whose values split into a large group and a small
   group separated by a conversion factor (10^3, 10^6, 60, 2.54, 4.184), where the gap is
   at least twice the large group's own spread (in log scale), the small group is tight, and
   rescaling the small group lands every value inside the large group's range.
2. Mixed unit labels: a unit column naming two units of the same dimension, when no other
   categorical column explains the difference.
3. Broken derived quantities: a column equal to a product, ratio, sum or difference of two
   other columns within 1% on at least 80% of rows, but off by more than 20% on a few.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from referee.validators.tables import fmt, id_columns, is_numeric, numeric_columns, raw_value, row_label, to_suspicions, tokens  # cell-inline

HINT = "unit_mismatch"
MAX_LIST = 8
FACTORS = ((1e3, "1000"), (1e6, "1000000"), (60.0, "60"), (2.54, "2.54"), (4.184, "4.184"))
FACTOR_TOL = np.log10(1.5)  # ratio of group medians vs factor; rescaled values must also land in range
MIN_ROWS_SCALE = 12
MAX_COLS_DERIVED = 15
_UNIT_DIMS = {
    "mass": {"ug", "µg", "μg", "mg", "g", "kg", "lb", "lbs", "oz", "tonne"},
    "length": {"nm", "um", "µm", "μm", "mm", "cm", "m", "km", "in", "inch", "inches", "ft", "mi"},
    "time": {"ms", "s", "sec", "secs", "min", "mins", "h", "hr", "hrs", "hour", "hours", "day", "days"},
    "energy": {"j", "kj", "mj", "cal", "kcal", "ev", "kev", "mev", "wh", "kwh"},
    "volume": {"ul", "µl", "μl", "ml", "l", "dl", "gal"},
    "temperature": {"c", "°c", "degc", "k", "f", "°f", "degf", "celsius", "kelvin", "fahrenheit"},
    "pressure": {"pa", "kpa", "mpa", "hpa", "bar", "mbar", "atm", "psi", "torr", "mmhg"},
}


def _rows_text(df, col, rows) -> str:
    shown = ", ".join(f"{row_label(df, r)} {col}={raw_value(df, col, r)}" for r in rows[:MAX_LIST])
    return shown + (f" and {len(rows) - MAX_LIST} more" if len(rows) > MAX_LIST else "")


def _scale_clusters(name: str, df: pd.DataFrame) -> list[dict]:
    out = []
    ids = set(id_columns(df))
    for col in numeric_columns(df):
        if col in ids:
            continue
        s = df[col].replace([np.inf, -np.inf], np.nan).dropna()
        s = s[s != 0]
        if len(s) < MIN_ROWS_SCALE or ((s < 0).any() and (s > 0).any()):
            continue
        lg = np.log10(s.abs()).sort_values(kind="mergesort")
        gaps = np.diff(lg.to_numpy())
        i = int(np.argmax(gaps))
        g = float(gaps[i])
        low, high = lg.iloc[: i + 1], lg.iloc[i + 1:]
        minority, majority = (low, high) if len(low) <= len(high) else (high, low)
        if len(minority) > 0.35 * len(lg):
            continue
        spread = float(majority.max() - majority.min())
        if g < 2 * spread or majority.round(9).nunique() < 5 or s.nunique() < 8:
            continue
        if float(minority.max() - minority.min()) > max(spread, np.log10(1.5)):
            continue
        ratio_log = float(high.median() - low.median())
        lo_edge, hi_edge = majority.min() - np.log10(1.1), majority.max() + np.log10(1.1)
        best = None
        for f, label in FACTORS:
            lf = np.log10(f)
            if abs(ratio_log - lf) > FACTOR_TOL or g < 0.5 * lf:
                continue
            moved = minority + (lf if minority is low else -lf)
            if not ((moved >= lo_edge) & (moved <= hi_edge)).all():
                continue
            if best is None or abs(ratio_log - lf) < abs(ratio_log - np.log10(best[0])):
                best = (f, label)
        if best is None:
            continue
        label = best[1]
        rows = sorted(minority.index)
        direction = "smaller" if minority is low else "larger"
        maj_vals = 10 ** majority
        detail = (
            f"{name}: column '{col}' has {len(rows)} of {len(lg)} values about {label}x {direction} "
            f"than the rest (the rest span {fmt(round(float(maj_vals.min()), 6))} to "
            f"{fmt(round(float(maj_vals.max()), 6))}); rescaled by {label} they fall inside that range: "
            + _rows_text(df, col, rows)
        )
        out.append({"check": "units.scale_cluster", "file": name,
                    "loc": {"column": col, "factor": label, "rows": rows},
                    "detail": detail, "hint_kind": HINT})
    return out


def _dimension(unit: str) -> str | None:
    u = unit.strip().lower().replace(" ", "")
    for dim, units in _UNIT_DIMS.items():
        if u in units:
            return dim
    return None


def _mixed_unit_labels(name: str, df: pd.DataFrame) -> list[dict]:
    out = []
    ids = set(id_columns(df))
    for ucol in df.columns:
        if is_numeric(df, ucol) or not set(tokens(ucol)) & {"unit", "units", "uom"}:
            continue
        labels = df[ucol].dropna().astype(str).str.strip()
        by_dim: dict[str, list[str]] = {}
        for u in sorted(labels.unique()):
            d = _dimension(u)
            if d:
                by_dim.setdefault(d, []).append(u)
        mixed = {d: us for d, us in by_dim.items() if len(us) >= 2}
        if not mixed:
            continue
        explained = False
        for c in df.columns:
            if c in (ucol,) or c in ids or is_numeric(df, c):
                continue
            if df[c].nunique() < len(df) and df.groupby(c)[ucol].nunique().max() == 1:
                explained = True
                break
        if explained:
            continue
        values = [c for c in numeric_columns(df) if c not in ids]
        for d, us in mixed.items():
            parts = []
            for u in us:
                rows = list(labels.index[labels == u])
                ex = ", ".join(
                    f"{row_label(df, r)}" + (f" {values[0]}={raw_value(df, values[0], r)}" if values else "")
                    for r in rows[:4]
                )
                parts.append(f"'{u}' on {len(rows)} row(s) ({ex})")
            detail = f"{name}: unit column '{ucol}' mixes {d} units " + " and ".join(parts)
            out.append({"check": "units.mixed_unit_labels", "file": name,
                        "loc": {"column": ucol, "units": us}, "detail": detail, "hint_kind": HINT})
    return out


_OPS = (
    ("*", lambda a, b: a * b, True),
    ("/", lambda a, b: a / b, False),
    ("*100/", lambda a, b: 100 * a / b, False),
    ("+", lambda a, b: a + b, True),
    ("-", lambda a, b: a - b, False),
)


def _derived(name: str, df: pd.DataFrame) -> list[dict]:
    ids = set(id_columns(df))
    cols = [c for c in numeric_columns(df) if c not in ids and df[c].nunique() > 1]
    if len(cols) < 3 or len(cols) > MAX_COLS_DERIVED or len(df) < 8:
        return []
    X = {c: df[c].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float) for c in cols}
    out = []
    done: set[str] = set()
    with np.errstate(all="ignore"):
        for target in reversed(cols):  # derived columns usually come last
            if target in done:
                continue
            t = X[target]
            for a, b in itertools.permutations([c for c in cols if c != target], 2):
                hit = False
                for sym, fn, commutative in _OPS:
                    if commutative and a > b:
                        continue
                    e = fn(X[a], X[b])
                    ok = np.isfinite(e) & np.isfinite(t) & (np.abs(e) > 1e-12)
                    if ok.sum() < 8:
                        continue
                    rel = np.abs(t[ok] - e[ok]) / np.abs(e[ok])
                    close = rel <= 0.01
                    if close.mean() < 0.8 or close.sum() < 6:
                        continue
                    # the relation must not be a near-copy of one input
                    for inp in (X[a], X[b]):
                        okc = ok & np.isfinite(inp) & (np.abs(inp) > 1e-12)
                        if okc.sum() and (np.abs(t[okc] - inp[okc]) / np.abs(inp[okc]) <= 0.01).mean() >= 0.5:
                            break
                    else:
                        bad_mask = rel > 0.2
                        if not bad_mask.any() or bad_mask.sum() > 0.2 * ok.sum():
                            continue
                        idx = np.array(df.index)[ok][bad_mask]
                        expr = f"{a} {sym} {b}" if sym != "*100/" else f"100 * {a} / {b}"
                        parts = []
                        for r in idx[:MAX_LIST]:
                            ev = float(fn(df.at[r, a], df.at[r, b]))
                            parts.append(
                                f"{row_label(df, r)}: {target}={raw_value(df, target, r)} but {expr}="
                                f"{fmt(round(ev, 6))} (ratio {fmt(round(float(df.at[r, target]) / ev, 4))})"
                            )
                        detail = (
                            f"{name}: column '{target}' equals {expr} within 1% on {int(close.sum())} of "
                            f"{int(ok.sum())} rows, but is off by more than 20% on {int(bad_mask.sum())}: "
                            + "; ".join(parts)
                        )
                        out.append({"check": "units.derived_mismatch", "file": name,
                                    "loc": {"column": target, "expr": expr, "rows": [int(r) for r in idx]},
                                    "detail": detail, "hint_kind": HINT})
                        hit = True
                        break
                if hit:
                    done.update((target, a, b))
                    break
    return out


def detect(tables: dict) -> list[dict]:
    out: list[dict] = []
    for name, df in tables.items():
        for fn in (_scale_clusters, _mixed_unit_labels, _derived):
            try:
                out += fn(name, df)
            except Exception:  # noqa: BLE001 - validators never raise
                pass
    return out


def check(tables: dict, texts: dict) -> list:
    return to_suspicions(detect(tables))
