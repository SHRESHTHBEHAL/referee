"""Label leakage: a feature that is the target column in disguise.

A feature is flagged only when a column is named like a label/target/outcome, the feature
correlates with it at |r| >= 0.98, and either the target is binary or the feature equals
the target up to noise (median absolute difference <= 2% of the target's standard deviation).
A strong but merely linear relation to a continuous outcome is normal science, not leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from referee.validators.tables import id_columns, is_numeric, raw_value, row_label, split_column, to_suspicions, tokens  # cell-inline

CHECK = "leakage.feature_equals_target"
HINT = "data_leakage"
MIN_ROWS = 10
R_MIN = 0.98
NOISE = 0.02  # median |feature - target| as a share of the target's standard deviation
_TARGET_TOKENS = {"label", "labels", "target", "outcome", "outcomes", "y"}


def target_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if set(tokens(c)) & _TARGET_TOKENS]


def _as_numeric_target(df: pd.DataFrame, col: str) -> tuple[pd.Series | None, bool]:
    if is_numeric(df, col):
        s = df[col]
        return s, s.dropna().nunique() == 2
    vals = df[col].dropna().astype(str).str.strip()
    levels = sorted(vals.unique())
    if len(levels) != 2:
        return None, False
    return df[col].map(lambda v: float(levels.index(str(v).strip())) if str(v).strip() in levels else np.nan), True


def _scan(name: str, df: pd.DataFrame) -> list[dict]:
    if len(df) < MIN_ROWS:
        return []
    out = []
    targets = target_columns(df)
    skip = set(targets) | set(id_columns(df)) | {split_column(df)}
    for t in targets:
        ts, binary = _as_numeric_target(df, t)
        if ts is None:
            continue
        for f in df.columns:
            if f in skip or not is_numeric(df, f):
                continue
            both = pd.DataFrame({"f": df[f], "t": ts}).replace([np.inf, -np.inf], np.nan).dropna()
            if len(both) < MIN_ROWS or both["f"].nunique() < 2 or both["t"].nunique() < 2:
                continue
            r = float(np.corrcoef(both["f"], both["t"])[0, 1])
            if not np.isfinite(r) or abs(r) < R_MIN:
                continue
            diff = (both["f"] - both["t"]).abs()
            equal_up_to_noise = float(diff.median()) <= NOISE * float(both["t"].std())
            if not (binary or equal_up_to_noise):
                continue
            ex = list(both.index[:3])
            examples = "; ".join(
                f"{row_label(df, i)}: {f}={raw_value(df, f, i)}, {t}={raw_value(df, t, i)}" for i in ex
            )
            how = "the binary target" if binary else f"the target (median |difference| {diff.median():.4g})"
            detail = (
                f"{name}: feature '{f}' tracks {how} '{t}' with r={r:.3f} over {len(both)} rows, "
                f"so it encodes the label: {examples}"
            )
            out.append({"check": CHECK, "file": name, "loc": {"column": f, "target": t},
                        "detail": detail, "hint_kind": HINT})
    return out


def detect(tables: dict) -> list[dict]:
    out: list[dict] = []
    for name, df in tables.items():
        try:
            out += _scan(name, df)
        except Exception:  # noqa: BLE001 - validators never raise
            pass
    return out


def check(tables: dict, texts: dict) -> list:
    return to_suspicions(detect(tables))
