"""Duplicate rows inside a file, and identical rows shared by a train split and a test split.

Conservative: repeats are only suspicious when they are very unlikely to happen by chance.
For every compared column we estimate the probability that two independent rows agree
(continuous columns: recorded resolution / (2 * sqrt(pi) * std); discrete columns: the sum of
squared value frequencies), multiply across columns, and flag only when the expected number
of chance coincidences among all row pairs is below 0.001. Rows with a missing compared value
are never counted as duplicates.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from referee.validators.tables import fmt, id_columns, is_numeric, raw_value, row_label, split_pairs, to_suspicions  # cell-inline

CHECK_DUP = "duplicates.duplicate_rows"
CHECK_SPLIT = "duplicates.train_test_overlap"
HINT = "data_leakage"
MAX_LIST = 8
MAX_EXPECTED = 0.001


def _resolution(df: pd.DataFrame, col: str) -> float:
    raw = df.attrs.get("raw", {}).get(col)
    texts = list(raw.values()) if raw else [fmt(v) for v in df[col].dropna()]
    dec = 0
    for t in texts:
        t = t.strip().lower()
        if "e" in t:
            return 0.0  # scientific notation: treat as effectively continuous
        if "." in t:
            dec = max(dec, len(t.split(".", 1)[1]))
    return 10.0 ** (-dec)


def _match_probability(df: pd.DataFrame, col: str) -> float:
    s = df[col].dropna()
    if is_numeric(df, col):
        s = s[np.isfinite(s.to_numpy())]
    if len(s) == 0:
        return 1.0
    continuous = is_numeric(df, col) and (
        s.nunique() > 20 or (s.nunique() >= 0.8 * len(s) and bool(np.any(np.mod(s.to_numpy(), 1) != 0)))
    )
    if continuous:
        sd = float(s.std())
        if sd > 0:
            res = _resolution(df, col)
            p = res / (2 * math.sqrt(math.pi) * sd) if res > 0 else 0.0
            return min(1.0, max(p, 1e-12))
    freq = s.astype(str).value_counts(normalize=True).to_numpy()
    return float(np.sum(freq ** 2))


def _pair_probability(df: pd.DataFrame, cols: list[str]) -> float:
    p = 1.0
    for c in cols:
        p *= _match_probability(df, c)
    return p


def _keyframe(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame({c: [fmt(v) if is_numeric(df, c) else str(v) for v in df[c]] for c in cols}, index=df.index)


def _complete(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    mask = df[cols].notna().all(axis=1)
    for c in cols:
        if not is_numeric(df, c):
            mask &= df[c].astype(str).str.strip() != ""
    return mask


def _within_file(name: str, df: pd.DataFrame) -> list[dict]:
    n = len(df)
    if n < 4:
        return []
    ids = id_columns(df)
    cols = [c for c in df.columns if c not in ids]
    if len(cols) < 2:
        return []
    expected = n * (n - 1) / 2 * _pair_probability(df, cols)
    if expected >= MAX_EXPECTED:
        return []
    key = _keyframe(df, cols)[_complete(df, cols)]
    dup = key.duplicated(keep=False)
    if not dup.any():
        return []
    groups = sorted((list(g.index) for _, g in key[dup].groupby(cols, sort=False)), key=lambda g: g[0])
    rows = [r for g in groups for r in g]
    parts = []
    for g in groups[:MAX_LIST]:
        labels = ", ".join(row_label(df, r) for r in g)
        vals = ", ".join(f"{c}={raw_value(df, c, g[0])}" for c in cols[:4])
        parts.append(f"{labels} share identical values ({vals})")
    what = "all columns" if not ids else f"all columns except id column(s) {', '.join(ids)}"
    detail = (
        f"{name}: {len(rows)} rows in {len(groups)} group(s) are identical on {what}: " + "; ".join(parts)
    )
    return [{"check": CHECK_DUP, "file": name, "loc": {"rows": rows}, "detail": detail, "hint_kind": HINT}]


def _across_split(train_label, tr, test_label, te, file) -> list[dict]:
    if len(tr) < 2 or len(te) < 2:
        return []
    ids = set(id_columns(tr)) | set(id_columns(te))
    cols = [c for c in tr.columns if c in te.columns and c not in ids]
    if len(cols) < 2:
        return []
    both = pd.concat([tr[cols], te[cols]])
    raw = {}
    for c in cols:
        texts = [*tr.attrs.get("raw", {}).get(c, {}).values(), *te.attrs.get("raw", {}).get(c, {}).values()]
        if texts:
            raw[c] = dict(enumerate(texts))
    both.attrs = {"raw": raw}
    if len(tr) * len(te) * _pair_probability(both, cols) >= MAX_EXPECTED:
        return []
    ktr = _keyframe(tr, cols)[_complete(tr, cols)]
    kte = _keyframe(te, cols)[_complete(te, cols)]
    tr_map: dict[tuple, list[int]] = {}
    for r, t in zip(ktr.index, map(tuple, ktr.to_numpy())):
        tr_map.setdefault(t, []).append(r)
    hits = [(r, tr_map[t]) for r, t in zip(kte.index, map(tuple, kte.to_numpy())) if t in tr_map]
    if not hits:
        return []
    parts = []
    for r, trs in hits[:MAX_LIST]:
        vals = ", ".join(f"{c}={raw_value(te, c, r)}" for c in cols[:3])
        parts.append(
            f"test {row_label(te, r)} equals train {', '.join(row_label(tr, x) for x in trs[:3])} ({vals})"
        )
    detail = (
        f"{len(hits)} of {len(te)} rows in {test_label} are identical to rows in {train_label} "
        f"on the shared columns {', '.join(cols[:6])}: " + "; ".join(parts)
    )
    loc = {"train": train_label, "test": test_label, "rows": [r for r, _ in hits]}
    files = sorted({train_label, test_label} - {file}) if "[" not in train_label else []
    if files:
        loc["files"] = files
    return [{"check": CHECK_SPLIT, "file": file, "loc": loc, "detail": detail, "hint_kind": HINT}]


def detect(tables: dict) -> list[dict]:
    out: list[dict] = []
    for name, df in tables.items():
        try:
            out += _within_file(name, df)
        except Exception:  # noqa: BLE001 - validators never raise
            pass
    try:
        pairs = split_pairs(tables)
    except Exception:  # noqa: BLE001
        pairs = []
    for p in pairs:
        try:
            out += _across_split(*p)
        except Exception:  # noqa: BLE001
            pass
    return out


def check(tables: dict, texts: dict) -> list:
    return to_suspicions(detect(tables))
