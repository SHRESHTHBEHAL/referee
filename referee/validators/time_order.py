"""Time order: records out of order in an otherwise sorted file, a temporal train/test split
whose training rows reach past the start of the test period, and features named as
coming from after the target.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from referee.validators.tables import id_columns, is_numeric, raw_value, row_label, split_pairs, to_suspicions, tokens  # cell-inline

HINT = "future_leakage"
MAX_LIST = 8
_TIME_TOKENS = {"time", "date", "datetime", "timestamp", "year", "month", "week", "day", "period",
                "epoch", "t", "hour", "mjd", "jd"}
_NOT_TIME = {"duration", "reaction", "response", "lag", "delta", "diff", "interval", "survival",
             "to", "spent", "exposure", "half", "life", "length", "residence", "lead", "wait", "transit",
             "rise", "decay", "relaxation", "doubling", "run", "cpu", "wall", "compute", "of"}
_FUTURE_TOKENS = {"future", "next", "tomorrow", "subsequent", "later"}
_TARGET_TOKENS = {"label", "labels", "target", "outcome", "outcomes", "y"}


def is_time_name(col: str) -> bool:
    t = set(tokens(col))
    return bool(t & _TIME_TOKENS) and not (t & _NOT_TIME)


def time_values(df: pd.DataFrame, col: str) -> pd.Series | None:
    """Numeric view of a time-like column (dates become nanoseconds), or None."""
    if not is_time_name(col):
        return None
    if is_numeric(df, col):
        return df[col].astype(float)
    s = df[col].astype(str)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = pd.to_datetime(s, errors="coerce", format="mixed")
    if d.notna().mean() < 0.9:
        return None
    return pd.Series(d.astype("int64").where(d.notna()).astype(float), index=df.index)


def _labelled(df: pd.DataFrame, col: str, row: int) -> str:
    lab = row_label(df, row)
    return lab if f"({col}=" in lab else f"{lab} ({col}={raw_value(df, col, row)})"


def _group_boundaries(df: pd.DataFrame, col: str) -> np.ndarray:
    """Boolean per consecutive pair: True where some grouping column changes value."""
    n = len(df)
    mark = np.zeros(max(n - 1, 0), dtype=bool)
    ids = set(id_columns(df))
    for c in df.columns:
        if c == col or c in ids:
            continue
        s = df[c]
        nun = s.nunique(dropna=True)
        if nun < 2 or nun > n / 2:
            continue
        if is_numeric(df, c) and not np.all(np.mod(s.dropna().to_numpy(), 1) == 0):
            continue
        v = s.astype(str).to_numpy()
        mark |= v[1:] != v[:-1]
    return mark


def _unsorted(name: str, df: pd.DataFrame) -> list[dict]:
    out = []
    if len(df) < 8:
        return out
    for col in df.columns:
        tv = time_values(df, col)
        if tv is None:
            continue
        sub = df.loc[tv.notna()]
        v = tv.dropna().to_numpy()
        if len(v) < 8 or np.unique(v).size < 4:
            continue
        d = np.diff(v)
        if (d < 0).sum() > (d > 0).sum():
            v = -v  # descending file: treat as ascending
            d = np.diff(v)
        if (d >= 0).mean() < 0.9 or (d > 0).mean() < 0.5:
            continue
        boundary = _group_boundaries(sub, col)
        reset = v[1:] <= v.min()
        inv = np.where((d < 0) & ~boundary & ~reset)[0]
        if len(inv) == 0 or len(inv) > max(2, int(0.05 * (len(v) - 1))):
            continue
        idx = list(sub.index)
        rows = [idx[i + 1] for i in inv]
        parts = [f"{_labelled(df, col, idx[i + 1])} comes after {_labelled(df, col, idx[i])}" for i in inv[:MAX_LIST]]
        detail = (f"{name}: time column '{col}' is in order except at {len(rows)} place(s): " + "; ".join(parts))
        out.append({"check": "time_order.out_of_order", "file": name, "loc": {"column": col, "rows": rows},
                    "detail": detail, "hint_kind": HINT})
    return out


def _split_overlap(train_label, tr, test_label, te, file) -> list[dict]:
    out = []
    if len(tr) < 5 or len(te) < 3:
        return out
    for col in tr.columns:
        if col not in te.columns:
            continue
        a, b = time_values(tr, col), time_values(te, col)
        if a is None or b is None:
            continue
        a, b = a.dropna(), b.dropna()
        if len(a) < 5 or len(b) < 3:
            continue
        temporal = (b > a.median()).mean() >= 0.9
        if not temporal or b.min() >= a.max():
            continue
        start = b.idxmin()
        late = list(a.index[a >= b.min()])
        shown = ", ".join(_labelled(tr, col, r) for r in late[:MAX_LIST])
        detail = (
            f"{test_label} looks like a later period (its rows are after the training median) but "
            f"{len(late)} training row(s) in {train_label} are dated at or after the start of the test period "
            f"({_labelled(te, col, start)}): {shown}"
        )
        loc = {"train": train_label, "test": test_label, "column": col, "rows": late}
        files = sorted({train_label, test_label} - {file}) if "[" not in train_label else []
        if files:
            loc["files"] = files
        out.append({"check": "time_order.train_after_test", "file": file, "loc": loc,
                    "detail": detail, "hint_kind": HINT})
    return out


def _future_features(name: str, df: pd.DataFrame) -> list[dict]:
    targets = [c for c in df.columns if set(tokens(c)) & _TARGET_TOKENS]
    if not targets:
        return []
    out = []
    for col in df.columns:
        toks = tokens(col)
        if col in targets or set(toks) & _TARGET_TOKENS:
            continue
        joined = "_".join(toks)
        plus = any(t == "t" and i + 2 < len(toks) and toks[i + 1] == "plus" for i, t in enumerate(toks))
        if not (set(toks) & _FUTURE_TOKENS or plus or "t+" in str(col).lower().replace(" ", "")):
            continue
        ex = list(df.index[:3])
        vals = ", ".join(f"{row_label(df, r)} {col}={raw_value(df, col, r)}" for r in ex)
        detail = (f"{name}: feature column '{col}' ({joined}) is named as information from after the "
                  f"target '{targets[0]}' was observed: {vals}")
        out.append({"check": "time_order.future_feature", "file": name, "loc": {"column": col, "target": targets[0]},
                    "detail": detail, "hint_kind": HINT})
    return out


def detect(tables: dict) -> list[dict]:
    out: list[dict] = []
    for name, df in tables.items():
        for fn in (_unsorted, _future_features):
            try:
                out += fn(name, df)
            except Exception:  # noqa: BLE001 - validators never raise
                pass
    try:
        pairs = split_pairs(tables)
    except Exception:  # noqa: BLE001
        pairs = []
    for p in pairs:
        try:
            out += _split_overlap(*p)
        except Exception:  # noqa: BLE001
            pass
    return out


def check(tables: dict, texts: dict) -> list:
    return to_suspicions(detect(tables))
