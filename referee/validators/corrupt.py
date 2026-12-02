"""Corrupt input: wrong field counts, unparsable or non-finite numeric cells, sentinel
codes, and signs or ranges a quantity cannot physically take.

Ordinary missing values (empty, NA, NaN, ...) and censored values ("<0.01", "ND") are not
flagged: they are normal in clean scientific tables.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from referee.validators.tables import fmt, id_columns, numeric_columns, raw_value, row_label, to_suspicions, tokens  # cell-inline

HINT = "corrupt_input"
MAX_LIST = 8
SENTINELS = (-999.0, -9999.0, -99999.0, 9999.0, 99999.0, -999.9, -9999.9)
_CENSORED = re.compile(r"^\s*[<>≤≥]=?\s*[-+]?\d")
_BENIGN = {"nd", "n.d.", "bdl", "lod", "<lod", "bql", "nr", "ns", "nq", "tr", "trace", "nm", "na.", "n.a."}
_NONNEG = {
    "count", "counts", "mass", "weight", "age", "concentration", "conc", "length", "height", "width",
    "depth", "duration", "distance", "area", "volume", "density", "variance", "std", "stdev", "sd",
    "abundance", "population", "kelvin", "frequency", "size", "radius", "diameter", "dose", "price",
    "prevalence", "incidence", "mortality",
}
_SIGNED = {
    "change", "delta", "diff", "difference", "residual", "resid", "log", "log2", "log10", "ln", "error",
    "err", "anomaly", "offset", "net", "growth", "shift", "z", "zscore", "score", "relative", "rel",
    "bias", "deviation", "dev", "slope", "coef", "coefficient", "effect", "logfc", "fc", "lfc", "return",
    "returns", "balance", "velocity", "flux", "correction", "corrected", "gain", "loss", "contrast",
    "standardized", "centered", "centred", "normalized", "normalised", "scaled", "trend", "difference",
}
_PROB = {"pvalue", "probability", "prob", "proportion", "fraction"}


def _list_rows(df, col, rows) -> str:
    shown = ", ".join(f"{row_label(df, r)} {col}={raw_value(df, col, r)}" for r in rows[:MAX_LIST])
    more = f" and {len(rows) - MAX_LIST} more" if len(rows) > MAX_LIST else ""
    return shown + more


def _field_count(name, df) -> list[dict]:
    bad = df.attrs.get("bad_rows") or []
    n = df.attrs.get("n_fields", len(df.columns))
    total = len(df) + len(bad)
    if not bad or n < 2 or len(bad) > 0.2 * total:
        return []
    shown = ", ".join(f"row {r} has {k} fields" for r, k in bad[:MAX_LIST])
    detail = f"{name}: {len(bad)} of {total} data rows have the wrong number of fields (header has {n}): {shown}"
    return [{"check": "corrupt.field_count", "file": name, "loc": {"rows": [r for r, _ in bad]},
             "detail": detail, "hint_kind": HINT}]


def _unparsable(name, df) -> list[dict]:
    out = []
    for col, cells in (df.attrs.get("unparsable") or {}).items():
        if col not in df.columns or col in id_columns(df):
            continue
        cells = [(r, c) for r, c in cells
                 if not _CENSORED.match(c) and c.strip().lower() not in _BENIGN]
        if not cells:
            continue
        shown = ", ".join(f"row {r} {col}={c!r}" for r, c in cells[:MAX_LIST])
        detail = (f"{name}: numeric column '{col}' has {len(cells)} cell(s) that are not numbers: {shown}")
        out.append({"check": "corrupt.unparsable", "file": name, "loc": {"column": col, "rows": [r for r, _ in cells]},
                    "detail": detail, "hint_kind": HINT})
    return out


def _numeric_checks(name, df) -> list[dict]:
    out = []
    ids = set(id_columns(df))
    for col in numeric_columns(df):
        if col in ids:
            continue
        s = df[col].dropna()
        if len(s) < 5:
            continue
        v = s.to_numpy()
        inf_rows = list(s.index[np.isinf(v)])
        if inf_rows:
            out.append({"check": "corrupt.nonfinite", "file": name, "loc": {"column": col, "rows": inf_rows},
                        "detail": f"{name}: column '{col}' has {len(inf_rows)} infinite value(s): "
                                  + _list_rows(df, col, inf_rows),
                        "hint_kind": HINT})
        fin = s[np.isfinite(v)]
        out += _sentinels(name, df, col, fin)
        out += _impossible(name, df, col, fin)
    return out


def _sentinels(name, df, col, fin: pd.Series) -> list[dict]:
    is_sent = fin.isin(SENTINELS)
    if not is_sent.any():
        return []
    others = fin[~is_sent]
    if len(others) < 5 or is_sent.sum() > 0.2 * len(fin):
        return []
    lo, hi = float(others.min()), float(others.max())
    span = max(hi - lo, 1e-12)
    rows = []
    for r, x in fin[is_sent].items():
        far = x < lo - 2 * span or x > hi + 2 * span
        alone = float(np.abs(others).max()) < abs(x) / 10
        if far and alone:
            rows.append(r)
    if not rows:
        return []
    detail = (f"{name}: column '{col}' contains sentinel/missing-value codes far outside its range "
              f"({_fmt_range(lo, hi)}): " + _list_rows(df, col, rows))
    return [{"check": "corrupt.sentinel", "file": name, "loc": {"column": col, "rows": rows},
             "detail": detail, "hint_kind": HINT}]


def _fmt_range(lo, hi) -> str:
    return f"other values {fmt(lo)} to {fmt(hi)}"


def _impossible(name, df, col, fin: pd.Series) -> list[dict]:
    toks = tokens(col)
    tset = set(toks)
    if tset & _SIGNED or len(fin) < 8:
        return []
    probability = bool(tset & _PROB) or toks[:2] in (["p", "value"], ["p", "val"]) or toks == ["p", "adj"]
    kelvin = "kelvin" in tset or (tset & {"temp", "temperature"} and "k" in tset)
    nonneg = bool(tset & _NONNEG) or kelvin or probability
    if not nonneg:
        return []
    if probability:
        bad = fin[(fin < 0) | (fin > 1)]
        what = "outside [0, 1] for a probability/proportion"
        if bad.empty or len(bad) > 0.05 * len(fin):
            return []
    else:
        bad = fin[fin < 0]
        what = "negative for a quantity that cannot be negative"
        pos = fin[fin > 0]
        if bad.empty or len(bad) > 0.05 * len(fin) or len(pos) < 0.9 * len(fin):
            return []
        # Noisy measurements near zero (background-subtracted, near a detection limit) can dip
        # below zero; only flag when the positive values stay well away from zero and the
        # negative values are of the same size as ordinary ones.
        med = float(pos.median())
        if float(pos.min()) < 0.1 * med:
            return []
        bad = bad[bad.abs() >= 0.25 * med]
        if bad.empty:
            return []
    rows = list(bad.index)
    detail = f"{name}: column '{col}' has {len(rows)} value(s) {what}: " + _list_rows(df, col, rows)
    return [{"check": "corrupt.impossible_value", "file": name, "loc": {"column": col, "rows": rows},
             "detail": detail, "hint_kind": HINT}]


def detect(tables: dict) -> list[dict]:
    out: list[dict] = []
    for name, df in tables.items():
        for fn in (_field_count, _unparsable, _numeric_checks):
            try:
                out += fn(name, df)
            except Exception:  # noqa: BLE001 - validators never raise
                pass
    return out


def check(tables: dict, texts: dict) -> list:
    return to_suspicions(detect(tables))
