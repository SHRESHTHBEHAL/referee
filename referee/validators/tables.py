"""File loading and shared helpers for the validators.

This module imports only the standard library, numpy and pandas, so its source can be
embedded verbatim in a self-contained check cell (see `referee.validators.cell_for`).

`load(workdir)` reads `.csv`/`.tsv` files as tables and every other readable file as
text. It never raises. Each table's index is the 1-based data row number in the file
(header excluded), so reported row numbers match the file. Extra facts the parser saw
are kept in `df.attrs`:

- `bad_rows`:   [(row_number, n_fields)] for rows whose field count differs from the header
- `n_fields`:   number of header fields
- `unparsable`: {column: [(row_number, raw_text)]} for cells that did not parse in a column
                that is otherwise numeric
- `raw`:        {column: {row_number: raw_text}} for numeric columns (used to quote values)
"""
from __future__ import annotations

import csv
import io
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

TABLE_SUFFIXES = (".csv", ".tsv")
MAX_FILE_BYTES = 20_000_000
NA_TOKENS = {
    "", "na", "n/a", "nan", "null", "none", "nil", "-", "--", "?", ".", "missing", "#n/a", "<na>",
}
NUMERIC_SHARE = 0.8  # share of non-missing cells that must parse for a column to be numeric

_ID_TOKENS = {"id", "uid", "uuid", "key", "index", "idx", "sample", "subject", "patient",
              "participant", "specimen", "record", "name", "accession", "barcode", "code"}
_TRAIN_TOKENS = {"train", "training"}
_TEST_TOKENS = {"test", "testing", "eval", "evaluation", "holdout", "heldout", "valid", "validation", "val"}
_SPLIT_COLS = {"split", "set", "fold", "partition", "subset", "dataset"}


# ----------------------------------------------------------------------------- loading

def load_file(path) -> "pd.DataFrame | None":
    """Parse one delimited file. Returns None if it is not a usable table."""
    try:
        path = Path(path)
        if path.stat().st_size > MAX_FILE_BYTES:
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
        return parse_table(text, "\t" if path.suffix.lower() == ".tsv" else None)
    except Exception:  # noqa: BLE001 - validators never raise
        return None


def _sniff_delimiter(text: str) -> str:
    first = next((ln for ln in text.splitlines() if ln.strip()), "")
    counts = {d: first.count(d) for d in (",", "\t", ";")}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


def _to_float(s: str):
    try:
        return float(s.strip().replace("−", "-"))
    except (ValueError, AttributeError):
        return None


def parse_table(text: str, delimiter: str | None = None) -> "pd.DataFrame | None":
    if "\x00" in text[:4096]:
        return None
    delim = delimiter or _sniff_delimiter(text)
    rows = [r for r in csv.reader(io.StringIO(text), delimiter=delim) if any(c.strip() for c in r)]
    if len(rows) < 2:
        return None
    header = [h.strip() for h in rows[0]]
    if len(header) < 1 or len(set(header)) != len(header) or any(h == "" for h in header):
        return None
    n = len(header)
    good: list[list[str]] = []
    rownums: list[int] = []
    bad: list[tuple[int, int]] = []
    for i, r in enumerate(rows[1:], start=1):
        if len(r) == n:
            good.append(r)
            rownums.append(i)
        else:
            bad.append((i, len(r)))
    if not good:
        return None
    df = pd.DataFrame(good, columns=header, index=pd.Index(rownums, name="row"), dtype=object)
    unparsable: dict[str, list[tuple[int, str]]] = {}
    raw: dict[str, dict[int, str]] = {}
    for col in header:
        cells = [str(v) for v in df[col].tolist()]
        present = [(rn, c) for rn, c in zip(rownums, cells) if c.strip().lower() not in NA_TOKENS]
        parsed = [(rn, c, _to_float(c)) for rn, c in present]
        ok = [p for p in parsed if p[2] is not None]
        if present and len(ok) / len(present) >= NUMERIC_SHARE:
            vals = []
            for c in cells:
                f = None if c.strip().lower() in NA_TOKENS else _to_float(c)
                vals.append(np.nan if f is None else f)
            df[col] = pd.Series(vals, index=df.index, dtype=float)
            bad_cells = [(rn, c) for rn, c, f in parsed if f is None]
            if bad_cells:
                unparsable[col] = bad_cells
            raw[col] = {rn: c.strip() for rn, c in present}
        else:
            df[col] = pd.Series([c.strip() for c in cells], index=df.index, dtype=object)
    df.attrs["bad_rows"] = bad
    df.attrs["n_fields"] = n
    df.attrs["unparsable"] = unparsable
    df.attrs["raw"] = raw
    return df


def load(workdir) -> tuple[dict, dict]:
    """(tables, texts) for every file under `workdir`, keyed by relative POSIX path."""
    tables: dict[str, pd.DataFrame] = {}
    texts: dict[str, str] = {}
    try:
        root = Path(workdir)
        files = sorted(p for p in root.rglob("*") if p.is_file())
    except Exception:  # noqa: BLE001
        return tables, texts
    for p in files:
        try:
            rel = p.relative_to(root).as_posix()
            if any(part.startswith(".") or part == "__pycache__" for part in Path(rel).parts):
                continue
            if p.stat().st_size > MAX_FILE_BYTES:
                continue
            if p.suffix.lower() in TABLE_SUFFIXES:
                df = load_file(p)
                if df is not None:
                    tables[rel] = df
                    continue
            data = p.read_bytes()
            if b"\x00" in data[:4096]:
                continue
            texts[rel] = data.decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            continue
    return tables, texts


# ----------------------------------------------------------------------------- helpers

def tokens(name: str) -> list[str]:
    s = re.sub(r"([a-z])([A-Z])", r"\1_\2", str(name))
    return [t for t in re.split(r"[^a-zA-Z0-9]+", s.lower()) if t]


def is_numeric(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns and pd.api.types.is_float_dtype(df[col])


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if is_numeric(df, c)]


def is_id_column(df: pd.DataFrame, col: str) -> bool:
    toks = tokens(col)
    if toks and (toks[-1] in _ID_TOKENS or toks[0] in _ID_TOKENS and len(toks) == 1):
        return True
    s = df[col].dropna()
    if len(s) < 5 or s.nunique() != len(s):
        return False
    if is_numeric(df, col):
        v = s.to_numpy()
        integral = bool(np.all(np.mod(v, 1) == 0))
        steps = np.diff(v)
        return integral and len(steps) > 0 and bool(np.all(steps == steps[0])) and steps[0] != 0
    return True  # all-unique strings


def id_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if is_id_column(df, c)]


def fmt(v) -> str:
    """Compact, deterministic number formatting shared by validators and cells."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if math.isnan(f):
        return "NaN"
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    if f.is_integer() and abs(f) < 1e15:
        return str(int(f))
    return format(f, ".10g")


def raw_value(df: pd.DataFrame, col: str, row: int) -> str:
    """The cell exactly as written in the file when known, else a formatted value."""
    raw = df.attrs.get("raw", {}).get(col, {})
    if row in raw:
        return raw[row]
    return fmt(df.at[row, col]) if is_numeric(df, col) else str(df.at[row, col])


def row_label(df: pd.DataFrame, row: int) -> str:
    """'row 7' plus the first id column's value when the table has one."""
    for c in df.columns:
        if is_id_column(df, c) and not is_numeric(df, c):
            return f"row {row} ({c}={df.at[row, c]})"
    for c in df.columns:
        if is_id_column(df, c):
            return f"row {row} ({c}={raw_value(df, c, row)})"
    return f"row {row}"


def name_kind(name: str) -> str | None:
    """'train' / 'test' when a file name marks a data split, else None."""
    toks = set(tokens(Path(name).stem))
    if toks & _TRAIN_TOKENS:
        return "train"
    if toks & _TEST_TOKENS:
        return "test"
    return None


def split_column(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        if set(tokens(c)) & _SPLIT_COLS and not is_numeric(df, c):
            vals = {str(v).strip().lower() for v in df[c].dropna().unique()}
            if vals & _TRAIN_TOKENS and vals & _TEST_TOKENS:
                return c
    return None


def split_pairs(tables: dict) -> list[tuple[str, "pd.DataFrame", str, "pd.DataFrame", str]]:
    """(train_label, train_df, test_label, test_df, file) for every train/test pairing:
    separate files named train/test, or one file with a train/test split column."""
    out = []
    trains = [k for k in tables if name_kind(k) == "train"]
    tests = [k for k in tables if name_kind(k) == "test"]
    for a in trains:
        for b in tests:
            out.append((a, tables[a], b, tables[b], b))
    for k, df in tables.items():
        c = split_column(df)
        if c is None:
            continue
        lab = df[c].astype(str).str.strip().str.lower()
        tr = df[lab.isin(_TRAIN_TOKENS)].drop(columns=[c])
        te = df[lab.isin(_TEST_TOKENS)].drop(columns=[c])
        tr.attrs, te.attrs = dict(df.attrs), dict(df.attrs)
        out.append((f"{k} [{c}=train]", tr, f"{k} [{c}=test]", te, k))
    return out


def _plain(o):
    return o.item() if hasattr(o, "item") else str(o)


def to_suspicions(results: list[dict]) -> list:
    """Convert detector results to Suspicion objects; `location` is the loc dict as JSON."""
    import json

    from referee.types import Suspicion

    return [
        Suspicion(r["check"], r["file"], json.dumps(r["loc"], sort_keys=True, default=_plain), r["detail"],
                  r["hint_kind"])
        for r in results
    ]
