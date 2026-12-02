"""Generic, file-level validators. Pure functions, no model calls, no benchmark knowledge.

`run_validators(workdir)` loads every file under `workdir` and returns the suspicions of all
checks. `cell_for(suspicion)` returns a self-contained check cell (defines `check() -> bool`)
that re-runs the same detector on the named file(s) in the current directory, prints the
detail line (row numbers, column names, values) and returns True only if the flaw is there.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

from referee.types import Suspicion
from referee.validators import corrupt, duplicates, leakage, tables, time_order, units

MODULES = {
    "units": units,
    "time_order": time_order,
    "duplicates": duplicates,
    "leakage": leakage,
    "corrupt": corrupt,
}
_VOLATILE = ("rows",)  # location fields that describe where, not which flaw


def run_validators(workdir: Path) -> list[Suspicion]:
    try:
        tbls, texts = tables.load(workdir)
    except Exception:  # noqa: BLE001 - validators never raise
        return []
    out: list[Suspicion] = []
    for mod in MODULES.values():
        try:
            out += mod.check(tbls, texts)
        except Exception:  # noqa: BLE001
            continue
    return out


def _key(loc: dict) -> dict:
    return {k: v for k, v in loc.items() if k not in _VOLATILE}


def _inline_source(mod) -> str:
    return "\n".join(ln for ln in inspect.getsource(mod).splitlines() if "# cell-inline" not in ln) + "\n"


_CELL = '''\
# Referee validator check cell ({check}). Self-contained: embeds the validator source.
import json as _json
from pathlib import Path as _Path

_TABLES_SRC = {tables_src!r}
_CHECK_SRC = {check_src!r}
_NS = {{"__name__": "referee_validator_cell"}}
exec(compile(_TABLES_SRC, "referee_validators_tables", "exec"), _NS)
exec(compile(_CHECK_SRC, "referee_validators_{module}", "exec"), _NS)

_CHECK = {check!r}
_FILE = {file!r}
_KEY = _json.loads({key!r})
_FILES = {files!r}


def check() -> bool:
    loaded = {{}}
    for name in _FILES:
        p = _Path(name)
        if not p.is_file():
            print("file not found:", name)
            return False
        df = _NS["load_file"](p)
        if df is None:
            print("not a table:", name)
            return False
        loaded[name] = df
    for r in _NS["detect"](loaded):
        key = {{k: v for k, v in r["loc"].items() if k not in {volatile!r}}}
        if r["check"] == _CHECK and r["file"] == _FILE and key == _KEY:
            print(r["detail"])
            return True
    print("no", _CHECK, "flaw found in", _FILE)
    return False
'''


def cell_for(s: Suspicion) -> str | None:
    """Self-contained Python check cell for a validator suspicion, or None if it cannot be
    checked deterministically (unknown check name or unparsable location)."""
    mod = MODULES.get(s.check.split(".", 1)[0])
    if mod is None:
        return None
    try:
        loc = json.loads(s.location)
    except (TypeError, ValueError):
        return None
    if not isinstance(loc, dict):
        return None
    files = [s.file] + [f for f in loc.get("files", []) if f != s.file]
    return _CELL.format(
        check=s.check,
        module=s.check.split(".", 1)[0],
        tables_src=_inline_source(tables),
        check_src=_inline_source(mod),
        file=s.file,
        key=json.dumps(_key(loc), sort_keys=True),
        files=files,
        volatile=_VOLATILE,
    )


__all__ = ["run_validators", "cell_for", "MODULES"]
