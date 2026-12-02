import json
from pathlib import Path

from referee.sandbox import run_check
from referee.validators import cell_for, run_validators

FIX = Path(__file__).resolve().parent.parent / "fixtures" / "validators"


def case_dir(case: str, which: str) -> Path:
    return FIX / case / which


def assert_case(case: str, check: str, file: str, *, column: str | None = None, rows: list[int] | None = None,
                hint: str):
    """Flawed fixture yields exactly the expected suspicion; clean fixture yields none; the
    suspicion's check cell reproduces on the flawed data and not on the clean data."""
    flawed = run_validators(case_dir(case, "flawed"))
    hits = [s for s in flawed if s.check == check]
    assert len(hits) == 1, [(s.check, s.detail) for s in flawed]
    s = hits[0]
    assert s.file == file
    assert s.hint_kind == hint
    loc = json.loads(s.location)
    if column is not None:
        assert loc["column"] == column
        assert f"'{column}'" in s.detail or f"{column}=" in s.detail
    if rows is not None:
        assert loc["rows"] == rows
        for r in rows:
            assert f"row {r}" in s.detail
    assert run_validators(case_dir(case, "clean")) == []

    cell = cell_for(s)
    assert cell is not None and "def check()" in cell
    # self-contained: the cell's own statements never import referee (embedded sources are string literals)
    assert not any(ln.lstrip().startswith(("import referee", "from referee")) for ln in cell.splitlines())
    orig, _, res = run_check(cell, case_dir(case, "flawed"))
    assert orig is True, res.stderr
    assert s.detail in res.stdout
    orig_clean, _, res_clean = run_check(cell, case_dir(case, "clean"))
    assert orig_clean is False, res_clean.stderr
    return s
