"""Evidence capsules: one self-contained pytest file per kept finding.

    pytest <out_dir> --data-dir <directory with the data files>

passes when the flaw reproduces on that directory and fails when it does not.
"""
from __future__ import annotations

import re
from pathlib import Path

from referee.types import Finding

_CONFTEST = '''\
"""Gives the capsules in this directory a --data-dir option."""
from pathlib import Path

import pytest

DEFAULT_DATA_DIR = {default!r}


def pytest_addoption(parser):
    parser.addoption("--data-dir", action="store", default=DEFAULT_DATA_DIR,
                     help="directory holding the data files the capsules check")


@pytest.fixture
def data_dir(request):
    path = Path(request.config.getoption("--data-dir")).resolve()
    assert path.is_dir(), f"--data-dir {{path}} is not a directory"
    return path
'''

_CAPSULE = '''\
"""Referee evidence capsule.

kind:     {kind}
source:   {source}
evidence: {evidence}

Run with: pytest {name} --data-dir <directory with the data files>
The test passes when the flaw reproduces on that data.
"""

import shutil

# The check cell, verbatim. It is executed in a temporary copy of the data directory, so it
# cannot change the data it is pointed at.
CHECK_CELL = {cell}


def test_flaw_reproduces(data_dir, tmp_path, monkeypatch):
    work = tmp_path / "data"
    shutil.copytree(data_dir, work)
    monkeypatch.chdir(work)
    namespace = {{"__name__": "referee_capsule"}}
    exec(compile(CHECK_CELL, "check_cell", "exec"), namespace)
    # Same truthiness as the gate: bool(check()), so a numpy bool counts.
    assert bool(namespace["check"]())
'''


def _slug(kind: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(kind).lower()).strip("_") or "finding"


def _literal(cell: str) -> str:
    """The cell as a readable raw triple-quoted literal when that is exact, else its repr."""
    body = cell if cell.endswith("\n") else cell + "\n"
    if "'''" not in body:
        literal = "r'''\n" + body + "'''"
        try:
            if eval(literal) == "\n" + body:  # noqa: S307 - round-trip check of our own literal
                return literal
        except SyntaxError:
            pass
    return repr(cell)


def _docstring_safe(text: str) -> str:
    return " ".join(str(text).replace('"""', "'''").replace("\\", "/").split())


def write_capsules(kept: list[Finding], workdir: Path, out_dir: Path) -> list[Path]:
    """Writes `test_<kind>_<n>.py` per finding plus a conftest.py; returns the capsule paths."""
    if not kept:
        return []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "conftest.py").write_text(
        _CONFTEST.format(default=str(Path(workdir).resolve())), encoding="utf-8"
    )
    paths: list[Path] = []
    for n, finding in enumerate(kept, start=1):
        name = f"test_{_slug(finding.kind)}_{n}.py"
        path = out_dir / name
        path.write_text(
            _CAPSULE.format(
                kind=_docstring_safe(finding.kind),
                source=_docstring_safe(finding.source),
                evidence=_docstring_safe(finding.evidence),
                name=name,
                cell=_literal(finding.check_cell),
            ),
            encoding="utf-8",
        )
        paths.append(path)
    return paths
