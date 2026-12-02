"""Reproduce-or-drop gate. Purely mechanical: no model call can keep or rescue a finding.

Rule, in order:
1. the check cell runs and check() is truthy on the original data (reported by the sandbox
   wrapper, not by anything the cell prints);
2. the cell opened at least one data file for reading while it ran, and (without a repair
   cell) check() is not a function whose every return is a constant truthy expression;
3. at least one number or identifier quoted in the evidence appears in the cell's stdout and
   is not written as a literal in the cell's source. Validator cells are written by us, so
   for them a printed number or identifier is enough;
4. skeptic findings only: the same check run on a perturbed copy of the data (rows shuffled,
   every numeric column independently permuted and rescaled) prints something different.
   Skipped when the task has no tabular file;
5. with a repair cell: after repair() every tabular file still exists with at least 10% of
   its rows (and at least one row) and one column, and check() is then False.

Known hole. A finding with no repair cell whose check returns a truth that does not depend
on the flaw (say `len(df) > 0`) but prints a real statistic of the data is still kept: it
reproduces, reads the data, quotes a computed number and prints different output on the
perturbed copy. The repair counter-test in rule 5 is the only rule that tests whether
check() depends on the flaw itself, and it runs only when a repair cell is given.
"""
from __future__ import annotations

import ast
import random
import re
import shutil
import tempfile
from pathlib import Path

from referee.sandbox import check_once
from referee.types import Finding, GateResult

REPRODUCED = "reproduced"
CHECK_FAILED = "check_failed"
CHECK_ERRORED = "check_errored"
TIMEOUT = "timeout"
EVIDENCE_NOT_IN_OUTPUT = "evidence_not_in_output"
STILL_TRUE_AFTER_REPAIR = "still_true_after_repair"
CHECK_READS_NO_DATA = "check_reads_no_data"
CHECK_IGNORES_DATA = "check_ignores_data"
REPAIR_DESTROYS_DATA = "repair_destroys_data"
REASONS = (
    REPRODUCED, CHECK_FAILED, CHECK_ERRORED, TIMEOUT,
    EVIDENCE_NOT_IN_OUTPUT, STILL_TRUE_AFTER_REPAIR, CHECK_READS_NO_DATA,
    CHECK_IGNORES_DATA, REPAIR_DESTROYS_DATA,
)

TABULAR_SUFFIXES = {".csv": ",", ".tsv": "\t"}
PERTURB_SEED = 20261202
PERTURB_FACTOR = (1.3, 3.0)
REPAIR_MIN_ROW_FRACTION = 0.1

# A number not glued to a preceding word character, with optional thousands separators.
_NUMBER = re.compile(
    r"(?<![A-Za-z_\d.])\d+(?:,\d{3})+(?:\.\d+)?"
    r"|(?<![A-Za-z_\d.])\d+(?:\.\d+)?"
    r"|(?<![A-Za-z_\d.])\.\d+"
)
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_QUOTED = re.compile(r"`([^`\n]{2,80})`|\"([^\"\n]{2,80})\"|'([^'\n]{2,80})'")


# --- evidence ------------------------------------------------------------------------------

def _numbers(text: str) -> list[tuple[float, int, bool]]:
    """(value, decimals, single_digit_integer) for every number in `text`. Sign is ignored."""
    out = []
    for m in _NUMBER.finditer(text):
        tok = m.group(0).replace(",", "")
        decimals = len(tok.split(".")[1]) if "." in tok else 0
        try:
            out.append((float(tok), decimals, decimals == 0 and len(tok) == 1))
        except ValueError:
            continue
    return out


def _identifiers(evidence: str, kind: str) -> set[str]:
    """Tokens that look like names rather than prose: contain a digit or underscore, or are quoted."""
    ids = {w for w in _WORD.findall(evidence) if len(w) >= 2 and (any(c.isdigit() for c in w) or "_" in w)}
    for m in _QUOTED.finditer(evidence):
        tok = next(g for g in m.groups() if g is not None).strip()
        if len(tok) >= 2:
            ids.add(tok)
    ids.discard(kind)
    return ids


def source_numbers(source: str) -> list[float]:
    """Absolute value of every number written in the source: numeric literals, and numbers
    inside string literals (so `print("4242 duplicates")` counts as writing 4242)."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return [v for v, _, _ in _numbers(source)]
    out: list[float] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant):
            continue
        v = node.value
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            try:
                out.append(abs(float(v)))
            except OverflowError:
                continue
        elif isinstance(v, str):
            out += [n for n, _, _ in _numbers(v)]
        elif isinstance(v, bytes):
            out += [n for n, _, _ in _numbers(v.decode("utf-8", errors="replace"))]
    return out


def source_strings(source: str) -> list[str]:
    """Every literal written in the source, as text: string literals and the spelling of numbers."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return [source]
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and not isinstance(node.value, bool):
            v = node.value
            if isinstance(v, str):
                out.append(v)
            elif isinstance(v, bytes):
                out.append(v.decode("utf-8", errors="replace"))
            elif isinstance(v, (int, float)):
                out.append(ast.get_source_segment(source, node) or repr(v))
    return out


def _close(a: float, b: float, decimals: int) -> bool:
    tol = 0.0 if decimals == 0 else 0.5 * 10 ** (-decimals)
    return abs(a - b) <= tol + 1e-12 * max(1.0, abs(b))


def evidence_in_output(
    evidence: str,
    stdout: str,
    kind: str = "",
    source: str | None = None,
    *,
    allow_identifiers: bool = False,
) -> bool:
    """True when a specific number quoted in the evidence was printed by the cell.

    Numbers match when the printed number rounds to the quoted one at the quoted precision
    (integers must match exactly). Single-digit integers are too common to count. With
    `allow_identifiers`, an identifier printed as a whole token also counts. With `source`,
    a quoted number that is also written in the cell's source (compared at the quoted
    precision), or an identifier that occurs inside any literal of the source, does not
    count: the cell could have printed it without taking it from the data.
    """
    printed = _numbers(stdout)
    literals = source_numbers(source) if source else []
    for value, decimals, trivial in _numbers(evidence):
        if trivial:
            continue
        if any(_close(lit, value, decimals) for lit in literals):
            continue
        for pvalue, pdecimals, _ in printed:
            if pdecimals >= decimals and _close(pvalue, value, decimals):
                return True
    if allow_identifiers:
        written = source_strings(source) if source else []
        for ident in _identifiers(evidence, kind):
            if any(ident in lit for lit in written):
                continue
            if re.search(r"(?<![A-Za-z0-9_])" + re.escape(ident) + r"(?![A-Za-z0-9_])", stdout):
                return True
    return False


# --- constant checks -----------------------------------------------------------------------

_CONST_NODES = (
    ast.Expression, ast.Constant, ast.Compare, ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.Tuple, ast.List,
    ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd, ast.Invert, ast.Load,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot, ast.In, ast.NotIn,
)


def _constant_truthy(expr: ast.expr | None) -> bool:
    """The expression uses no name, call or attribute (so no data) and evaluates truthy."""
    if expr is None:
        return False
    tree = ast.Expression(body=expr)
    if not all(isinstance(n, _CONST_NODES) for n in ast.walk(tree)):
        return False
    try:
        return bool(eval(compile(ast.fix_missing_locations(tree), "<return>", "eval"), {"__builtins__": {}}))  # noqa: S307
    except Exception:  # noqa: BLE001
        return False


def returns_constant_true(check_cell: str) -> bool:
    """Static test: every return of check() is a constant truthy expression (`True`, `1`,
    `1 == 1`), so the check is true on any data."""
    try:
        tree = ast.parse(check_cell)
    except (SyntaxError, ValueError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "check":
            returns = [n for n in ast.walk(node) if isinstance(n, ast.Return)]
            if returns and all(_constant_truthy(r.value) for r in returns):
                return True
    return False


# --- tabular files and the perturbed copy --------------------------------------------------

def _data_files(workdir: Path) -> set[str]:
    try:
        return {str(p.relative_to(workdir)) for p in workdir.rglob("*") if p.is_file()}
    except OSError:
        return set()


def _read_table(path: Path):
    import pandas as pd

    sep = TABULAR_SUFFIXES.get(path.suffix.lower())
    if sep is None:
        return None
    try:
        return pd.read_csv(path, sep=sep)
    except Exception:  # noqa: BLE001 - an unparsable file is not a table
        return None


def table_shapes(workdir: Path) -> dict[str, tuple[int, int]]:
    """{relative path: (rows, columns)} for every parsable .csv/.tsv file under `workdir`."""
    workdir = Path(workdir)
    out: dict[str, tuple[int, int]] = {}
    for rel in sorted(_data_files(workdir)):
        df = _read_table(workdir / rel)
        if df is not None:
            out[rel] = (int(df.shape[0]), int(df.shape[1]))
    return out


def perturbed_copy(workdir: Path, dest: Path, *, seed: int = PERTURB_SEED) -> list[str]:
    """Copies `workdir` to `dest` (which must not exist) and perturbs every tabular file:
    row order is shuffled, and each numeric column is then permuted on its own (so values no
    longer line up with the rest of their row) and multiplied by its own random factor in
    [1.3, 3]. Non-numeric columns keep the shuffled row order. Deterministic for a given
    seed. Other files are copied unchanged.
    Returns the relative paths of the files that were perturbed.
    """
    import pandas as pd

    workdir, dest = Path(workdir), Path(dest)
    shutil.copytree(workdir, dest)
    changed: list[str] = []
    for rel in sorted(_data_files(dest)):
        path = dest / rel
        df = _read_table(path)
        if df is None:
            continue
        rng = random.Random(f"{seed}:{rel}")
        df = df.sample(frac=1.0, random_state=rng.randrange(2**32)).reset_index(drop=True)
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
                order = list(range(len(df)))
                rng.shuffle(order)
                df[col] = df[col].to_numpy()[order] * rng.uniform(*PERTURB_FACTOR)
        df.to_csv(path, sep=TABULAR_SUFFIXES[path.suffix.lower()], index=False)
        changed.append(rel)
    return changed


def repair_keeps_data(before: dict[str, tuple[int, int]], after: object) -> bool:
    """Every table that existed is still a table with >= 10% of its rows (at least one row
    if it had any) and >= 1 column."""
    if not isinstance(after, dict):
        return False
    for rel, (rows, _cols) in before.items():
        if rel not in after:
            return False
        rows_after, cols_after = after[rel]
        if cols_after < 1 or rows_after < REPAIR_MIN_ROW_FRACTION * rows or (rows > 0 and rows_after < 1):
            return False
    return True


class _Context:
    """Per-gate-call facts about the task data, computed once and only when needed."""

    def __init__(self, workdir: Path):
        self.workdir = workdir
        self._files: set[str] | None = None
        self._shapes: dict[str, tuple[int, int]] | None = None
        self._tmp: Path | None = None
        self._perturbed: Path | None = None

    @property
    def files(self) -> set[str]:
        if self._files is None:
            self._files = _data_files(self.workdir)
        return self._files

    @property
    def shapes(self) -> dict[str, tuple[int, int]]:
        if self._shapes is None:
            self._shapes = table_shapes(self.workdir)
        return self._shapes

    def perturbed(self) -> Path:
        if self._perturbed is None:
            self._tmp = Path(tempfile.mkdtemp(prefix="referee_perturbed_"))
            perturbed_copy(self.workdir, self._tmp / "data")
            self._perturbed = self._tmp / "data"
        return self._perturbed

    def close(self) -> None:
        if self._tmp is not None:
            shutil.rmtree(self._tmp, ignore_errors=True)


def _comparable(run) -> str:
    """stdout with the run's private directory name removed, so two runs can be compared."""
    return run.result.stdout.replace(run.run_dir, "<run>") if run.run_dir else run.result.stdout


# --- the gate ------------------------------------------------------------------------------

def _gate_one(finding: Finding, ctx: _Context, timeout_s: float) -> GateResult:
    check_cell = finding.check_cell
    if not isinstance(check_cell, str) or not check_cell.strip():
        return GateResult(finding, False, CHECK_ERRORED, "")
    repair = finding.repair_cell if isinstance(finding.repair_cell, str) and finding.repair_cell.strip() else None
    trusted = finding.source == "validator"
    try:
        run = check_once(check_cell, ctx.workdir, timeout_s=timeout_s)
    except Exception:  # noqa: BLE001 - a sandbox failure drops the finding, it never kills a run
        return GateResult(finding, False, CHECK_ERRORED, "")
    stdout = run.result.stdout

    def result(kept: bool, reason: str) -> GateResult:
        return GateResult(finding, kept, reason, stdout)

    if run.result.timed_out:
        return result(False, TIMEOUT)
    if run.reproduced is None:
        return result(False, CHECK_ERRORED)
    if run.reproduced is not True:
        return result(False, CHECK_FAILED)
    if not (run.reads & ctx.files):
        return result(False, CHECK_READS_NO_DATA)
    if repair is None and returns_constant_true(check_cell):
        return result(False, CHECK_READS_NO_DATA)
    if trusted:
        quoted = evidence_in_output(str(finding.evidence), stdout, finding.kind, allow_identifiers=True)
    else:
        quoted = evidence_in_output(str(finding.evidence), stdout, finding.kind, check_cell, allow_identifiers=True)
    if not quoted:
        return result(False, EVIDENCE_NOT_IN_OUTPUT)
    try:
        if not trusted and ctx.shapes:
            other = check_once(check_cell, ctx.perturbed(), timeout_s=timeout_s)
            if _comparable(other) == _comparable(run):
                return result(False, CHECK_IGNORES_DATA)
        if repair is not None:
            fixed = check_once(check_cell, ctx.workdir, repair_cell=repair, timeout_s=timeout_s, inspect=table_shapes)
            if not repair_keeps_data(ctx.shapes, fixed.inspected):
                return result(False, REPAIR_DESTROYS_DATA)
            if fixed.reproduced is True:
                return result(False, STILL_TRUE_AFTER_REPAIR)
            if fixed.reproduced is not False:  # the repair run errored or timed out: nothing was shown
                return result(False, CHECK_ERRORED)
    except Exception:  # noqa: BLE001
        return result(False, CHECK_ERRORED)
    return result(True, REPRODUCED)


def gate(findings: list[Finding], workdir: Path, *, timeout_s: float = 30.0) -> list[GateResult]:
    """One GateResult per finding, in order. `kept` is True only with reason "reproduced"."""
    ctx = _Context(Path(workdir))
    try:
        return [_gate_one(f, ctx, timeout_s) for f in findings]
    finally:
        ctx.close()
