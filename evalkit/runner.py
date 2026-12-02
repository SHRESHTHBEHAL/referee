"""Run one rung of the ladder over a list of task refs.

* Held-out refs are refused (``HeldOutLocked``) before anything is generated.
* Each task gets a fresh temporary parent directory outside ``out`` whose only
  child is the opaque sandbox, so ``..`` from the sandbox reveals nothing
  (in particular not ``grades.jsonl``). It is deleted after grading.
* A host error, a host exception, a missing/non-dict submission, or an exception
  while materializing or grading is a crash. A crashed task is retried immediately,
  in place, up to ``max_retries`` more times; the first non-crash attempt is graded,
  otherwise one crash row is written. ``attempts`` is recorded in every row and
  ``usage`` is summed over all attempts. It never stops the run.
* Rows are appended to ``out/grades.jsonl`` one line at a time; a rerun skips every
  ``(rung, task_id)`` already present, so a killed run resumes where it stopped.
  ``retry_crashes=True`` (development only) re-runs tasks whose row is a crash and
  replaces that row.
* ``out/run.json`` pins a directory to one host / model / referee model; appending
  with a different one raises :class:`RunConfigMismatch`.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from integrations.host import Host, HostResult
from referee.types import RefereeMode, Usage, to_json

from .lock import HeldOutLocked
from .tasks import TaskRef, _check_ref, crash_row, grade, materialize

RUNG_MODES: dict[int, RefereeMode | None] = {0: None, 1: "validators", 2: "skeptic", 3: "gate"}
GRADES = "grades.jsonl"
RUN_JSON = "run.json"
COMPLETE = "COMPLETE"
DEFAULT_CRASH_RETRIES = 2
# A directory holds rows from exactly one of these; they must match to append.
IDENTITY_KEYS = ("host", "model", "referee_model", "openscience_style")


class RunConfigMismatch(RuntimeError):
    """Raised when a run directory was made with a different host or model."""


def confinement() -> object:
    """``referee.sandbox.confinement()`` if it exists, else ``"unknown"``."""
    try:
        from referee import sandbox

        fn = getattr(sandbox, "confinement", None)
        return fn() if callable(fn) else "unknown"
    except Exception:  # noqa: BLE001 - recorded, never fatal
        return "unknown"


def read_run_config(out: Path) -> dict | None:
    p = Path(out) / RUN_JSON
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def prepare_run_dir(out: Path, config: dict) -> dict:
    """Write ``out/run.json`` on first use; afterwards refuse a different host/model/referee model.

    Returns the stored config. A directory with rows but no ``run.json`` is refused too,
    since what produced those rows cannot be checked.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stored = read_run_config(out)
    if stored is None:
        if read_rows(out):
            raise RunConfigMismatch(f"{out} has rows but no {RUN_JSON}; use a new directory")
        stored = dict(config)
        stored.setdefault("started_at", time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        stored.setdefault("confinement", confinement())
        _write_atomic(out / RUN_JSON, json.dumps(stored, indent=2, sort_keys=True, default=str) + "\n")
        return stored
    diff = {k: (stored.get(k), config.get(k)) for k in IDENTITY_KEYS if stored.get(k) != config.get(k)}
    if diff:
        detail = ", ".join(f"{k}: {a!r} in {RUN_JSON} vs {b!r} now" for k, (a, b) in diff.items())
        raise RunConfigMismatch(f"{out} was made with a different setup ({detail}); use a new directory")
    return stored


def missing(out: Path, rungs, refs: list[TaskRef]) -> list[tuple[int, str]]:
    """Planned (rung, task_id) pairs with no row in ``out`` yet."""
    done = _done(Path(out) / GRADES)
    return [(r, ref.task_id) for r in rungs for ref in refs if (int(r), ref.task_id) not in done]


def read_rows(path: Path) -> list[dict]:
    """Read a grades file, skipping blank or torn lines (e.g. from a kill mid-write)."""
    rows = []
    path = Path(path)
    if path.is_dir():
        path = path / GRADES
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict) and "task_id" in d and "rung" in d:
            rows.append(d)
    return rows


def _done(path: Path) -> set[tuple[int, str]]:
    return {(int(r["rung"]), str(r["task_id"])) for r in read_rows(path)}


def _usage(u) -> dict:
    if isinstance(u, Usage):
        return to_json(u)
    return to_json(Usage())


def _attempt(rung: int, ref: TaskRef, host: Host) -> tuple[dict, HostResult]:
    """One attempt in a fresh sandbox. Never raises an ``Exception`` except the lock's."""
    mode = RUNG_MODES[rung]
    taskroot = Path(tempfile.mkdtemp(prefix="rf_"))
    res = HostResult(submission=None)
    try:
        try:
            task = materialize(ref, taskroot)
        except HeldOutLocked:
            raise
        except Exception as exc:  # noqa: BLE001 - a preparation failure is a crash row
            return crash_row(ref, f"materialize raised {type(exc).__name__}: {exc}"), res
        try:
            res = host.solve(task, mode)
        except Exception as exc:  # noqa: BLE001 - a host failure is a crash row
            res = HostResult(submission=None, error=f"host raised {type(exc).__name__}: {exc}")
        if not isinstance(res, HostResult):
            res = HostResult(submission=None, error=f"host returned {type(res).__name__}")
        if res.error is not None:
            return crash_row(ref, f"host error: {res.error}"), res
        try:
            return grade(ref, res.submission), res
        except HeldOutLocked:
            raise
        except Exception as exc:  # noqa: BLE001 - a grading failure is a crash row
            return crash_row(ref, f"grade raised {type(exc).__name__}: {exc}"), res
    finally:
        shutil.rmtree(taskroot, ignore_errors=True)


def _solve_one(rung: int, ref: TaskRef, host: Host, max_retries: int = DEFAULT_CRASH_RETRIES) -> dict:
    t0 = time.monotonic()
    total = Usage()
    errors: list[str] = []
    attempts = 0
    while True:
        attempts += 1
        row, res = _attempt(rung, ref, host)
        u = res.usage if isinstance(res.usage, Usage) else Usage()
        total = total + u
        if not row.get("crashed") or attempts > max_retries:
            break
        errors.append(str(row.get("error"))[:500])
    row.update(rung=rung, referee_mode=RUNG_MODES[rung], host=getattr(host, "name", type(host).__name__),
               usage=_usage(total), wall_s=round(time.monotonic() - t0, 3),
               submission=res.submission if isinstance(res.submission, dict) else None,
               host_error=res.error, trace_len=len(res.trace or []),
               attempts=attempts, earlier_attempt_errors=errors)
    return row


def _drop_crash_rows(path: Path, rung: int, task_ids: set[str]) -> None:
    """Rewrite ``path`` without crash rows of ``rung`` for ``task_ids`` (atomic)."""
    if not path.exists():
        return
    keep = [r for r in read_rows(path)
            if not (int(r["rung"]) == rung and str(r["task_id"]) in task_ids and r.get("crashed"))]
    _write_atomic(path, "".join(json.dumps(r, default=str) + "\n" for r in keep))


def run(rung: int, refs: list[TaskRef], host: Host, out: Path, *, workers: int = 4,
        config: dict | None = None, max_retries: int = DEFAULT_CRASH_RETRIES,
        retry_crashes: bool = False) -> Path:
    """Append one graded row per ``(rung, task_id)`` to ``out/grades.jsonl``; resumable.

    ``config`` (host, model, referee_model, ...) is checked against / written to
    ``out/run.json`` first. ``retry_crashes`` re-runs tasks whose row is a crash and
    replaces that row; the held-out command never passes it.
    """
    if rung not in RUNG_MODES:
        raise ValueError(f"rung must be one of {sorted(RUNG_MODES)}")
    if int(max_retries) < 0:
        raise ValueError("max_retries must be >= 0")
    for ref in refs:  # lock + validation for every ref before any generation or host call
        _check_ref(ref)
    out = Path(out)
    if config is not None:
        prepare_run_dir(out, config)
    out.mkdir(parents=True, exist_ok=True)
    path = out / GRADES
    if retry_crashes:
        _drop_crash_rows(path, rung, {ref.task_id for ref in refs})
    done = _done(path)
    if path.exists() and path.stat().st_size:
        with path.open("rb") as fh:  # a torn last line must not swallow the next row
            fh.seek(-1, 2)
            if fh.read(1) != b"\n":
                with path.open("a", encoding="utf-8") as fa:
                    fa.write("\n")
    seen: set[str] = set()
    todo = []
    for ref in refs:
        if (rung, ref.task_id) in done or ref.task_id in seen:
            continue
        seen.add(ref.task_id)
        todo.append(ref)
    write_lock = threading.Lock()

    def work(ref: TaskRef) -> None:
        row = _solve_one(rung, ref, host, int(max_retries))
        line = json.dumps(row, default=str)
        with write_lock:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()

    if workers <= 1:
        for ref in todo:
            work(ref)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for fut in [pool.submit(work, r) for r in todo]:
                fut.result()
    return path
