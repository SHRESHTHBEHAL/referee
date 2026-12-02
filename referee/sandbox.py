"""Run a Python cell in a subprocess on a temporary copy of a data directory.

The cell gets a reduced environment (no API keys), its own process group (killed on
timeout and after exit), and stdout/stderr truncated to 20,000 characters.

Confinement. On macOS the subprocess runs under `sandbox-exec` with a generated profile:
no network; file writes only inside the run's own copy and scratch directory; no reading
of the original data directory, of any other temporary directory, or of any file named
`.env`. The profile is inherited by every descendant, so a child that escapes the process
group is still confined. Where `sandbox-exec` is unavailable the cell runs unconfined;
`confinement()` says which ("seatbelt" or "none") so a run can record it.

Check cells. `check()` is called by a harness-owned wrapper script, not by code appended to
the cell. The wrapper reports the boolean on a private pipe, prefixed with a per-run random
nonce that it received on stdin. Nothing the cell prints can stand in for that report, and
a process that exits before the wrapper reports (os._exit, crash, sys.exit) reproduced
nothing. The wrapper also records which files of the copy were opened for reading.
"""
from __future__ import annotations

import functools
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

MAX_CHARS = 20_000
_HEAD_BYTES = MAX_CHARS * 4  # enough bytes for 20,000 characters of any UTF-8 text
_ENV_KEEP = ("PATH", "HOME")
_ENV_BANNED = ("KEY", "TOKEN", "SECRET")
_SANDBOX_EXEC = "/usr/bin/sandbox-exec"
_REPORT_BYTES = 256 * 1024
_MAX_READS = 200


@dataclass
class CellResult:
    ok: bool
    stdout: str
    stderr: str
    timed_out: bool
    returncode: int | None


@dataclass
class CheckRun:
    """One wrapped run of a check cell.

    `reproduced` is None when the cell errored, timed out, or exited before the wrapper
    reported. `reads` holds the paths (relative to the data copy) opened for reading while
    the cell body and check() ran. `run_dir` is the run's private directory (already
    removed), so callers can strip it from output before comparing two runs.
    """
    reproduced: bool | None
    result: CellResult
    reads: frozenset = field(default_factory=frozenset)
    run_dir: str = ""
    inspected: object = None


# --- confinement ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _seatbelt_works() -> bool:
    if sys.platform != "darwin" or not os.access(_SANDBOX_EXEC, os.X_OK):
        return False
    try:
        probe = subprocess.run(
            [_SANDBOX_EXEC, "-p", "(version 1)(allow default)", "/usr/bin/true"],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


def confinement() -> str:
    """"seatbelt" when cells run under a macOS sandbox profile, else "none".

    Setting REFEREE_CONFINEMENT=none in the harness's own environment turns the profile off
    (used to measure its cost). The cell cannot change this: it is read by the parent.
    """
    if os.environ.get("REFEREE_CONFINEMENT", "").strip().lower() == "none":
        return "none"
    return "seatbelt" if _seatbelt_works() else "none"


def _q(path) -> str:
    return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _real(path) -> str:
    return os.path.realpath(str(path))


def _interpreter_roots() -> list[str]:
    roots = {_real(sys.prefix), _real(sys.base_prefix), _real(sys.exec_prefix), str(Path(_real(sys.executable)).parent.parent)}
    roots |= {sys.prefix, sys.base_prefix}  # unresolved spellings too (a venv is reached by its own path)
    return sorted(roots)


def _ancestors(path: str) -> list[str]:
    out = []
    p = Path(path).parent
    while str(p) != p.anchor:
        out.append(str(p))
        p = p.parent
    return out


def seatbelt_profile(run_dir: Path, writable: list[Path], hidden: list[Path]) -> str:
    """The profile text. Later rules win, so the order below matters.

    `hidden` directories cannot be read at all (the original data directory, every temp
    root). `run_dir` and the interpreter are re-allowed after that, in case they sit inside
    a hidden directory. `.env` files are denied last so no earlier allow exposes one.
    """
    run = _real(run_dir)
    readable = [run] + [_real(w) for w in writable] + _interpreter_roots()
    meta = sorted({a for r in readable for a in _ancestors(r)})
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        "(deny file-write*)",
    ]
    lines += [f"(deny file-read* (subpath {_q(_real(h))}))" for h in hidden]
    lines += [f"(allow file-read* (subpath {_q(r)}))" for r in readable]
    lines += [f"(allow file-read-metadata (literal {_q(a)}))" for a in meta]
    lines += [f"(allow file-write* (subpath {_q(_real(w))}))" for w in writable]
    lines += [
        '(allow file-write* (literal "/dev/null") (literal "/dev/dtracehelper") (literal "/dev/tty"))',
        r'(deny file-read* file-write* (regex #"/\.env(\.[^/]*)?$"))',
    ]
    return "\n".join(lines) + "\n"


def _temp_roots() -> list[Path]:
    roots = {_real(tempfile.gettempdir()), "/private/tmp", "/private/var/tmp"}
    return [Path(r) for r in sorted(roots)]


# --- the check wrapper ---------------------------------------------------------------------

# Runs inside the cell's process. It is harness-owned: written to a directory the cell
# cannot write to (under seatbelt), and it receives its configuration on stdin, which it
# closes before any cell code runs.
_WRAPPER = r'''
import json, os, sys


def _main():
    raw = b""
    while True:
        chunk = os.read(0, 65536)
        if not chunk:
            break
        raw += chunk
    cfg = json.loads(raw)
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.close(devnull)

    root = os.path.realpath(cfg["root"])
    reads = set()
    tracking = [False]

    def hook(event, args):
        if event != "open" or not tracking[0]:
            return
        try:
            path, flags = args[0], args[2]
            if isinstance(path, int):
                return
            if isinstance(flags, int) and (flags & 3) == os.O_WRONLY:
                return
            full = os.path.realpath(os.fsdecode(path))
            if full.startswith(root + os.sep):
                reads.add(os.path.relpath(full, root))
        except Exception:
            pass

    sys.addaudithook(hook)

    def report(value, nonce=cfg["nonce"], fd=cfg["fd"], limit=cfg["max_reads"]):
        sys.stdout.flush()
        sys.stderr.flush()
        line = nonce + json.dumps({"reproduced": value, "reads": sorted(reads)[:limit]}) + "\n"
        os.write(fd, line.encode("utf-8"))

    def source(path):
        with open(path, encoding="utf-8") as f:
            return f.read()

    cell_src = source(cfg["cell"])
    if cfg.get("repair"):
        repair_ns = {"__name__": "__repair__"}
        exec(compile(source(cfg["repair"]), "repair_cell", "exec"), repair_ns)
        repair_ns["repair"]()
    ns = {"__name__": "__main__"}
    tracking[0] = True
    exec(compile(cell_src, "check_cell", "exec"), ns)
    value = bool(ns["check"]())
    tracking[0] = False
    report(value)


_main()
'''


# --- execution -----------------------------------------------------------------------------

def _cell_env(scratch: Path) -> dict[str, str]:
    env = {
        k: os.environ[k]
        for k in _ENV_KEEP
        if k in os.environ and not any(b in k.upper() for b in _ENV_BANNED)
    }
    env["TMPDIR"] = str(scratch)
    env["MPLCONFIGDIR"] = str(scratch / "mpl")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


class _Drain(threading.Thread):
    """Reads a pipe to EOF, keeping the head; discards the rest."""

    def __init__(self, pipe):
        super().__init__(daemon=True)
        self.pipe = pipe
        self.head = bytearray()

    def run(self) -> None:
        while True:
            chunk = self.pipe.read(65536)
            if not chunk:
                break
            room = _HEAD_BYTES - len(self.head)
            if room > 0:
                self.head += chunk[:room]


def _decode(b: bytes) -> str:
    return b.decode("utf-8", errors="replace")[:MAX_CHARS]


def _kill_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _read_available(fd: int) -> bytes:
    """Whatever is in the pipe now, without waiting for other holders of the write end."""
    os.set_blocking(fd, False)
    out = bytearray()
    while len(out) < _REPORT_BYTES:
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            break
        if not chunk:
            break
        out += chunk
    return bytes(out)


def _execute(
    code: str,
    data_dir: Path,
    timeout_s: float,
    copy: bool,
    *,
    wrapped: bool = False,
    repair: str | None = None,
    inspect: Callable[[Path], object] | None = None,
) -> tuple[CellResult, dict | None, str, object]:
    """(result, wrapper report or None, run directory, inspect(cwd) or None).

    `wrapped` runs the code as a check cell through the wrapper. `inspect` is called on the
    working directory after the process has ended and before it is removed.
    """
    run_dir = Path(tempfile.mkdtemp(prefix="referee_cell_")).resolve()
    report_r = report_w = None
    try:
        harness = run_dir / "harness"
        scratch = run_dir / "tmp"
        harness.mkdir()
        scratch.mkdir()
        script = harness / "cell.py"
        script.write_text(code, encoding="utf-8")
        if copy:
            cwd = run_dir / "data"
            shutil.copytree(data_dir, cwd)
        else:
            cwd = Path(data_dir)

        argv = [sys.executable]
        stdin_bytes = None
        pass_fds: tuple = ()
        nonce = ""
        if wrapped:
            wrapper = harness / "wrapper.py"
            wrapper.write_text(_WRAPPER, encoding="utf-8")
            repair_path = None
            if repair is not None:
                repair_path = harness / "repair.py"
                repair_path.write_text(repair, encoding="utf-8")
            report_r, report_w = os.pipe()
            nonce = secrets.token_hex(32)
            stdin_bytes = json.dumps({
                "nonce": nonce, "fd": report_w, "root": str(cwd), "cell": str(script),
                "repair": str(repair_path) if repair_path else None, "max_reads": _MAX_READS,
            }).encode("utf-8")
            pass_fds = (report_w,)
            argv.append(str(wrapper))
        else:
            argv.append(str(script))

        if confinement() == "seatbelt":
            profile = harness / "profile.sb"
            hidden = _temp_roots() + ([Path(data_dir)] if copy else [])
            profile.write_text(seatbelt_profile(run_dir, [cwd, scratch], hidden), encoding="utf-8")
            argv = [_SANDBOX_EXEC, "-f", str(profile), *argv]

        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env=_cell_env(scratch),
            stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=pass_fds,
            start_new_session=True,  # own process group
        )
        if report_w is not None:
            os.close(report_w)
            report_w = None
        if stdin_bytes is not None:
            try:
                proc.stdin.write(stdin_bytes)
                proc.stdin.close()
            except OSError:
                pass
        out, err = _Drain(proc.stdout), _Drain(proc.stderr)
        out.start()
        err.start()
        timed_out = False
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
        # Kill the whole group: on timeout, and also any children left behind after exit.
        _kill_group(proc.pid)
        proc.wait()
        out.join(5)
        err.join(5)
        rc = None if timed_out else proc.returncode
        result = CellResult(
            ok=(not timed_out and rc == 0),
            stdout=_decode(bytes(out.head)),
            stderr=_decode(bytes(err.head)) + ("\n[timed out]" if timed_out else ""),
            timed_out=timed_out,
            returncode=rc,
        )
        result.stderr = result.stderr[:MAX_CHARS]

        report = None
        if report_r is not None and result.ok:
            report = _parse_report(_read_available(report_r), nonce)
        inspected = None
        if inspect is not None:
            try:
                inspected = inspect(cwd)
            except Exception:  # noqa: BLE001 - an inspection failure is "nothing to show"
                inspected = None
        return result, report, str(run_dir), inspected
    finally:
        for fd in (report_r, report_w):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        shutil.rmtree(run_dir, ignore_errors=True)


def _parse_report(raw: bytes, nonce: str) -> dict | None:
    lines = [ln for ln in raw.decode("utf-8", errors="replace").splitlines() if ln.startswith(nonce)]
    if len(lines) != 1:
        return None
    try:
        val = json.loads(lines[0][len(nonce):])
    except ValueError:
        return None
    if not isinstance(val, dict) or not isinstance(val.get("reproduced"), bool):
        return None
    return val


def run_cell(code: str, data_dir: Path, *, timeout_s: float = 30.0, copy: bool = True) -> CellResult:
    return _execute(code, Path(data_dir), timeout_s, copy)[0]


def check_once(
    check_cell: str,
    data_dir: Path,
    *,
    repair_cell: str | None = None,
    timeout_s: float = 30.0,
    inspect: Callable[[Path], object] | None = None,
) -> CheckRun:
    """Runs [repair(), then] the cell and check() on a fresh copy of `data_dir`."""
    result, report, run_dir, inspected = _execute(
        check_cell, Path(data_dir), timeout_s, True, wrapped=True, repair=repair_cell, inspect=inspect
    )
    reads = frozenset()
    reproduced = None
    if report is not None:
        reproduced = report["reproduced"]
        if isinstance(report.get("reads"), list):
            reads = frozenset(r for r in report["reads"] if isinstance(r, str))
    return CheckRun(reproduced, result, reads, run_dir, inspected)


def run_check(
    check_cell: str,
    data_dir: Path,
    *,
    repair_cell: str | None = None,
    timeout_s: float = 30.0,
) -> tuple[bool | None, bool | None, CellResult]:
    """(reproduced_on_original, reproduced_after_repair or None, result of the original run).

    None means the cell errored, timed out, or exited before the wrapper reported. The
    repair run happens only when the check reproduced on the original data; it runs
    repair() then check() on a fresh copy.
    """
    first = check_once(check_cell, data_dir, timeout_s=timeout_s)
    after: bool | None = None
    if repair_cell is not None and first.reproduced is True:
        after = check_once(check_cell, data_dir, repair_cell=repair_cell, timeout_s=timeout_s).reproduced
    return first.reproduced, after, first.result
