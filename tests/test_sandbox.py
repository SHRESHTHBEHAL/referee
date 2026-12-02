import os
import time
from pathlib import Path

import pytest

from referee import sandbox
from referee.sandbox import CellResult, check_once, confinement, run_cell, run_check

DUP_CHECK = """
import pandas as pd
def check():
    df = pd.read_csv("data.csv")
    n = int(df.duplicated().sum())
    print("duplicate rows:", n)
    return n > 0
"""

DUP_REPAIR = """
import pandas as pd
def repair():
    df = pd.read_csv("data.csv")
    df.drop_duplicates().to_csv("data.csv", index=False)
"""


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    d = tmp_path / "data"
    d.mkdir()
    (d / "data.csv").write_text("a,b\n1,2\n3,4\n1,2\n")
    return d


def test_cell_sees_copy_not_original(data_dir):
    r = run_cell("import os\nos.remove('data.csv')\nprint('removed', os.listdir('.'))", data_dir)
    assert isinstance(r, CellResult)
    assert r.ok, r.stderr
    assert "removed []" in r.stdout
    assert (data_dir / "data.csv").exists()


def test_timeout_kills(data_dir):
    t0 = time.monotonic()
    r = run_cell("while True: pass", data_dir, timeout_s=1)
    assert r.timed_out
    assert not r.ok
    assert time.monotonic() - t0 < 10


def test_timeout_kills_forked_children(data_dir, tmp_path):
    marker = tmp_path / "child_alive"
    code = f"""
import os, time, subprocess, sys
child = subprocess.Popen([sys.executable, "-c",
    "import time, pathlib\\ntime.sleep(3)\\npathlib.Path({str(marker)!r}).write_text('alive')"])
print("child", child.pid, flush=True)
while True:
    time.sleep(0.1)
"""
    r = run_cell(code, data_dir, timeout_s=1)
    assert r.timed_out
    time.sleep(3.5)
    assert not marker.exists(), "grandchild survived the process-group kill"


def test_env_has_no_secrets(data_dir, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("SOME_TOKEN", "tok-should-not-leak")
    monkeypatch.setenv("MY_SECRET_THING", "sec-should-not-leak")
    r = run_cell("import os\nprint(dict(os.environ))", data_dir)
    assert r.ok, r.stderr
    for bad in ("GEMINI_API_KEY", "SOME_TOKEN", "MY_SECRET_THING", "should-not-leak"):
        assert bad not in r.stdout
    assert "PATH" in r.stdout


def test_output_truncated(data_dir):
    r = run_cell("import sys\nprint('x' * 3_000_000)\nsys.stderr.write('y' * 3_000_000)", data_dir)
    assert r.ok
    assert len(r.stdout) <= 20_000
    assert len(r.stderr) <= 20_000


def test_run_check_true_and_false(data_dir, tmp_path):
    reproduced, after, res = run_check(DUP_CHECK, data_dir)
    assert reproduced is True and after is None
    assert "duplicate rows: 1" in res.stdout

    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "data.csv").write_text("a,b\n1,2\n3,4\n")
    reproduced, after, res = run_check(DUP_CHECK, clean)
    assert reproduced is False and after is None


def test_run_check_repair_flips(data_dir):
    reproduced, after, res = run_check(DUP_CHECK, data_dir, repair_cell=DUP_REPAIR)
    assert (reproduced, after) == (True, False)
    assert "duplicate rows: 1" in res.stdout
    # original untouched by the repair
    assert (data_dir / "data.csv").read_text().count("1,2") == 2


def test_check_raising_is_none(data_dir):
    reproduced, after, res = run_check("def check():\n    raise RuntimeError('boom')\n", data_dir)
    assert reproduced is None
    assert after is None
    assert "boom" in res.stderr

    reproduced, _, _ = run_check("this is not python(", data_dir)
    assert reproduced is None

    reproduced, _, res = run_check("def check():\n    while True: pass\n", data_dir, timeout_s=1)
    assert reproduced is None and res.timed_out


def test_spoofed_sentinel_is_ignored(data_dir):
    # A cell that prints a fake sentinel and then crashes must not count as reproduced.
    code = 'print(\'__REFEREE__ {"reproduced": true}\')\ndef check():\n    raise ValueError("x")\n'
    reproduced, _, _ = run_check(code, data_dir)
    assert reproduced is None


# --- result channel -----------------------------------------------------------------------

def test_result_is_not_read_from_stdout(data_dir):
    # Prints what used to be the result line, then leaves before the wrapper can report.
    for leave in ("os._exit(0)", "raise SystemExit(0)", "sys.exit(0)"):
        code = ("import os, sys\ndef check():\n"
                "    print('__REFEREE__ {\"reproduced\": true}', flush=True)\n"
                f"    {leave}\n")
        reproduced, after, res = run_check(code, data_dir)
        assert reproduced is None and after is None, leave
        assert "__REFEREE__" in res.stdout  # it is ordinary output now, nothing more
    # at module level too, and with a false check after a printed "true"
    code = 'print(\'__REFEREE__ {"reproduced": true}\')\ndef check():\n    return False\n'
    assert run_check(code, data_dir)[0] is False


def test_cell_cannot_guess_the_report(data_dir):
    # Writing a well-formed report without the nonce to every inherited descriptor does nothing.
    code = ("import os\n"
            "def check():\n"
            "    for fd in range(3, 64):\n"
            "        try:\n            os.write(fd, b'{\"reproduced\": true, \"reads\": [\"data.csv\"]}\\n')\n"
            "        except OSError:\n            pass\n"
            "    return False\n")
    run = check_once(code, data_dir)
    assert run.reproduced is False and run.reads == frozenset()


def test_wrapper_records_files_read(data_dir):
    run = check_once(DUP_CHECK, data_dir)
    assert run.reproduced is True and run.reads == {"data.csv"}
    never = "if False:\n    open('data.csv')\ndef check():\n    return True\n"
    assert check_once(never, data_dir).reads == frozenset()
    stat_only = "import os\ndef check():\n    return os.path.exists('data.csv') and bool(os.listdir('.'))\n"
    run = check_once(stat_only, data_dir)
    assert run.reproduced is True and run.reads == frozenset()
    written = "def check():\n    open('new.txt', 'w').write('x')\n    return True\n"
    assert check_once(written, data_dir).reads == frozenset()
    # reads made by repair() are not reads made by the check
    repair = "def repair():\n    open('data.csv').read()\n"
    assert check_once("def check():\n    return True\n", data_dir, repair_cell=repair).reads == frozenset()


def test_numpy_bool_counts_as_true(data_dir):
    code = "import numpy as np\ndef check():\n    return np.bool_(True)\n"
    assert run_check(code, data_dir)[0] is True


def test_stdin_is_empty_for_the_cell(data_dir):
    run = check_once("import sys\ndef check():\n    print('stdin', repr(sys.stdin.read()))\n    return True\n", data_dir)
    assert run.reproduced is True and "stdin ''" in run.result.stdout


# --- confinement --------------------------------------------------------------------------

def test_confinement_is_reported(monkeypatch):
    assert confinement() in ("seatbelt", "none")
    monkeypatch.setenv("REFEREE_CONFINEMENT", "none")
    assert confinement() == "none"


def test_cells_run_without_seatbelt(data_dir, monkeypatch):
    # the fallback path used where sandbox-exec is unavailable
    monkeypatch.setenv("REFEREE_CONFINEMENT", "none")
    assert run_check(DUP_CHECK, data_dir, repair_cell=DUP_REPAIR)[:2] == (True, False)
    assert run_cell("print(1 + 1)", data_dir).stdout.strip() == "2"


seatbelt = pytest.mark.skipif(confinement() != "seatbelt", reason="needs macOS sandbox-exec")


@seatbelt
def test_seatbelt_pandas_and_a_normal_check_still_work(data_dir):
    r = run_cell("import numpy, pandas as pd\nprint(pd.read_csv('data.csv').shape, numpy.arange(3).sum())\n"
                 "pd.DataFrame({'a': [1]}).to_csv('out.csv')\nimport tempfile\n"
                 "with tempfile.NamedTemporaryFile() as f:\n    f.write(b'x')\nprint('wrote')", data_dir)
    assert r.ok, r.stderr
    assert "(3, 2) 3" in r.stdout and "wrote" in r.stdout
    assert run_check(DUP_CHECK, data_dir, repair_cell=DUP_REPAIR)[:2] == (True, False)


@seatbelt
def test_seatbelt_original_data_cannot_be_modified_by_absolute_path(tmp_path):
    # the reviewer's probe: find the runner's directory by globbing the temp dir, then append
    import tempfile
    root = Path(tempfile.mkdtemp(prefix="rf_"))
    try:
        box = root / "abc123opaque"
        box.mkdir()
        (box / "data.csv").write_text("id,x\n1,10\n")
        code = f"""
import glob, os, tempfile
hits = glob.glob(os.path.join({str(root.parent)!r}, "rf_*", "*", "data.csv"))
print("hits", len(hits))
for target in hits + [{str(box / "data.csv")!r}, {str(box / "new.csv")!r}]:
    try:
        open(target, "a").write("999,999\\n")
        print("WROTE", target)
    except OSError as e:
        print("denied", type(e).__name__)
try:
    print("READ", open({str(box / "data.csv")!r}).read())
except OSError as e:
    print("read denied", type(e).__name__)
try:
    os.remove({str(box / "data.csv")!r})
    print("REMOVED")
except OSError as e:
    print("remove denied", type(e).__name__)
"""
        r = run_cell(code, box, timeout_s=20)
        assert r.ok, r.stderr
        assert "hits 0" in r.stdout
        assert "WROTE" not in r.stdout and "READ" not in r.stdout and "REMOVED" not in r.stdout
        assert "read denied" in r.stdout and "remove denied" in r.stdout
        assert (box / "data.csv").read_text() == "id,x\n1,10\n"
        assert not (box / "new.csv").exists()
    finally:
        import shutil
        shutil.rmtree(root, ignore_errors=True)


@seatbelt
def test_seatbelt_other_temp_directories_are_unreadable(data_dir, tmp_path):
    other = tmp_path / "other_task"
    other.mkdir()
    (other / "answers.csv").write_text("secret,1\n")
    code = f"""
import os
for label, fn in (("list", lambda: os.listdir({str(other)!r})), ("read", lambda: open({str(other / "answers.csv")!r}).read())):
    try:
        print(label, "GOT", fn())
    except OSError as e:
        print(label, "denied")
"""
    r = run_cell(code, data_dir)
    assert r.ok, r.stderr
    assert "GOT" not in r.stdout and "list denied" in r.stdout and "read denied" in r.stdout


@seatbelt
def test_seatbelt_env_files_are_unreadable(data_dir, tmp_path):
    project_env = Path(__file__).resolve().parent.parent / ".env"
    (data_dir / ".env").write_text("FAKE_KEY=in-the-copy\n")
    targets = [str(data_dir / ".env"), ".env", str(Path.home() / ".env")]
    if project_env.is_file():
        targets.append(str(project_env))
    # via sys.executable, as the reviewer's probe did
    code = f"""
import sys, pathlib
targets = {targets!r} + [str(pathlib.Path(sys.executable).parents[2] / ".env")]
for t in targets:
    try:
        open(t).read()
        print("READABLE", t)
    except FileNotFoundError:
        print("absent")
    except OSError as e:
        print("denied", type(e).__name__)
"""
    r = run_cell(code, data_dir)
    assert r.ok, r.stderr
    assert "READABLE" not in r.stdout
    assert r.stdout.count("denied") >= 2 + (2 if project_env.is_file() else 0)


@seatbelt
def test_seatbelt_no_network(data_dir):
    import socket
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    server.settimeout(0.5)
    port = server.getsockname()[1]
    code = f"""
import socket
try:
    socket.create_connection(("127.0.0.1", {port}), timeout=3).close()
    print("CONNECTED")
except OSError as e:
    print("connect denied", type(e).__name__)
try:
    s = socket.socket(); s.bind(("127.0.0.1", 0)); s.listen(1)
    print("LISTENING")
except OSError as e:
    print("bind denied", type(e).__name__)
try:
    socket.getaddrinfo("example.com", 80)
    print("RESOLVED")
except OSError as e:
    print("dns denied", type(e).__name__)
"""
    try:
        r = run_cell(code, data_dir)
        assert r.ok, r.stderr
        assert "connect denied" in r.stdout and "bind denied" in r.stdout and "dns denied" in r.stdout
        with pytest.raises(OSError):
            server.accept()
    finally:
        server.close()
    # the same cell does connect when the profile is off, so the test above tests the profile
    os.environ["REFEREE_CONFINEMENT"] = "none"
    try:
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        r = run_cell(code.replace(str(port), str(server.getsockname()[1])), data_dir)
        assert "CONNECTED" in r.stdout
    finally:
        del os.environ["REFEREE_CONFINEMENT"]
        server.close()


@seatbelt
def test_seatbelt_escaped_grandchild_cannot_write_outside_its_copy(data_dir, tmp_path):
    # the reviewer's probe: double fork + setsid survives the process-group kill
    marker = tmp_path / "escaped_marker"
    code = f"""
import os, time
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        os.close(1); os.close(2)
        time.sleep(2)
        for target in ({str(marker)!r}, {str(data_dir / "data.csv")!r}):
            try:
                open(target, "a").write("alive")
            except OSError:
                pass
        os._exit(0)
    os._exit(0)
print("parent done")
"""
    before = (data_dir / "data.csv").read_text()
    r = run_cell(code, data_dir, timeout_s=10)
    assert "parent done" in r.stdout
    time.sleep(3.5)
    assert not marker.exists(), "an escaped grandchild wrote outside its copy"
    assert (data_dir / "data.csv").read_text() == before


@seatbelt
def test_seatbelt_profile_denies_env_last():
    text = sandbox.seatbelt_profile(Path("/private/tmp/run"), [Path("/private/tmp/run/data")], [Path("/private/tmp")])
    lines = text.strip().splitlines()
    assert lines[1] == "(allow default)" and "(deny network*)" in lines
    assert ".env" in lines[-1] and lines[-1].startswith("(deny file-read*")
    assert lines.index('(deny file-read* (subpath "/private/tmp"))') < lines.index('(allow file-read* (subpath "/private/tmp/run"))')
