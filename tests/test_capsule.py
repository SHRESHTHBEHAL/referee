import subprocess
import sys
from pathlib import Path

from referee.capsule import write_capsules
from referee.types import Finding

from tests.test_gate import CLEAN, DUP_CHECK, EVIDENCE, FLAWED


def _finding(check=DUP_CHECK, kind="data_leakage", evidence=EVIDENCE):
    return Finding(kind=kind, evidence=evidence, check_cell=check, repair_cell=None,
                   corrected_answers=None, source="skeptic")


def _pytest(out_dir: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(out_dir), *args],
        capture_output=True, text=True, cwd=out_dir.parent, timeout=120,
    )


def test_capsule_passes_on_flawed_and_fails_on_clean(tmp_path):
    out = tmp_path / "capsules"
    paths = write_capsules([_finding()], FLAWED, out)
    assert [p.name for p in paths] == ["test_data_leakage_1.py"]
    assert (out / "conftest.py").is_file()
    text = paths[0].read_text()
    assert "def check():" in text and "def test_flaw_reproduces(data_dir" in text
    assert "S014" in text  # the evidence is recorded in the capsule

    flawed = _pytest(out, "--data-dir", str(FLAWED))
    assert flawed.returncode == 0, flawed.stdout + flawed.stderr
    clean = _pytest(out, "--data-dir", str(CLEAN))
    assert clean.returncode == 1, clean.stdout + clean.stderr


def test_capsule_defaults_to_the_reviewed_directory(tmp_path):
    out = tmp_path / "capsules"
    write_capsules([_finding()], FLAWED, out)
    res = _pytest(out)
    assert res.returncode == 0, res.stdout + res.stderr


def test_capsule_names_and_awkward_cells(tmp_path):
    # module-level file access, triple quotes, backslashes and a docstring-breaking evidence string
    awkward = (
        "import pandas as pd\n"
        "df = pd.read_csv('readings.csv')\n"
        "NOTE = '''a \"\"\" b'''\n"
        "SEP = '\\t'\n"
        "def check():\n"
        "    print(len(df), repr(SEP))\n"
        "    return bool(df.duplicated().any()) and SEP == chr(9)\n"
    )
    findings = [
        _finding(),
        _finding(check=awkward, kind="Unit Mismatch!", evidence='43 rows """ and a \\ backslash'),
    ]
    out = tmp_path / "capsules"
    paths = write_capsules(findings, FLAWED, out)
    assert [p.name for p in paths] == ["test_data_leakage_1.py", "test_unit_mismatch_2.py"]
    for p in paths:
        compile(p.read_text(), str(p), "exec")
    res = _pytest(out, "--data-dir", str(FLAWED))
    assert res.returncode == 0, res.stdout + res.stderr
    assert "2 passed" in res.stdout


def test_no_findings_writes_nothing(tmp_path):
    out = tmp_path / "capsules"
    assert write_capsules([], FLAWED, out) == []
    assert not out.exists()


def test_capsule_uses_the_gates_truthiness(tmp_path):
    # A numpy bool is kept by the gate (bool()), so its capsule must pass too.
    from referee.gate import gate

    numpy_bool = DUP_CHECK.replace("return bool(df.duplicated().any())", "return df.duplicated().any()")
    finding = _finding(check=numpy_bool)
    assert gate([finding], FLAWED)[0].kept
    out = tmp_path / "capsules"
    write_capsules([finding], FLAWED, out)
    assert _pytest(out, "--data-dir", str(FLAWED)).returncode == 0
    assert _pytest(out, "--data-dir", str(CLEAN)).returncode == 1


def test_capsule_runs_on_a_copy_of_the_data_dir(tmp_path):
    import shutil

    data = tmp_path / "data"
    shutil.copytree(FLAWED, data)
    before = (data / "readings.csv").read_bytes()
    vandal = (
        "import os, pandas as pd\n"
        "def check():\n"
        "    df = pd.read_csv('readings.csv')\n"
        "    df.head(1).to_csv('readings.csv', index=False)\n"
        "    open('extra.txt', 'w').write('x')\n"
        "    print(os.getcwd())\n"
        "    return bool(df.duplicated().any())\n"
    )
    out = tmp_path / "capsules"
    write_capsules([_finding(check=vandal)], data, out)
    res = _pytest(out, "--data-dir", str(data))
    assert res.returncode == 0, res.stdout + res.stderr
    assert (data / "readings.csv").read_bytes() == before
    assert sorted(p.name for p in data.iterdir()) == ["readings.csv"]
