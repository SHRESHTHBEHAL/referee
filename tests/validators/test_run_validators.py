from pathlib import Path

from referee.types import Suspicion
from referee.validators import cell_for, run_validators
from validator_helpers import FIX


def test_non_tabular_assets_do_not_raise(tmp_path: Path):
    (tmp_path / "empty.csv").write_text("")
    (tmp_path / "tiny.csv").write_text("a,b\n1,2\n3,4\n5,6\n")
    (tmp_path / "run.log").write_text("iteration 1 loss=0.3\niteration 2 loss=nan\n")
    (tmp_path / "weird.tsv").write_text("\x00\x01binary")
    (tmp_path / "ragged.csv").write_text("a,b\n1\n2,3,4\n,,\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "notes.txt").write_text("free text")
    out = run_validators(tmp_path)
    assert isinstance(out, list)
    assert out == []


def test_missing_directory_returns_empty(tmp_path: Path):
    assert run_validators(tmp_path / "nope") == []


def test_clean_fixtures_have_zero_suspicions():
    clean_dirs = sorted(FIX.glob("*/clean"))
    assert len(clean_dirs) >= 15
    found = {str(d.relative_to(FIX)): [(s.check, s.detail) for s in run_validators(d)] for d in clean_dirs}
    assert all(v == [] for v in found.values()), {k: v for k, v in found.items() if v}


def test_every_flawed_fixture_is_caught():
    for d in sorted(FIX.glob("*/flawed")):
        assert run_validators(d), d


def test_cell_for_unknown_check_is_none():
    assert cell_for(Suspicion("nonsense.check", "a.csv", "{}", "", None)) is None
    assert cell_for(Suspicion("units.scale_cluster", "a.csv", "not json", "", None)) is None
