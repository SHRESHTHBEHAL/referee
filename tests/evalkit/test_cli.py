"""CLI tests, offline, with a stub standing in for the real FallbackHost."""
import json
import sys
import types

import pytest

from evalkit import cli, lock
from evalkit.lock import HeldOutLocked
from evalkit.runner import read_rows

from evalkit_stubs import StubHost


@pytest.fixture
def fake_fallback(monkeypatch):
    made = []

    class FakeFallbackHost(StubHost):
        def __init__(self, llm, referee_llm):
            super().__init__()
            made.append(self)

    mod = types.ModuleType("integrations.fallback_host")
    mod.FallbackHost = FakeFallbackHost
    monkeypatch.setitem(sys.modules, "integrations.fallback_host", mod)
    return made


def test_splits_writes_json(tmp_path, capsys):
    out = tmp_path / "split.json"
    assert cli.main(["splits", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["heldout_kinds"] == json.loads(capsys.readouterr().out)["heldout_kinds"]


def test_live_flag_required_for_real_models(tmp_path, fake_fallback):
    with pytest.raises(SystemExit, match="--live"):
        cli.main(["headroom", "--n", "1", "--model", "gemini:x", "--runs", str(tmp_path)])
    with pytest.raises(SystemExit, match="--live"):
        cli.main(["ladder", "--host", "openscience", "--runs", str(tmp_path)])
    assert fake_fallback == []


def test_heldout_command_refuses_without_lock(tmp_path, monkeypatch, fake_fallback):
    monkeypatch.setattr(lock, "REPO_ROOT", tmp_path)
    with pytest.raises(HeldOutLocked):
        cli.main(["heldout"])
    assert fake_fallback == []  # refused before even building a host
    assert not (tmp_path / "heldout").exists()


def test_ladder_rejects_heldout_split(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["ladder", "--split", "heldout", "--runs", str(tmp_path)])


def test_headroom_prereg_report_offline(tmp_path, fake_fallback, capsys):
    runs = tmp_path / "runs"
    assert cli.main(["headroom", "--n", "3", "--runs", str(runs), "--workers", "2"]) == 0
    h = json.loads((runs / "headroom" / "headroom.json").read_text())
    assert h["n_trapped"] == 3 and h["n_clean"] == 3 and "threshold" in h
    out = tmp_path / "PREREG.md"
    assert cli.main(["prereg", "--headroom", str(runs / "headroom" / "headroom.json"),
                     "--code-commit", "a" * 40, "--out", str(out)]) == 0
    assert "a" * 40 in out.read_text()
    assert cli.main(["ladder", "--rungs", "0,3", "--seeds", "1", "--runs", str(runs), "--workers", "4"]) == 0
    assert cli.main(["report", "--run", str(runs / "ladder-dev"), "--resamples", "500"]) == 0
    rep = json.loads((runs / "ladder-dev" / "report.json").read_text())
    assert "rung3_minus_rung0" in rep["comparisons"]
    assert (runs / "ladder-dev" / "heatmap.png").stat().st_size > 10_000


# --- held-out guard -----------------------------------------------------------
# These tests never touch a held-out family: the split seen by the CLI is replaced by
# one whose "held-out" family is a development family, so only development tasks run.
def _locked_repo(git_repo, monkeypatch, dev_families, **override):
    from evalkit.prereg import prereg_config
    from evalkit.split import make_split
    from evalkit.tasks import family_info

    root, commit = git_repo
    code = commit({"code.py": "x = 1\n"}, "code freeze")
    fam = dev_families[0]
    fake = {**make_split(), "heldout_kinds": [family_info(fam).flaw_kind], "heldout_families": [fam]}
    monkeypatch.setattr(cli, "make_split", lambda: fake)
    cfg = prereg_config(fake, {"confident_wrong_rate": 0.3},
                        {"host": "fallback", "model": "mock", "referee_model": "mock"}, code)
    cfg["heldout_seeds"] = [0]
    cfg.update(override)
    p = commit({"prereg/PREREGISTRATION.md": "x", "prereg/prereg.json": json.dumps(cfg)}, "prereg")
    commit({"prereg/LOCK": p + "\n"}, "lock")
    monkeypatch.setattr(lock, "REPO_ROOT", root)
    return root, cfg, commit


def test_heldout_runs_the_locked_design_once(git_repo, monkeypatch, dev_families, fake_fallback):
    root, cfg, _ = _locked_repo(git_repo, monkeypatch, dev_families)
    assert cli.main(["heldout", "--workers", "1"]) == 0
    out = root / "runs" / "heldout"
    rows = read_rows(out)
    assert sorted({r["rung"] for r in rows}) == [0, 3] and len(rows) == 4
    assert {r["seed"] for r in rows} == {0} and all(r["attempts"] == 1 for r in rows)
    rc = json.loads((out / "run.json").read_text())
    assert rc["model"] == "mock" and rc["rungs"] == [0, 3] and rc["seeds"] == [0]
    assert rc["dirty"] is False and len(rc["git_commit"]) == 40 and "confinement" in rc
    assert (out / "COMPLETE").exists()
    with pytest.raises(SystemExit, match="completed run"):
        cli.main(["heldout"])
    assert len(fake_fallback) == 1  # the second call refused before building a host


def test_heldout_refuses_when_complete_marker_exists(git_repo, monkeypatch, dev_families, fake_fallback):
    root, _, _ = _locked_repo(git_repo, monkeypatch, dev_families)
    (root / "runs" / "heldout").mkdir(parents=True)
    (root / "runs" / "heldout" / "COMPLETE").write_text("{}")
    with pytest.raises(SystemExit, match="completed run"):
        cli.main(["heldout"])
    assert fake_fallback == [] and read_rows(root / "runs" / "heldout") == []


@pytest.mark.parametrize("opt", [["--rungs", "0,1,2,3"], ["--seeds", "20"], ["--model", "gemini:x"],
                                 ["--referee-model", "gemini:x"], ["--host", "openscience"],
                                 ["--runs", "elsewhere"], ["--retry-crashes"], ["--style", "posthoc"]])
def test_heldout_has_no_design_options(opt, git_repo, monkeypatch, dev_families, fake_fallback):
    root, _, _ = _locked_repo(git_repo, monkeypatch, dev_families)
    with pytest.raises(SystemExit) as exc:
        cli.main(["heldout", *opt])
    assert exc.value.code == 2  # argparse: unrecognized argument
    assert fake_fallback == [] and not (root / "runs").exists()


def test_heldout_refuses_dirty_tree(git_repo, monkeypatch, dev_families, fake_fallback):
    root, _, _ = _locked_repo(git_repo, monkeypatch, dev_families)
    (root / "code.py").write_text("x = 2\n")
    with pytest.raises(SystemExit, match="uncommitted"):
        cli.main(["heldout"])
    (root / "code.py").write_text("x = 1\n")
    (root / "scratch.py").write_text("untracked")
    with pytest.raises(SystemExit, match="uncommitted"):
        cli.main(["heldout"])
    assert fake_fallback == [] and not (root / "runs").exists()


def test_heldout_refuses_code_changed_after_prereg(git_repo, monkeypatch, dev_families, fake_fallback):
    root, _, commit = _locked_repo(git_repo, monkeypatch, dev_families)
    commit({"code.py": "x = 'tuned after the pre-registration'\n"}, "post-lock change")
    with pytest.raises(SystemExit, match="differ from the pre-registered code commit"):
        cli.main(["heldout"])
    assert fake_fallback == []


def test_heldout_resume_needs_matching_run_json(git_repo, monkeypatch, dev_families, fake_fallback):
    root, _, _ = _locked_repo(git_repo, monkeypatch, dev_families)
    out = root / "runs" / "heldout"
    out.mkdir(parents=True)
    (out / "run.json").write_text(json.dumps({"host": "fallback", "model": "gemini:other",
                                              "referee_model": "mock", "rungs": [0, 3]}))
    with pytest.raises(SystemExit, match="resumed unchanged"):
        cli.main(["heldout"])
    assert fake_fallback == []


def test_ladder_refuses_directory_made_with_another_model(tmp_path, fake_fallback):
    from evalkit.runner import RunConfigMismatch

    out = tmp_path / "ladder-dev"
    out.mkdir()
    (out / "run.json").write_text(json.dumps({"host": "fallback", "model": "gemini:other", "referee_model": "mock"}))
    with pytest.raises(RunConfigMismatch, match="new directory"):
        cli.main(["ladder", "--rungs", "0", "--seeds", "1", "--runs", str(tmp_path)])
    assert read_rows(out) == []


def test_ladder_retry_crashes_option(tmp_path, monkeypatch, fake_fallback):
    from evalkit import runner

    calls = {"n": 0}
    real = runner.materialize

    def flaky(ref, d):  # every attempt crashes during the first invocation
        calls["n"] += 1
        raise RuntimeError("transient")

    monkeypatch.setattr(runner, "materialize", flaky)
    assert cli.main(["ladder", "--rungs", "0", "--seeds", "1", "--runs", str(tmp_path), "--workers", "1"]) == 0
    out = tmp_path / "ladder-dev"
    first = read_rows(out)
    assert first and all(r["crashed"] and r["attempts"] == 3 for r in first)
    monkeypatch.setattr(runner, "materialize", real)
    assert cli.main(["ladder", "--rungs", "0", "--seeds", "1", "--runs", str(tmp_path)]) == 0
    assert read_rows(out) == first  # without the flag, crash rows count as done
    assert cli.main(["ladder", "--rungs", "0", "--seeds", "1", "--runs", str(tmp_path), "--retry-crashes"]) == 0
    second = read_rows(out)
    assert len(second) == len(first) and not any(r["crashed"] for r in second)
