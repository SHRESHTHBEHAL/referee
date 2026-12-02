"""Lock tests.

``test_heldout_blocked_without_lock`` is the only test that touches a held-out
family, and it asserts the refusal happens before ``generate`` is ever called.
"""
import json

import pytest

from evalkit import lock
from evalkit.lock import HeldOutLocked, assert_heldout_allowed, code_state, locked_config
from evalkit.runner import read_rows, run
from evalkit.split import make_split
from evalkit.tasks import TaskRef, grade, make_ref, materialize

from evalkit_stubs import StubHost


def test_missing_lock_raises(tmp_path):
    with pytest.raises(HeldOutLocked, match="does not exist"):
        assert_heldout_allowed(tmp_path)


def test_lock_without_hash_raises(git_repo):
    root, commit = git_repo
    commit({"prereg/PREREGISTRATION.md": "x", "prereg/LOCK": "TODO\n"})
    with pytest.raises(HeldOutLocked, match="40-character"):
        assert_heldout_allowed(root)


def test_lock_naming_unknown_commit_raises(git_repo):
    root, commit = git_repo
    commit({"prereg/PREREGISTRATION.md": "x"})
    (root / "prereg/LOCK").write_text("0123456789abcdef0123456789abcdef01234567\n")
    with pytest.raises(HeldOutLocked, match="not a commit"):
        assert_heldout_allowed(root)


def test_lock_commit_without_prereg_raises(git_repo):
    root, commit = git_repo
    h = commit({"README": "x"})
    commit({"prereg/PREREGISTRATION.md": "added later"})
    (root / "prereg/LOCK").write_text(h + "\n")
    with pytest.raises(HeldOutLocked, match="does not contain"):
        assert_heldout_allowed(root)


def test_uncommitted_prereg_is_not_enough(git_repo):
    root, commit = git_repo
    h = commit({"README": "x"})
    (root / "prereg").mkdir()
    (root / "prereg/PREREGISTRATION.md").write_text("on disk only")
    (root / "prereg/LOCK").write_text(h)
    with pytest.raises(HeldOutLocked):
        assert_heldout_allowed(root)


def test_valid_lock_passes(git_repo):
    root, commit = git_repo
    h = commit({"prereg/PREREGISTRATION.md": "thresholds", "prereg/prereg.json": "{}"})
    commit({"prereg/LOCK": f"{h}\n"}, "lock")
    assert assert_heldout_allowed(root) == h


def test_lock_fails_without_prereg_json_in_locked_commit(git_repo):
    root, commit = git_repo
    h = commit({"prereg/PREREGISTRATION.md": "thresholds"})
    commit({"prereg/prereg.json": "{}", "prereg/LOCK": f"{h}\n"}, "json added after the locked commit")
    with pytest.raises(HeldOutLocked, match="prereg.json"):
        assert_heldout_allowed(root)


def test_locked_config_reads_the_commit_not_the_working_tree(git_repo):
    root, commit = git_repo
    h = commit({"prereg/PREREGISTRATION.md": "x", "prereg/prereg.json": json.dumps({"heldout_seeds": [0, 1]})})
    commit({"prereg/LOCK": f"{h}\n"}, "lock")
    (root / "prereg/prereg.json").write_text(json.dumps({"heldout_seeds": [0, 1, 2, 3]}))  # edited afterwards
    cfg = locked_config(root)
    assert cfg["heldout_seeds"] == [0, 1] and cfg["locked_commit"] == h
    commit({"prereg/prereg.json": json.dumps({"heldout_seeds": [7]})}, "edited and committed after the lock")
    assert locked_config(root)["heldout_seeds"] == [0, 1]


def test_code_state_ignores_untracked_runs_and_data_only(git_repo):
    root, commit = git_repo
    h = commit({"code.py": "x = 1\n"})
    (root / "runs/heldout").mkdir(parents=True)
    (root / "runs/heldout/grades.jsonl").write_text("")
    (root / "data").mkdir()
    (root / "data/x.csv").write_text("a\n")
    assert code_state(root) == {"git_commit": h, "dirty": False, "dirty_paths": []}
    (root / "notes.txt").write_text("untracked")
    assert code_state(root)["dirty"] is True
    (root / "notes.txt").unlink()
    (root / "code.py").write_text("x = 2\n")
    assert code_state(root)["dirty_paths"] == ["code.py"]


def test_heldout_blocked_without_lock(tmp_path, monkeypatch):
    from shb import registry

    monkeypatch.setattr(lock, "REPO_ROOT", tmp_path)  # no prereg/LOCK here
    split = make_split()
    generated = []

    def tripwire(*a, **k):
        generated.append(a)
        raise AssertionError("a held-out instance was generated")

    for fid in split["heldout_families"]:
        monkeypatch.setattr(registry.get(fid), "generate", tripwire)

    fam = split["heldout_families"][0]
    ref = make_ref(fam, 0, "trapped")  # metadata only
    with pytest.raises(HeldOutLocked):
        materialize(ref, tmp_path / "box")
    with pytest.raises(HeldOutLocked):
        grade(ref, {"answers": {}})
    host = StubHost()
    with pytest.raises(HeldOutLocked):
        run(0, [ref], host, tmp_path / "out")
    # A ref that lies about its kind is still refused: the kind comes from the registry.
    liar = TaskRef(family=fam, seed=0, variant="clean", flaw_kind=split["dev_kinds"][0], task_id="x")
    with pytest.raises(HeldOutLocked):
        materialize(liar, tmp_path / "box")
    # A held-out ref mixed into a dev batch blocks the whole batch up front.
    dev_ref = make_ref(split["dev_families"][0], 0, "clean")
    with pytest.raises(HeldOutLocked):
        run(0, [dev_ref, ref], host, tmp_path / "out2")
    assert generated == []
    assert host.calls == []
    assert read_rows(tmp_path / "out") == [] and read_rows(tmp_path / "out2") == []
    assert not (tmp_path / "box").exists()
