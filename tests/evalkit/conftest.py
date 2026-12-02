"""Shared fixtures for evalkit tests. Development kinds only (see test_lock for the one exception)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from evalkit_stubs import StubHost  # noqa: F401

GIT = ["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", "-c", "commit.gpgsign=false"]


@pytest.fixture
def git_repo(tmp_path: Path):
    """A throwaway git repo; returns (root, commit_fn)."""
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(GIT + ["init", "-q", str(root)], check=True)

    def commit(files: dict[str, str], msg: str = "c") -> str:
        for rel, text in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        subprocess.run(GIT + ["-C", str(root), "add", "-A"], check=True)
        subprocess.run(GIT + ["-C", str(root), "commit", "-q", "-m", msg], check=True)
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()

    return root, commit


@pytest.fixture
def dev_families():
    from evalkit.split import make_split

    return make_split()["dev_families"]
