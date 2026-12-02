"""The held-out lock.

Nothing may generate, materialize, grade or run a task whose flaw kind is in the
held-out set until the pre-registration has been committed. The proof is a file
``prereg/LOCK`` that names a full 40-character commit hash which

1. exists in this git repository,
2. is an ancestor of (or equal to) the current ``HEAD``, and
3. contains ``prereg/PREREGISTRATION.md`` and ``prereg/prereg.json``.

``locked_config()`` returns the machine-readable pre-registration as it is in
that commit (read with ``git show``, never from the working tree), and
``code_state()`` reports ``HEAD`` and whether the tree is dirty.

There is deliberately no environment variable, flag or argument that skips this
check. Tests point ``REPO_ROOT`` at a throwaway git repository instead.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
LOCK_RELPATH = "prereg/LOCK"
PREREG_RELPATH = "prereg/PREREGISTRATION.md"
CONFIG_RELPATH = "prereg/prereg.json"
# Untracked files under these directories do not make the tree dirty (run outputs, fetched data).
UNTRACKED_OK = ("runs/", "data/")

_HASH = re.compile(r"\b[0-9a-f]{40}\b")


class HeldOutLocked(RuntimeError):
    """Raised when held-out work is attempted before the pre-registration is locked."""


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=30)


def assert_heldout_allowed(root: Path | None = None) -> str:
    """Return the locked commit hash, or raise :class:`HeldOutLocked`."""
    root = Path(root) if root is not None else REPO_ROOT
    lock = root / LOCK_RELPATH
    if not lock.is_file():
        raise HeldOutLocked(f"held-out split is locked: {LOCK_RELPATH} does not exist")
    hashes = _HASH.findall(lock.read_text(encoding="utf-8", errors="replace").lower())
    if len(set(hashes)) != 1:
        raise HeldOutLocked(f"{LOCK_RELPATH} must name exactly one full 40-character commit hash")
    commit = hashes[0]
    try:
        if _git(root, "cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
            raise HeldOutLocked(f"{LOCK_RELPATH} names {commit}, which is not a commit in this repository")
        if _git(root, "merge-base", "--is-ancestor", commit, "HEAD").returncode != 0:
            raise HeldOutLocked(f"locked commit {commit} is not an ancestor of HEAD")
        if _git(root, "cat-file", "-e", f"{commit}:{PREREG_RELPATH}").returncode != 0:
            raise HeldOutLocked(f"locked commit {commit} does not contain {PREREG_RELPATH}")
        if _git(root, "cat-file", "-e", f"{commit}:{CONFIG_RELPATH}").returncode != 0:
            raise HeldOutLocked(f"locked commit {commit} does not contain {CONFIG_RELPATH}")
    except (OSError, subprocess.SubprocessError) as exc:
        raise HeldOutLocked(f"could not verify {LOCK_RELPATH} with git: {exc}") from exc
    return commit


def locked_config(root: Path | None = None) -> dict:
    """The pre-registered run design, read from the locked commit (not the working tree).

    Checks the lock first; the returned dict carries ``locked_commit``.
    """
    root = Path(root) if root is not None else REPO_ROOT
    commit = assert_heldout_allowed(root)
    try:
        res = _git(root, "show", f"{commit}:{CONFIG_RELPATH}")
    except (OSError, subprocess.SubprocessError) as exc:
        raise HeldOutLocked(f"could not read {CONFIG_RELPATH} from {commit}: {exc}") from exc
    if res.returncode != 0:
        raise HeldOutLocked(f"could not read {CONFIG_RELPATH} from {commit}: {res.stderr.strip()}")
    try:
        cfg = json.loads(res.stdout)
    except ValueError as exc:
        raise HeldOutLocked(f"{CONFIG_RELPATH} in {commit} is not valid JSON: {exc}") from exc
    if not isinstance(cfg, dict):
        raise HeldOutLocked(f"{CONFIG_RELPATH} in {commit} is not a JSON object")
    cfg["locked_commit"] = commit
    return cfg


def code_state(root: Path | None = None) -> dict:
    """``{"git_commit": HEAD or None, "dirty": bool, "dirty_paths": [...]}``.

    Dirty means any tracked change (staged or not) or any untracked, non-ignored file
    outside ``runs/`` and ``data/``. Outside a git repository: commit None, dirty True.
    """
    root = Path(root) if root is not None else REPO_ROOT
    try:
        head = _git(root, "rev-parse", "HEAD")
        st = _git(root, "status", "--porcelain", "--untracked-files=all")
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "dirty": True, "dirty_paths": ["<git unavailable>"]}
    if head.returncode != 0 or st.returncode != 0:
        return {"git_commit": None, "dirty": True, "dirty_paths": ["<not a git repository>"]}
    paths = []
    for line in st.stdout.splitlines():
        if len(line) < 4:
            continue
        code, path = line[:2], line[3:].strip().strip('"')
        if code == "??" and path.startswith(UNTRACKED_OK):
            continue
        paths.append(path)
    return {"git_commit": head.stdout.strip(), "dirty": bool(paths), "dirty_paths": paths}


def code_changed_since(commit: str, root: Path | None = None, *, exclude: str = "prereg") -> list[str]:
    """Files outside ``exclude/`` that differ between ``commit`` and ``HEAD``.

    Raises :class:`HeldOutLocked` if ``commit`` cannot be compared.
    """
    root = Path(root) if root is not None else REPO_ROOT
    try:
        res = _git(root, "diff", "--name-only", commit, "HEAD", "--", ".", f":(exclude){exclude}")
    except (OSError, subprocess.SubprocessError) as exc:
        raise HeldOutLocked(f"could not compare code commit {commit} with HEAD: {exc}") from exc
    if res.returncode != 0:
        raise HeldOutLocked(f"could not compare code commit {commit} with HEAD: {res.stderr.strip()}")
    return [x for x in res.stdout.splitlines() if x.strip()]


def require_allowed(family_id: str, flaw_kind: str | None = None) -> None:
    """Refuse (before any generation) if this family or kind is held-out and unlocked.

    The family's kind is looked up from registry metadata, so a ref that carries
    a wrong ``flaw_kind`` cannot slip past. Unknown families are refused too.
    """
    from .split import make_split
    from .tasks import family_info

    info = family_info(family_id)  # raises KeyError for an unknown family
    split = make_split()
    held = set(split["heldout_kinds"])
    if info.flaw_kind in held or (flaw_kind is not None and flaw_kind in held):
        assert_heldout_allowed()
