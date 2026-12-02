from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN = ("import shb", "from shb")


def _offenders(pkg: str) -> list[str]:
    out = []
    for p in (ROOT / pkg).rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        if any(f in text for f in FORBIDDEN):
            out.append(str(p.relative_to(ROOT)))
    return out


def test_referee_never_imports_shb():
    assert (ROOT / "referee").is_dir()
    assert _offenders("referee") == []


def test_only_evalkit_imports_shb():
    assert (ROOT / "integrations").is_dir()
    assert _offenders("integrations") == []
