"""Bias guardrails, as tests.

Referee reviews data files and numeric claims. It does not rank, score, recommend or simulate people.
These tests pin the two places where a protected attribute could leak in: the text the models are
given, and the one real-world dataset, which is country-level and is blinded before any model sees it.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Every file whose text is sent to a model.
PROMPT_SOURCES = [
    "referee/prompts.py",
    "referee/skeptic.py",
    "referee/recompute.py",
    "integrations/instruction.py",
    "integrations/fallback_host.py",
]

PROTECTED_TERMS = [
    "gender", "male", "female", "caste", "religion", "religious", "race", "racial",
    "ethnic", "ethnicity", "nationality", "disability", "disabled",
]


@pytest.mark.parametrize("path", PROMPT_SOURCES)
def test_no_protected_attributes_in_prompts(path):
    text = (ROOT / path).read_text(encoding="utf-8")
    found = [t for t in PROTECTED_TERMS if re.search(rf"\b{t}\b", text, flags=re.IGNORECASE)]
    assert found == [], f"{path} mentions protected attributes: {found}"


def test_fetch_script_keeps_the_unblinded_file_away_from_the_model():
    src = (ROOT / "scripts" / "fetch_case_a.py").read_text(encoding="utf-8")
    # the raw download and the claim files that name excluded rows live in "<out>_raw", not in <out>
    assert '(args.out.name + "_raw")' in src
    assert 'raw_path.parent / "claims"' in src


def test_blinding_replaces_names_with_shuffled_codes():
    import importlib.util

    spec = importlib.util.spec_from_file_location("fetch_case_a", ROOT / "scripts" / "fetch_case_a.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    names = ["Aland", "Borduria", "Carpania", "Dalmasca", "Elbonia", "Freedonia"]
    codes = mod.unit_codes(names)
    assert sorted(codes.values()) == [f"U{i:02d}" for i in range(1, 7)]
    # codes must not follow alphabetical order, or position in the alphabet would identify a unit
    assert [codes[n] for n in names] != sorted(codes.values())
    assert not any(name.lower() in code.lower() for name, code in codes.items())


def test_blinded_case_has_no_country_names():
    panel = ROOT / "data" / "realworld" / "case_a" / "panel.csv"
    if not panel.exists():
        pytest.skip("case A data not downloaded; run scripts/fetch_case_a.py")
    import pandas as pd

    df = pd.read_csv(panel)
    assert list(df.columns) == ["unit", "period", "debt_ratio_pct", "real_growth_pct"]
    assert df["unit"].astype(str).str.fullmatch(r"U\d\d").all()
    assert df["period"].between(1, 64).all()
