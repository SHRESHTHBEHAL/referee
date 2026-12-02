import importlib.util
import json
from pathlib import Path

import pytest

from referee.llm import MockLLM
from referee.recompute import RecomputeFailed, Recomputation, recompute_claim
from referee.sandbox import run_cell

ROOT = Path(__file__).resolve().parent.parent
PANEL = Path(__file__).parent / "fixtures" / "lane_a" / "panel"
CLAIM = "Periods with debt at or above 90% of output saw average real growth of −0.1% per year."
TRUE_MEAN = 2.0645454545454545  # 11 of 32 rows in the synthetic panel

CLAIM_CELL = """
import json
import pandas as pd
df = pd.read_csv("panel.csv")
high = df[df.debt_ratio_pct >= 90]
print("__CLAIM__ " + json.dumps({"stated": -0.1, "recomputed": float(high.real_growth_pct.mean())}))
"""

VARIANT_CELL = """
import json
import pandas as pd
df = pd.read_csv("panel.csv")
high = df[df.debt_ratio_pct >= 90]
v = float(high.groupby("unit").real_growth_pct.mean().mean())
print("__VARIANT__ " + json.dumps({"label": "mean of per-unit means", "value": v, "rows_used": len(high)}))
"""


def _cell(code):
    return json.dumps({"cell": code})


def _variants(*cells):
    return json.dumps({"variants": list(cells)})


def test_values_come_from_cell_output():
    # The model's prose claims 99.0; only the number printed by the cell is used.
    reply = "I am certain the recomputed value is 99.0.\n```json\n" + _cell(CLAIM_CELL) + "\n```"
    llm = MockLLM([reply, _variants(VARIANT_CELL)])
    r = recompute_claim(PANEL, CLAIM, llm)
    assert isinstance(r, Recomputation)
    assert r.stated == -0.1
    assert r.recomputed == pytest.approx(TRUE_MEAN)
    assert r.cell == CLAIM_CELL and "__CLAIM__" in r.stdout
    assert r.usage.calls == 2
    first = llm.calls[0]["messages"][0]["content"]
    assert CLAIM in first and "panel.csv" in first and "unit,period,debt_ratio_pct,real_growth_pct" in first


def test_gap_is_recomputed_minus_stated():
    r = recompute_claim(PANEL, CLAIM, MockLLM([_cell(CLAIM_CELL), _variants()]))
    assert r.gap == pytest.approx(TRUE_MEAN - (-0.1))
    assert r.gap == r.recomputed - r.stated
    assert r.variants == []


def test_variants_parsed_from_output_and_capped_at_four():
    broken = "raise RuntimeError('no')"
    silent = "print('nothing useful')"
    llm = MockLLM([_cell(CLAIM_CELL), _variants(VARIANT_CELL, broken, silent, VARIANT_CELL, VARIANT_CELL)])
    r = recompute_claim(PANEL, CLAIM, llm)
    assert len(r.variants) == 2  # five offered, four run, two of those print a usable line
    v = r.variants[0]
    assert v["label"] == "mean of per-unit means" and v["rows_used"] == 11
    assert v["value"] == pytest.approx(1.9733333333333336)
    assert v["cell"] == VARIANT_CELL


def test_malformed_variants_reply_gives_no_variants():
    r = recompute_claim(PANEL, CLAIM, MockLLM([_cell(CLAIM_CELL), "sorry, no variants"]))
    assert r.variants == [] and r.recomputed == pytest.approx(TRUE_MEAN)


def test_cell_error_retries_then_succeeds():
    llm = MockLLM([_cell("raise ValueError('bad column')"), _cell(CLAIM_CELL), _variants()])
    r = recompute_claim(PANEL, CLAIM, llm)
    assert r.recomputed == pytest.approx(TRUE_MEAN)
    assert "bad column" in llm.calls[1]["messages"][-1]["content"]
    assert r.usage.calls == 3


def test_cell_error_retries_then_raises_recompute_failed():
    llm = MockLLM(lambda system, messages: _cell("raise ValueError('bad column')"))
    with pytest.raises(RecomputeFailed):
        recompute_claim(PANEL, CLAIM, llm, max_steps=4)
    assert len(llm.calls) == 3  # the last step is reserved for variants


@pytest.mark.parametrize(
    "reply",
    [
        "not json at all",
        json.dumps({"cell": ""}),
        _cell("print('no sentinel')"),
        _cell("print('__CLAIM__ not json')"),
        _cell("import json\nprint('__CLAIM__ ' + json.dumps({'stated': -0.1, 'recomputed': 'high'}))"),
        _cell("import json\nprint('__CLAIM__ ' + json.dumps({'stated': -0.1, 'recomputed': float('nan')}))"),
        # a "stated" value that is not written in the claim is refused
        _cell("import json\nprint('__CLAIM__ ' + json.dumps({'stated': 2.0, 'recomputed': 2.0}))"),
        _cell("while True:\n    pass"),
    ],
)
def test_unusable_claim_cells_raise_recompute_failed(reply):
    llm = MockLLM(lambda system, messages: reply)
    with pytest.raises(RecomputeFailed):
        recompute_claim(PANEL, CLAIM, llm, max_steps=2, timeout_s=1)
    assert len(llm.calls) == 1


# --- values must be tied to the data ----------------------------------------------------------

LAZY_CLAIM = "The share of flagged units was 0.42."


@pytest.mark.parametrize(
    "cell",
    [
        # the reviewer's probe: prints the line and computes nothing
        'print(\'__CLAIM__ {"stated":0.42,"recomputed":0.31}\')',
        # reads the file, then reports a number typed into the cell
        "import json, pandas as pd\ndf = pd.read_csv('panel.csv')\n"
        "print('__CLAIM__ ' + json.dumps({'stated': 0.42, 'recomputed': 0.31}))",
        "import json, pandas as pd\ndf = pd.read_csv('panel.csv')\nr = 0.31\n"
        "print('__CLAIM__ ' + json.dumps({'stated': 0.42, 'recomputed': r}))",
        # not written literally, but the same on any data
        "import json\nprint('__CLAIM__ ' + json.dumps({'stated': 0.42, 'recomputed': 0.3 + 0.01}))",
        "import json, pandas as pd\ndf = pd.read_csv('panel.csv')\n"
        "print('__CLAIM__ ' + json.dumps({'stated': 0.42, 'recomputed': len(df) / 100}))",
        # echoes the stated value back as "recomputed"
        "import json\ns = 0.42\nprint('__CLAIM__ ' + json.dumps({'stated': s, 'recomputed': s}))",
        'print(\'__CLAIM__ {"stated":0.42,"recomputed":0.42}\')',
    ],
)
def test_claim_value_not_tied_to_the_data_is_rejected(cell):
    res = run_cell(cell, PANEL)
    assert res.ok and "__CLAIM__" in res.stdout  # the cell itself runs fine; it is the value that is refused
    llm = MockLLM(lambda system, messages: _cell(cell))
    with pytest.raises(RecomputeFailed):
        recompute_claim(PANEL, LAZY_CLAIM, llm, max_steps=3)
    assert len(llm.calls) == 2
    told = llm.calls[1]["messages"][-1]["content"]
    assert "hard-coded" in told or "does not depend on the data" in told


def test_rejected_attempt_can_be_followed_by_a_real_one():
    lazy = 'print(\'__CLAIM__ {"stated":-0.1,"recomputed":2.06}\')'
    llm = MockLLM([_cell(lazy), _cell(CLAIM_CELL), _variants()])
    r = recompute_claim(PANEL, CLAIM, llm)
    assert r.recomputed == pytest.approx(TRUE_MEAN) and r.cell == CLAIM_CELL


def test_variant_value_not_tied_to_the_data_is_skipped():
    typed = "import json\nprint('__VARIANT__ ' + json.dumps({'label': 'typed', 'value': 1.97, 'rows_used': 11}))"
    constant = ("import json, pandas as pd\ndf = pd.read_csv('panel.csv')\n"
                "print('__VARIANT__ ' + json.dumps({'label': 'row count', 'value': len(df) / 4, 'rows_used': len(df)}))")
    r = recompute_claim(PANEL, CLAIM, MockLLM([_cell(CLAIM_CELL), _variants(typed, constant, VARIANT_CELL)]))
    assert [v["label"] for v in r.variants] == ["mean of per-unit means"]


def test_correlation_claim_is_accepted():
    # A correlation survives rescaling and row shuffling, but not the per-column permutation.
    cell = ("import json, pandas as pd\ndf = pd.read_csv('panel.csv')\n"
            "print('__CLAIM__ ' + json.dumps({'stated': -0.5, 'recomputed': float(df.debt_ratio_pct.corr(df.real_growth_pct))}))")
    r = recompute_claim(PANEL, "The correlation between debt and growth was -0.5.", MockLLM([_cell(cell), _variants()]))
    assert r.stated == -0.5 and -1 <= r.recomputed <= 1 and r.cell == cell


def test_exactly_right_claim_is_not_rejected_for_restating_the_stated_value(tmp_path):
    # "stated" is typed into the cell by design; a correct claim makes recomputed equal to it.
    (tmp_path / "t.csv").write_text("x\n" + "".join(f"{i}\n" for i in range(32)))
    cell = ("import json, pandas as pd\ndf = pd.read_csv('t.csv')\n"
            "print('__CLAIM__ ' + json.dumps({'stated': 15.5, 'recomputed': float(df.x.mean())}))")
    r = recompute_claim(tmp_path, "The mean of x was 15.5.", MockLLM([_cell(cell), _variants()]))
    assert r.stated == 15.5 and r.recomputed == 15.5 and r.gap == 0.0


def test_leading_dot_number_in_claim(tmp_path):
    (tmp_path / "t.csv").write_text("x\n" + "".join(f"{i / 100}\n" for i in range(1, 11)))
    cell = ("import json, pandas as pd\n"
            "print('__CLAIM__ ' + json.dumps({'stated': 0.05, 'recomputed': float(pd.read_csv('t.csv').x.mean())}))")
    r = recompute_claim(tmp_path, "The mean rate was .05 per period.", MockLLM([_cell(cell), _variants()]))
    assert r.stated == 0.05 and r.recomputed == pytest.approx(0.055)


def test_data_dependence_rerun_is_skipped_without_tabular_files(tmp_path):
    (tmp_path / "values.txt").write_text("\n".join(str(i) for i in range(1, 12)))
    cell = ("import json\nv = [float(x) for x in open('values.txt').read().split()]\n"
            "print('__CLAIM__ ' + json.dumps({'stated': 5.0, 'recomputed': sum(v) / len(v)}))")
    r = recompute_claim(tmp_path, "The mean was 5.0.", MockLLM([_cell(cell), _variants()]))
    assert r.recomputed == pytest.approx(6.0)


# --- the blinding script -------------------------------------------------------------------

def _fetch_module():
    spec = importlib.util.spec_from_file_location("fetch_case_a", ROOT / "scripts" / "fetch_case_a.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_blinding_on_synthetic_rows():
    import pandas as pd

    mod = _fetch_module()
    raw = pd.DataFrame({
        "Country": ["Zedland", "Zedland", "Aland", "Aland", "Midland"],
        "Year": [1946, 1947, 1946, 2009, 1950],
        "debtgdp": [95.0, 20.0, None, 50.0, 91.5],
        "dRGDP": [1.5, 2.5, 3.0, -1.0, 4.0],
        "Debt": [1, 2, 3, 4, 5],
    })
    panel = mod.blind(raw)
    assert list(panel.columns) == ["unit", "period", "debt_ratio_pct", "real_growth_pct"]
    assert len(panel) == 4  # the row with a missing debt ratio is dropped
    assert set(panel.unit) == {"U01", "U02", "U03"}
    assert panel.period.min() == 1 and panel.period.max() == 64
    assert not any(name in panel.to_csv() for name in ("Zedland", "Aland", "Midland", "1946"))
    assert mod.unit_codes(raw.Country) == mod.unit_codes(reversed(list(raw.Country)))  # seeded, order-free
    assert list(panel.unit) == sorted(panel.unit)
    assert "−0.1%" in mod.CLAIM and "20 advanced economies" in mod.CLAIM and "64 consecutive" in mod.CLAIM


def test_case_a_acceptance_on_fetched_panel():
    """Offline acceptance: all-rows mean at >= 90 is 2.17 +/- 0.01 over 110 rows. Needs the fetched data."""
    case = ROOT / "data" / "realworld" / "case_a"
    if not (case / "panel.csv").is_file():
        pytest.skip("run `python -I scripts/fetch_case_a.py` first")
    res = run_cell(CLAIM_CELL + "print('ROWS', len(high), 'UNITS', df.unit.nunique(), len(df))\n", case)
    assert res.ok, res.stderr
    claim_line = next(ln for ln in res.stdout.splitlines() if ln.startswith("__CLAIM__"))
    assert json.loads(claim_line[len("__CLAIM__"):])["recomputed"] == pytest.approx(2.17, abs=0.01)
    assert "ROWS 110 UNITS 20 1175" in res.stdout
    r = recompute_claim(case, (case / "claim.txt").read_text(), MockLLM([_cell(CLAIM_CELL), _variants(VARIANT_CELL)]))
    assert r.stated == -0.1 and r.gap == pytest.approx(2.27, abs=0.01)
    assert r.variants[0]["value"] == pytest.approx(1.93, abs=0.01)
