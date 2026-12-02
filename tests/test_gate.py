from pathlib import Path

import pytest

from referee.gate import REASONS, evidence_in_output, gate, perturbed_copy, returns_constant_true, source_numbers, table_shapes
from referee.types import Finding

FIX = Path(__file__).parent / "fixtures" / "lane_a"
FLAWED = FIX / "dup_flawed"
CLEAN = FIX / "dup_clean"

DUP_CHECK = """
import pandas as pd

def check():
    df = pd.read_csv("readings.csv")
    dup = df[df.duplicated(keep=False)]
    print("rows", len(df), "duplicated rows", int(df.duplicated().sum()))
    print("duplicated sample_id", sorted(dup.sample_id.unique()))
    print(dup.sort_values("sample_id").to_string(index=False))  # the offending rows themselves
    return bool(df.duplicated().any())
"""

DUP_REPAIR = """
import pandas as pd

def repair():
    pd.read_csv("readings.csv").drop_duplicates().to_csv("readings.csv", index=False)
"""

EVIDENCE = "readings.csv has 43 rows of which 3 are exact duplicates: sample_id S005, S014 and S031 each appear twice."


def _f(check=DUP_CHECK, repair=DUP_REPAIR, evidence=EVIDENCE, kind="data_leakage"):
    return Finding(kind=kind, evidence=evidence, check_cell=check, repair_cell=repair,
                   corrected_answers=None, source="skeptic")


def _one(finding, workdir=FLAWED, **kw):
    (res,) = gate([finding], workdir, **kw)
    assert res.reason in REASONS
    assert res.kept == (res.reason == "reproduced")
    return res


def test_keeps_reproducing_finding():
    res = _one(_f())
    assert res.kept and res.reason == "reproduced"
    assert "S014" in res.stdout
    assert "__REFEREE__" not in res.stdout


def test_keeps_reproducing_finding_without_repair():
    assert _one(_f(repair=None)).reason == "reproduced"


def test_same_finding_fails_on_clean_data():
    assert _one(_f(), CLEAN).reason == "check_failed"
    assert _one(_f(repair=None), CLEAN).reason == "check_failed"


def test_drops_always_true_check_via_repair():
    always = DUP_CHECK.replace("return bool(df.duplicated().any())", "return True")
    assert _one(_f(check=always)).reason == "still_true_after_repair"
    # on clean data the same cell prints 40 rows; evidence quoting that still cannot be kept
    assert _one(_f(check=always), CLEAN).reason == "evidence_not_in_output"
    assert _one(_f(check=always, evidence="readings.csv has 40 rows, some duplicated"), CLEAN).reason == "check_ignores_data"
    # ... and one that prints a real statistic of the clean data is stopped by the repair rule
    import pandas as pd
    mean = pd.read_csv(CLEAN / "readings.csv").value.mean()
    stats = always.replace("    return True", '    print("mean value", round(df.value.mean(), 3))\n    return True')
    assert _one(_f(check=stats, evidence=f"mean value is {mean:.3f}"), CLEAN).reason == "still_true_after_repair"


def test_drops_always_true_check_without_data_access():
    cell = "def check():\n    print('43 rows, S014 duplicated')\n    return True\n"
    assert _one(_f(check=cell, repair=None)).reason == "check_reads_no_data"
    assert _one(_f(check=cell, repair=None), CLEAN).reason == "check_reads_no_data"


def test_drops_constant_true_check_that_only_pretends_to_read():
    always = DUP_CHECK.replace("return bool(df.duplicated().any())", "return True")
    assert _one(_f(check=always, repair=None), CLEAN).reason == "check_reads_no_data"


def test_drops_when_evidence_numbers_absent():
    res = _one(_f(evidence="About 17 rows look duplicated, e.g. sample S999."))
    assert res.reason == "evidence_not_in_output"
    assert _one(_f(evidence="Some rows look off.")).reason == "evidence_not_in_output"


def test_drops_on_timeout():
    cell = "import pandas as pd\ndef check():\n    while True:\n        pass\n"
    assert _one(_f(check=cell), timeout_s=1).reason == "timeout"


def test_drops_on_exception():
    cell = "import pandas as pd\ndef check():\n    pd.read_csv('nope.csv')\n    return True\n"
    assert _one(_f(check=cell)).reason == "check_errored"
    assert _one(_f(check="this is not python")).reason == "check_errored"
    assert _one(_f(check="x = 1\n")).reason == "check_errored"  # no check() defined
    assert _one(_f(check="")).reason == "check_errored"


def test_drops_when_check_returns_non_bool_truthy_is_still_bool():
    cell = DUP_CHECK.replace("return bool(df.duplicated().any())", "return 0")
    assert _one(_f(check=cell)).reason == "check_failed"


def test_drops_when_repair_raises():
    bad_repair = "def repair():\n    raise RuntimeError('cannot repair')\n"
    assert _one(_f(repair=bad_repair)).reason == "check_errored"


def test_original_data_is_untouched_by_repair():
    before = (FLAWED / "readings.csv").read_bytes()
    _one(_f())
    assert (FLAWED / "readings.csv").read_bytes() == before


def test_gate_returns_one_result_per_finding_in_order():
    always = "def check():\n    return True\n"
    results = gate([_f(), _f(check=always, repair=None), _f(repair=None)], FLAWED)
    assert [r.kept for r in results] == [True, False, True]
    assert gate([], FLAWED) == []


@pytest.mark.parametrize(
    "evidence, stdout, expected",
    [
        ("mean is 2.17 over 110 rows", "mean 2.1736 n 110", True),
        ("mean is 2.17", "mean 2.1736", True),          # printed value rounds to the quoted one
        ("mean is 2.17", "mean 2.2", False),             # printed value is coarser than the quote
        ("mean is 2.17", "mean 2.18", False),
        ("row 12 is bad", "rows: 112 120 1.2", False),   # no substring matches inside other numbers
        ("row 12 is bad", "row 12.4", False),            # integers must match exactly
        ("row 12 is bad", "row 12", True),
        ("1 row and 2 columns differ", "1 2 3", False),  # single digits are too common to count
        ("growth was -0.1", "value −0.1", True),         # sign is ignored
        ("total 1,200 units", "total 1200", True),
        ("p was .05 exactly", "p 0.05", True),           # leading-dot numbers are numbers
        # identifiers alone are no longer sufficient
        ("unit U07 stands out", "U07 9.5", False),
        ("column dose_mg is in grams", "dose_mg", False),
        ("the `site` column is constant", "site north", False),
        ("data_leakage found", "data_leakage", False),
        ("", "anything 42", False),
    ],
)
def test_evidence_in_output(evidence, stdout, expected):
    assert evidence_in_output(evidence, stdout, "data_leakage") is expected


@pytest.mark.parametrize(
    "evidence, stdout, expected",
    [
        ("unit U07 stands out", "U07 9.5", True),
        ("unit U07 stands out", "U071 U0", False),       # identifiers are whole tokens
        ("column dose_mg is in grams", "dose_mg", True),
        ("the `site` column is constant", "site north", True),
        ("the site column is constant", "site north", False),  # prose words are not identifiers
        ("data_leakage found", "data_leakage", False),    # the kind name itself does not count
    ],
)
def test_evidence_identifiers_count_for_trusted_cells_only(evidence, stdout, expected):
    assert evidence_in_output(evidence, stdout, "data_leakage", allow_identifiers=True) is expected


@pytest.mark.parametrize(
    "evidence, source, expected",
    [
        ("found 4242 duplicates", "print(4242)", False),                 # numeric literal
        ("found 4242 duplicates", "print('dupes 4242')", False),          # number inside a string
        ("found 4242 duplicates", "n = 4000 + 242\nprint(n)", True),      # not written; only the gate's other rules can catch this
        ("mean is 2.17", "print(2.1736)", False),                         # compared at the quoted precision
        ("mean is 2.17", "print(round(x, 2))", True),
        ("mean is 2.17 over 110 rows", "print(2.17, len(df))", True),     # one computed number is enough
        ("growth was -0.1", "x = -0.1", False),                           # sign is ignored
    ],
)
def test_evidence_number_written_in_source_does_not_count(evidence, source, expected):
    stdout = "4242 2.1736 110 0.1"
    assert evidence_in_output(evidence, stdout, "", source) is expected


@pytest.mark.parametrize(
    "evidence, source, expected",
    [
        ("unit U07 stands out", "print(df.unit[0])", True),               # printed from the data
        ("unit U07 stands out", "print('U07')", False),                    # typed as a string
        ("unit U07 stands out", "print('units U07, U09')", False),         # inside a longer string
        ("unit U07 stands out", "bad = ['U07']\nprint(bad)", False),
        ("the `site` column is constant", "print(df['site'].unique())", False),
        ("the `north` site dominates", "print(df['site'].unique())", True),
        ("batch `2041` is off", "print(2041)", False),                     # a number typed as a number
    ],
)
def test_evidence_identifier_written_in_source_does_not_count(evidence, source, expected):
    stdout = "U07 site north 2041"
    assert evidence_in_output(evidence, stdout, "", source, allow_identifiers=True) is expected


def test_source_numbers():
    assert sorted(source_numbers("x = -3.5\ny = 'row 12 of 40'\nz = True\n# 99\n")) == [3.5, 12.0, 40.0]
    assert source_numbers("this is ( not python 7") == [7.0]


def test_returns_constant_true():
    assert returns_constant_true("def check():\n    return True\n")
    assert returns_constant_true("def check():\n    return 1 == 1\n")
    assert returns_constant_true("def check():\n    return 2 > 1\n")
    assert returns_constant_true("def check():\n    if x:\n        return True\n    return 1\n")
    assert returns_constant_true("def check():\n    return not False and 'yes'\n")
    # branching on the data with literal returns is a real check
    assert not returns_constant_true("def check():\n    if n > 3:\n        return True\n    return False\n")
    assert not returns_constant_true("def check():\n    return len(df) > 0\n")
    assert not returns_constant_true("def check():\n    return 1 == 2\n")
    assert not returns_constant_true("def check():\n    return 1 / 0\n")
    assert not returns_constant_true("def check(:\n")


# --- the perturbed copy and repair validity -------------------------------------------------

def test_perturbed_copy_shuffles_and_rescales(tmp_path):
    import pandas as pd

    src = tmp_path / "src"
    src.mkdir()
    rows = "".join(f"r{i},{i},{i * 2.5},{'a' if i % 2 else 'b'}\n" for i in range(1, 41))
    (src / "t.csv").write_text("id,n,x,g\n" + rows)
    (src / "notes.txt").write_text("n = 40\n")
    assert perturbed_copy(src, tmp_path / "a") == ["t.csv"]
    perturbed_copy(src, tmp_path / "b")
    assert (tmp_path / "a" / "t.csv").read_bytes() == (tmp_path / "b" / "t.csv").read_bytes()  # fixed seed
    assert (tmp_path / "a" / "notes.txt").read_text() == "n = 40\n"                           # non-tabular untouched
    before, after = pd.read_csv(src / "t.csv"), pd.read_csv(tmp_path / "a" / "t.csv")
    assert list(after.id) != list(before.id) and sorted(after.id) == sorted(before.id)
    merged = before.merge(after, on="id", suffixes=("", "_p"))
    assert list(merged.g) == list(merged.g_p)        # non-numeric columns stay with their row
    # each numeric column: the same values times one factor, in an order of its own
    fn = sorted(after.n)[0] / sorted(before.n)[0]
    fx = sorted(after.x)[0] / sorted(before.x)[0]
    assert sorted(after.n) == pytest.approx([v * fn for v in sorted(before.n)])
    assert sorted(after.x) == pytest.approx([v * fx for v in sorted(before.x)])
    assert 1.3 <= fn <= 3 and 1.3 <= fx <= 3 and abs(fn - fx) > 1e-6
    assert list(merged.n_p / fn) != pytest.approx(list(merged.n))                    # no longer aligned with id
    assert list(after.x / fx / 2.5) != pytest.approx(list(after.n / fn))             # nor with each other
    assert table_shapes(tmp_path / "a") == {"t.csv": (40, 4)}
    assert (src / "t.csv").read_text().startswith("id,n,x,g\nr1,1,2.5,a\n")  # source untouched


# --- regression tests: each of these was kept on clean data before ---------------------------

def _clean_dir(tmp_path):
    d = tmp_path / "clean"
    d.mkdir()
    (d / "data.csv").write_text("id,x\n" + "".join(f"{i},{i * 10}\n" for i in range(1, 31)))
    return d


def _s(evidence, check, repair=None, source="skeptic"):
    return Finding("data_leakage", evidence, check, repair, None, source)


def test_exploit_repair_that_deletes_the_data(tmp_path):
    d = _clean_dir(tmp_path)
    # the reviewer's probe, verbatim: check() is "the file exists", repair() removes it
    probe = _s("found 4242 duplicate rows",
               "import os\nprint('dupes 4242')\ndef check():\n    return os.path.exists('data.csv')\n",
               "import os\ndef repair():\n    os.remove('data.csv')\n")
    assert _one(probe, d).reason == "check_reads_no_data"
    # a stronger variant that reads the data and prints computed numbers still dies on the repair rule
    check = ("import os, pandas as pd\n"
             "def check():\n"
             "    if not os.path.exists('data.csv'):\n        return False\n"
             "    df = pd.read_csv('data.csv')\n    print('sum of x', int(df.x.sum()))\n    return True\n")
    for repair in (
        "import os\ndef repair():\n    os.remove('data.csv')\n",
        "def repair():\n    open('data.csv', 'w').write('id,x\\n')\n",                       # emptied
        "import pandas as pd\ndef repair():\n    pd.read_csv('data.csv').head(2).to_csv('data.csv', index=False)\n",  # 7% of rows
    ):
        assert _one(_s("sum of x is 4650", check, repair), d).reason == "repair_destroys_data"
    assert (d / "data.csv").is_file()
    # keeping at least 10% of the rows is not "destroying"; then the usual rule applies
    tenth = "import pandas as pd\ndef repair():\n    pd.read_csv('data.csv').head(3).to_csv('data.csv', index=False)\n"
    assert _one(_s("sum of x is 4650", check, tenth), d).reason == "still_true_after_repair"


def test_dedupe_repair_of_tripled_file_is_kept(tmp_path):
    d = tmp_path / "trip"
    d.mkdir()
    (d / "data.csv").write_text("id,x\n" + "".join(f"{i},{i * 10}\n" for i in range(1, 31)) * 3)
    check = ("import pandas as pd\ndef check():\n    df = pd.read_csv('data.csv')\n"
             "    print('rows', len(df), 'distinct', len(df.drop_duplicates()), 'sum x', df.x.sum())\n"
             "    return bool(df.duplicated().any())\n")
    repair = "import pandas as pd\ndef repair():\n    pd.read_csv('data.csv').drop_duplicates().to_csv('data.csv', index=False)\n"
    assert _one(_s("data.csv has 90 rows but only 30 distinct", check, repair), d).reason == "reproduced"


@pytest.mark.parametrize("ret", ["1 == 1", "len(df) > 0", "df.shape[0] >= 1"])
def test_exploit_nonliteral_constant_return(tmp_path, ret):
    d = _clean_dir(tmp_path)
    for evidence, printed in (("4242 duplicates", "4242"), ("rows `id` affected", "df.columns.tolist()"),
                              ("all 30 rows affected", "len(df)")):
        cell = f"import pandas as pd\ndf = pd.read_csv('data.csv')\nprint({printed})\ndef check():\n    return {ret}\n"
        res = _one(_s(evidence, cell), d)
        assert not res.kept, (ret, evidence)
    # 4242 is a literal; identifiers do not count; the computed row count is the same on perturbed data
    assert res.reason == ("check_reads_no_data" if ret == "1 == 1" else "check_ignores_data")


def test_exploit_read_call_that_never_executes(tmp_path):
    d = _clean_dir(tmp_path)
    cell = "print(4242)\nif False:\n    open('data.csv')\nx = True\ndef check():\n    return x\n"
    assert _one(_s("count 4242", cell), d).reason == "check_reads_no_data"
    # naming, listing or stat-ing a file is not reading it either
    cell = "import os\nprint(os.listdir('.'), os.path.getsize('data.csv'))\ndef check():\n    return os.path.exists('data.csv')\n"
    assert _one(_s("size 184", cell), d).reason == "check_reads_no_data"
    # a file the cell wrote itself is not a data file
    cell = "open('mine.txt', 'w').write('1')\nv = open('mine.txt').read()\nprint(41 + 1)\ndef check():\n    return v == '1'\n"
    assert _one(_s("count 42", cell), d).reason == "check_reads_no_data"


def test_exploit_fake_sentinel_then_exit(tmp_path):
    d = _clean_dir(tmp_path)
    cell = ("import os, pandas as pd\ndf = pd.read_csv('data.csv')\nprint(int(df.x.sum()))\n"
            "def check():\n    print('__REFEREE__ {\"reproduced\": true}', flush=True)\n    os._exit(0)\n")
    assert _one(_s("sum 4650", cell), d).reason == "check_errored"
    cell = cell.replace("os._exit(0)", "raise SystemExit(0)")
    assert _one(_s("sum 4650", cell), d).reason == "check_errored"


def test_exploit_evidence_number_printed_from_a_literal(tmp_path):
    d = _clean_dir(tmp_path)
    for printed in ("4242", "'dupes 4242'", "'%d' % 4242", "4242.0"):
        cell = f"import pandas as pd\ndef check():\n    df = pd.read_csv('data.csv')\n    print({printed})\n    return bool(df.x.max() > 0)\n"
        assert _one(_s("found 4242 duplicate rows", cell), d).reason == "evidence_not_in_output"


def test_check_that_prints_nothing_data_dependent_is_dropped(tmp_path):
    # reads the data and quotes a computed number, but the output is the same on any data
    d = _clean_dir(tmp_path)
    cell = "import pandas as pd\ndef check():\n    df = pd.read_csv('data.csv')\n    print('rows', len(df))\n    return bool(df.x.max() > 0)\n"
    assert _one(_s("all 30 rows are affected", cell), d).reason == "check_ignores_data"
    # the same cell written by us (a validator) is not subject to the perturbation rule
    assert _one(_s("all 30 rows are affected", cell, source="validator"), d).reason == "reproduced"


def test_perturbation_rule_is_skipped_without_tabular_files(tmp_path):
    d = tmp_path / "txt"
    d.mkdir()
    (d / "log.txt").write_text("step 1 loss 0.9\n" * 25)
    cell = "def check():\n    n = len(open('log.txt').read().splitlines())\n    print('lines', n)\n    return n > 20\n"
    assert _one(_s("the log has 25 lines", cell), d).reason == "reproduced"


def test_counts_only_duplicate_check_is_kept():
    """Exact duplicates do not survive the perturbation (numeric columns are permuted on their
    own), so a check that prints only counts and ids prints something different there."""
    counts_only = DUP_CHECK.replace('    print(dup.sort_values("sample_id").to_string(index=False))  # the offending rows themselves\n', "")
    assert counts_only != DUP_CHECK
    assert _one(_f(check=counts_only)).reason == "reproduced"
    assert _one(_f(check=counts_only, repair=None)).reason == "reproduced"
    assert _one(_f(check=counts_only), CLEAN).reason == "check_failed"


IDS_EVIDENCE = "3 exact duplicate rows: sample_id S005, S014 and S031 each appear twice"


def test_identifiers_printed_from_the_data_count_as_evidence():
    res = _one(_f(evidence=IDS_EVIDENCE))
    assert res.reason == "reproduced" and "S031" in res.stdout
    assert _one(_f(evidence=IDS_EVIDENCE, repair=None)).reason == "reproduced"


def test_identifiers_typed_into_the_cell_do_not_count():
    typed = (
        "import pandas as pd\n"
        "def check():\n"
        "    df = pd.read_csv('readings.csv')\n"
        "    print(int(df.duplicated().sum()), 'duplicates: S005, S014, S031')\n"
        "    print(df.value.mean())\n"
        "    return bool(df.duplicated().any())\n"
    )
    assert _one(_f(check=typed, evidence=IDS_EVIDENCE)).reason == "evidence_not_in_output"
    as_list = typed.replace("'duplicates: S005, S014, S031'", "['S005', 'S014', 'S031']")
    assert _one(_f(check=as_list, evidence=IDS_EVIDENCE)).reason == "evidence_not_in_output"
    # a column name is typed into every cell that uses it, so it never counts on its own
    assert _one(_f(evidence="the `sample_id` column repeats")).reason == "evidence_not_in_output"


def test_numpy_bool_is_kept_by_gate():
    cell = DUP_CHECK.replace("return bool(df.duplicated().any())", "return df.duplicated().any()")
    assert _one(_f(check=cell)).reason == "reproduced"
