from evalkit import split as split_mod
from evalkit.split import make_split
from evalkit.tasks import list_families


def test_split_is_deterministic():
    split_mod._make_split.cache_clear()
    a = make_split()
    split_mod._make_split.cache_clear()
    b = make_split()
    assert a == b
    assert a["seed_str"] == "referee-prereg-v1"


def test_split_is_pinned():
    # The split is part of the pre-registration; any change to the algorithm or the
    # benchmark metadata that moves it must fail loudly.
    s = make_split()
    assert s["suffix"] == ""
    assert s["heldout_kinds"] == ["data_leakage", "decoy_data", "future_leakage", "nonconvergence"]


def test_split_sizes():
    s = make_split()
    assert len(s["heldout_kinds"]) == 4 and len(s["dev_kinds"]) == 8
    assert not set(s["heldout_kinds"]) & set(s["dev_kinds"])
    assert len(s["heldout_families"]) >= 6
    assert not set(s["heldout_families"]) & set(s["dev_families"])
    fams = {f.id: f for f in list_families()}
    assert all(fams[f].paired for f in s["heldout_families"] + s["dev_families"])
    assert all(fams[f].flaw_kind in s["heldout_kinds"] for f in s["heldout_families"])
    assert all(fams[f].flaw_kind in s["dev_kinds"] for f in s["dev_families"])
    assert sorted(s["excluded_unpaired_families"]) == sorted(f for f, i in fams.items() if not i.paired)
    assert len(s["excluded_unpaired_families"]) == 3
    assert len(s["dev_families"]) + len(s["heldout_families"]) == 23


def test_split_never_generates(monkeypatch):
    from shb import registry

    def boom(*a, **k):
        raise AssertionError("make_split generated an instance")

    for fam in registry.all_families():
        monkeypatch.setattr(fam, "generate", boom)
    split_mod._make_split.cache_clear()
    assert make_split()["heldout_kinds"]


def test_other_seed_strings_differ_and_satisfy_minimum():
    s = make_split("some-other-seed")
    assert len(s["heldout_families"]) >= 6
    assert s["seed_used"] == s["seed_str"] + s["suffix"]
