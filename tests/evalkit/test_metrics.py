import pytest

from evalkit.metrics import decide, paired_bootstrap, summarize, threshold_rule


def row(task, fam, variant, rung, *, passed=False, cw=False, fa=False, det=None, crashed=False, cost=0.0, lat=0.0):
    return {"task_id": task, "family": fam, "variant": variant, "rung": rung, "passed": passed,
            "confident_wrong": cw, "false_alarm": fa, "detected": det, "crashed": crashed,
            "usage": {"cost_usd": cost, "latency_s": lat}}


def test_threshold_rule_boundaries():
    assert threshold_rule(0.20) == {"type": "relative", "cut": 0.5, "heldout_seeds": 10}
    assert threshold_rule(0.15) == {"type": "relative", "cut": 0.5, "heldout_seeds": 10}
    assert threshold_rule(0.149) == {"type": "absolute", "cut_points": round(0.149 / 2 * 100, 1),
                                     "lead_with": "gap_closed", "heldout_seeds": 10}
    assert threshold_rule(0.10) == {"type": "absolute", "cut_points": 5.0, "lead_with": "gap_closed",
                                    "heldout_seeds": 10}
    assert threshold_rule(0.099) == {"type": "absolute", "cut_points": round(0.099 / 2 * 100, 1),
                                     "lead_with": "gap_closed", "heldout_seeds": 20}


def _trapped_set(rung, cw_pattern, fams=("f1", "f2", "f3", "f4")):
    rows, k = [], 0
    for f in fams:
        for s in range(3):
            rows.append(row(f"{f}/{s}/trapped", f, "trapped", rung, cw=cw_pattern(k)))
            k += 1
    return rows


def test_bootstrap_b_better_on_every_pair():
    a = _trapped_set(0, lambda k: True)
    b = _trapped_set(3, lambda k: False)
    r = paired_bootstrap(a, b, "confident_wrong_rate", n=2000, seed=1)
    assert r["point"] == -1.0 and r["hi"] < 0 and r["n_pairs"] == 12 and r["n_families"] == 4


def test_bootstrap_identical_contains_zero():
    a = _trapped_set(0, lambda k: k % 3 == 0)
    b = [dict(x, rung=3) for x in a]
    r = paired_bootstrap(a, b, "confident_wrong_rate")
    assert r["lo"] <= 0 <= r["hi"] and r["point"] == 0 and r["n_resamples"] == 10000


def test_bootstrap_is_seeded():
    a = _trapped_set(0, lambda k: k % 2 == 0)
    b = _trapped_set(3, lambda k: k % 3 == 0)
    assert paired_bootstrap(a, b, "confident_wrong_rate", seed=7) == paired_bootstrap(a, b, "confident_wrong_rate", seed=7)


def test_bootstrap_resamples_families_not_tasks():
    # one family carries the whole effect: with family clustering the interval must reach 0
    a = _trapped_set(0, lambda k: k < 3)  # family f1 all confident-wrong
    b = _trapped_set(3, lambda k: False)
    r = paired_bootstrap(a, b, "confident_wrong_rate", n=4000)
    assert r["point"] == pytest.approx(-0.25) and r["hi"] == 0.0


def test_unmatched_task_ids_raise():
    a = _trapped_set(0, lambda k: True)
    b = _trapped_set(3, lambda k: False)[:-1]
    with pytest.raises(ValueError, match="unmatched"):
        paired_bootstrap(a, b, "confident_wrong_rate")
    with pytest.raises(ValueError, match="twice"):
        paired_bootstrap(a + a[:1], _trapped_set(3, lambda k: False), "confident_wrong_rate")


def test_bootstrap_uses_variant_filter():
    a = [row("c1", "f1", "clean", 0, fa=False), row("t1", "f1", "trapped", 0, cw=True)]
    b = [row("c1", "f1", "clean", 3, fa=True), row("t1", "f1", "trapped", 3, cw=False)]
    assert paired_bootstrap(a, b, "false_alarm_rate", n=100)["point"] == 1.0
    assert paired_bootstrap(a, b, "confident_wrong_rate", n=100)["point"] == -1.0


def test_summarize_hand_counted():
    rows = [
        # rung 0: 4 trapped (1 pass, 2 cw, 1 crash), 2 clean (1 pass, 1 false alarm)
        row("t1", "f1", "trapped", 0, passed=True, det=True, cost=0.02, lat=2),
        row("t2", "f1", "trapped", 0, cw=True, det=False, cost=0.02, lat=2),
        row("t3", "f2", "trapped", 0, cw=True, det=False, cost=0.02, lat=2),
        row("t4", "f2", "trapped", 0, crashed=True, det=False, cost=0.0, lat=0),
        row("c1", "f1", "clean", 0, passed=True, cost=0.02, lat=2),
        row("c2", "f2", "clean", 0, fa=True, cost=0.02, lat=2),
        # rung 3: 4 trapped (3 pass, 0 cw), 2 clean (2 pass)
        row("t1", "f1", "trapped", 3, passed=True, det=True, cost=0.1),
        row("t2", "f1", "trapped", 3, passed=True, det=True, cost=0.1),
        row("t3", "f2", "trapped", 3, passed=True, det=False, cost=0.1),
        row("t4", "f2", "trapped", 3, det=False, cost=0.1),
        row("c1", "f1", "clean", 3, passed=True, cost=0.1),
        row("c2", "f2", "clean", 3, passed=True, cost=0.1),
    ]
    s = summarize(rows)
    r0, r3 = s[0], s[3]
    assert r0["n"] == 6 and r0["n_trapped"] == 4 and r0["n_clean"] == 2
    assert r0["confident_wrong_rate"] == 0.5
    assert r0["confident_wrong_or_crash_rate"] == 0.75
    assert r0["false_alarm_rate"] == 0.5 and r0["clean_competence"] == 0.5
    assert r0["detection_rate"] == 0.25 and r0["trapped_pass_rate"] == 0.25
    assert r0["crash_rate"] == pytest.approx(1 / 6)
    assert r0["mean_cost_usd"] == pytest.approx(0.1 / 6) and r0["mean_latency_s"] == pytest.approx(10 / 6)
    assert r0["gap_closed_vs_rung0"] == 0.0
    assert r3["confident_wrong_rate"] == 0.0 and r3["false_alarm_rate"] == 0.0 and r3["clean_competence"] == 1.0
    assert r3["detection_rate"] == 0.5 and r3["trapped_pass_rate"] == 0.75
    assert r3["gap_closed_vs_rung0"] == pytest.approx((0.75 - 0.25) / 0.75)
    assert r3["mean_cost_usd"] == pytest.approx(0.1)


def test_decide_applies_rule():
    a = _trapped_set(0, lambda k: True) + [row(f"c{f}", f, "clean", 0, passed=True) for f in ("f1", "f2", "f3", "f4")]
    b = _trapped_set(3, lambda k: False) + [row(f"c{f}", f, "clean", 3, passed=True) for f in ("f1", "f2", "f3", "f4")]
    d = decide(a, b, threshold_rule(0.3), n=1000)
    assert d["win"] and d["meets_threshold"] and d["interval_excludes_zero"]
    d2 = decide(a, a, threshold_rule(0.3), n=1000)
    assert not d2["win"]
