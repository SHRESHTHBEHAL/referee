import json

import pytest

from evalkit.charts import heatmap
from evalkit.prereg import prereg_config, render_prereg
from evalkit.split import make_split

MODELS = {"host": "fallback", "model": "gemini:test-model-id", "referee_model": "gemini:test-referee-id"}
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _headroom(cw):
    return {"confident_wrong_rate": cw, "n_trapped": 20, "n_clean": 20, "false_alarm_rate": 0.05,
            "clean_competence": 0.8, "mean_cost_usd": 0.012, "seeds": [0, 1]}


def test_render_prereg_contains_everything():
    split = make_split()
    text = render_prereg(split, _headroom(0.30), MODELS, COMMIT)
    for k in split["heldout_kinds"] + split["heldout_families"] + split["excluded_unpaired_families"]:
        assert k in text
    assert "unpaired" in text and "3 unpaired families" in text
    assert "0–9" in text and "10 seeds" in text  # held-out seeds
    assert json.dumps({"cut": 0.5, "heldout_seeds": 10, "type": "relative"}, sort_keys=True) in text
    assert "at least halve" in text
    assert "10,000 resamples" in text and "resamples families" in text and "95%" in text
    assert "run **once**" in text
    assert COMMIT in text
    for v in MODELS.values():
        assert v in text
    assert "{{" not in text
    assert "30.0%" in text  # headroom number


def test_render_prereg_low_baseline_uses_absolute_rule_and_20_seeds():
    text = render_prereg(make_split(), _headroom(0.08), MODELS, COMMIT)
    assert "4.0 percentage points" in text and "0–19" in text and "20 seeds" in text


def test_render_prereg_rejects_unknown_placeholder(tmp_path):
    t = tmp_path / "T.md"
    t.write_text("{{heldout_kinds}} {{no_such_value}}")
    with pytest.raises(KeyError):
        render_prereg(make_split(), _headroom(0.2), MODELS, COMMIT, template=t)


def test_heatmap_writes_png(tmp_path):
    split = make_split()
    rows = []
    kinds = split["dev_kinds"] + split["heldout_kinds"]
    for rung in (0, 1, 2, 3):
        for i, k in enumerate(kinds):
            for s in range(2):
                rows.append({"task_id": f"{k}/{s}", "family": f"fam.{k}", "variant": "trapped", "rung": rung,
                             "flaw_kind": k, "passed": (i + s + rung) % 3 == 0,
                             "usage": {"cost_usd": 0.01 * (rung + 1)}})
    out = heatmap(rows, split, tmp_path / "charts" / "heatmap.png")
    data = out.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 10_000


def test_prereg_config_is_complete_and_matches_text():
    split = make_split()
    cfg = prereg_config(split, _headroom(0.08), MODELS, COMMIT)
    assert cfg["heldout_kinds"] == split["heldout_kinds"] and cfg["heldout_families"] == split["heldout_families"]
    assert cfg["heldout_seeds"] == list(range(20)) and cfg["rungs"] == [0, 3]
    assert (cfg["host"], cfg["model"], cfg["referee_model"]) == tuple(MODELS.values())
    assert cfg["thresholds"]["cut_points"] == 4.0 and cfg["bootstrap"]["resamples"] == 10000
    assert cfg["crash_retries"] == 2 and cfg["code_commit"] == COMMIT and cfg["output_dir"] == "runs/heldout"
    json.dumps(cfg)
    with pytest.raises(ValueError):
        prereg_config(split, _headroom(0.2), {"host": "fallback"}, COMMIT)
    with pytest.raises(ValueError):
        prereg_config(split, _headroom(0.2), MODELS, "HEAD")


def test_prereg_text_states_run_once_and_crash_rule():
    text = render_prereg(make_split(), _headroom(0.30), MODELS, COMMIT)
    assert "once, into one directory" in text and "`runs/heldout`" in text and "COMPLETE" in text
    assert "up to **2 more times** (3 attempts in all)" in text
    assert "no options" in text and "crashes counted as confident-wrong" in text
    assert "uncommitted changes" in text
