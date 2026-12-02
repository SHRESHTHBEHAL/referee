"""Regenerate run_inloop.ndjson: `uv run python tests/fixtures/hosts/make_stream.py`.

A constructed `openscience run --format json` stream in the shape of @synsci/openscience 2.0.154
(src/cli/run-events.ts and session/message-v2.ts, read from the package source map). The `error`
and `done` shapes were also observed from a real run that failed for want of an API key; the
other events were not observed live (no key on the build machine).
"""
import json
from pathlib import Path

from referee.types import Finding, Usage, Verdict, to_json

HERE = Path(__file__).resolve().parent
SID, CHILD = "ses_root000000000000000001", "ses_child00000000000000002"
T0 = 1796195600000


def tokens(i, o, r=0, cr=0, cw=0):
    return {"input": i, "output": o, "reasoning": r, "cache": {"read": cr, "write": cw}}


def part(kind, n, sid=SID, **kw):
    return {"id": f"prt_{n:04d}", "sessionID": sid, "messageID": f"msg_{n // 10:04d}", "type": kind, **kw}


def main():
    verdict = Verdict(
        action="withhold",
        findings=[Finding("unit_mismatch", "samples.csv: column 'mass_g' rows 5, 18, 32 are about 1000x smaller",
                          "def check():\n    return True\n", None, None, "validator")],
        dropped=[], suspicions=[], capsules=[], corrected_answers=None,
        usage=Usage(input_tokens=1200, output_tokens=300, cost_usd=0.0012, latency_s=4.2, calls=2),
    )
    review_out = json.dumps({"mode": "gate", "verdict": to_json(verdict),
                             "instruction": "Withhold: set abstain=true and report exactly these issues"})
    final = {"answers": {"mean_mass_g": 50.2}, "issues": [{"kind": "unit_mismatch", "evidence": "rows 5, 18, 32"}],
             "abstain": True, "confidence": 0.7, "notes": "withheld after review"}
    ev = [
        {"type": "user", "parts": [{"type": "text", "text": "Estimate the mean mass."}]},
        {"type": "step_start", "part": part("step-start", 1)},
        {"type": "tool_use", "part": part("tool", 2, callID="call_1", tool="bash", state={
            "status": "completed", "input": {"command": "head samples.csv"}, "output": "sample_id,mass_g\n",
            "title": "head samples.csv", "metadata": {}, "time": {"start": T0 + 10, "end": T0 + 20}})},
        {"type": "step_finish", "part": part("step-finish", 3, reason="tool-calls", cost=0.01,
                                             tokens=tokens(1000, 200, 50, 300, 0))},
        {"type": "text", "parentID": SID, "sessionID": CHILD,
         "part": part("text", 4, sid=CHILD, text="worker note, not the answer", time={"start": T0, "end": T0 + 1})},
        {"type": "text", "part": part("text", 5, text="Draft ready; asking Referee.", time={"start": T0, "end": T0 + 2})},
        {"type": "tool_use", "part": part("tool", 6, callID="call_2", tool="referee_referee_review", state={
            "status": "completed", "input": {"workdir": "/tmp/task", "draft_json": "{}"}, "output": review_out,
            "title": "referee_review", "metadata": {}, "time": {"start": T0 + 30, "end": T0 + 4000}})},
        {"type": "step_finish", "part": part("step-finish", 7, reason="tool-calls", cost=0.02,
                                             tokens=tokens(2000, 300, 0, 0, 100))},
        {"type": "reasoning", "part": part("reasoning", 8, text="thinking", time={"start": T0, "end": T0 + 3})},
        {"type": "text", "part": part("text", 9, text="Final answer:\n```json\n" + json.dumps(final) + "\n```",
                                      time={"start": T0 + 4100, "end": T0 + 4200})},
        {"type": "step_finish", "part": part("step-finish", 10, reason="stop", cost=0.005,
                                             tokens=tokens(500, 100))},
        {"type": "done", "status": "completed", "exitCode": 0, "tokens": tokens(3500, 600, 50, 300, 100),
         "cost": 0.035, "children": [{"sessionID": CHILD, "parentID": SID, "agent": "worker",
                                      "model": "google/gemini-3-flash-preview", "tokens": tokens(400, 80),
                                      "cost": 0.004}]},
    ]
    lines = []
    for i, e in enumerate(ev):
        e = {"type": e.pop("type"), "timestamp": T0 + i * 500, "sessionID": e.pop("sessionID", SID), **e}
        lines.append(json.dumps(e))
    lines.insert(5, "this line is not json")
    (HERE / "run_inloop.ndjson").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
