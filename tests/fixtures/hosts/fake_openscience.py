"""Stand-in for the `openscience` binary in host tests (no model, no network beyond loopback).

Settings come from the JSON file named by $FAKE_OS_SETTINGS (set by the test's wrapper script, since
the host passes only an allow-list of environment variables). It records its invocation to
settings["record"] (argv, cwd, config, which env names are set and whether the provider key equals the
test value), then prints an NDJSON stream in the 2.0.154 shape. When the run config has the `referee`
MCP entry, it calls the review tool over loopback MCP like the agent would and emits the tool's real
output as a `tool_use` event. It answers with settings["submission"] (first run) or
settings["revision"] (a run resumed with --session, or after an in-loop review).
"""
import json
import os
import sys
import time
from pathlib import Path

argv = sys.argv[1:]
cfg_path = Path(os.environ["OPENSCIENCE_CONFIG_DIR"]) / "openscience.json"
cfg = json.loads(cfg_path.read_text())
resumed = "--session" in argv
SID = argv[argv.index("--session") + 1] if resumed else "ses_fake0000000000000000001"

settings = json.loads(Path(os.environ["FAKE_OS_SETTINGS"]).read_text())
record_path = Path(settings["record"])
records = json.loads(record_path.read_text()) if record_path.exists() else []
records.append({
    "argv": argv, "cwd": os.getcwd(), "config": cfg,
    "env_names": sorted(os.environ),
    "key_is_test_value": os.environ.get("GEMINI_API_KEY") == "test-key-not-real",
    "plugin_exists": [Path(p.removeprefix("file://")).exists() for p in cfg.get("plugin", [])],
})
record_path.write_text(json.dumps(records))

t = int(time.time() * 1000)
events = []


def emit(**e):
    e.setdefault("sessionID", SID)
    events.append({"timestamp": t + len(events), **e})


def tokens(i, o):
    return {"input": i, "output": o, "reasoning": 0, "cache": {"read": 0, "write": 0}}


emit(type="user", parts=[{"type": "text", "text": argv[-1][:50]}])
sub = settings["revision"] if resumed else settings["submission"]

if "referee" in cfg.get("mcp", {}):
    import anyio
    from mcp.client import Client

    async def call():
        async with Client(cfg["mcp"]["referee"]["url"]) as client:
            res = await client.call_tool("referee_review", {"workdir": os.getcwd(), "draft_json": json.dumps(sub)})
            return res.content[0].text

    out = anyio.run(call)
    emit(type="tool_use", part={"id": "prt_1", "sessionID": SID, "messageID": "msg_1", "type": "tool",
                                "callID": "c1", "tool": "referee_referee_review",
                                "state": {"status": "completed", "input": {}, "output": out, "title": "review",
                                          "metadata": {}, "time": {"start": t, "end": t + 1}}})
    if settings.get("revision"):
        sub = settings["revision"]

if settings.get("garbage"):
    emit(type="text", part={"id": "prt_2", "sessionID": SID, "messageID": "msg_2", "type": "text",
                            "text": "I could not finish.", "time": {"start": t, "end": t + 1}})
else:
    emit(type="text", part={"id": "prt_2", "sessionID": SID, "messageID": "msg_2", "type": "text",
                            "text": "Done.\n" + json.dumps(sub), "time": {"start": t, "end": t + 1}})
emit(type="step_finish", part={"id": "prt_3", "sessionID": SID, "messageID": "msg_2", "type": "step-finish",
                               "reason": "stop", "cost": 0.01, "tokens": tokens(100, 20)})
emit(type="done", status="completed", exitCode=0, tokens=tokens(100, 20), cost=0.01, children=[])
sys.stdout.write("\n".join(json.dumps(e) for e in events) + "\n")
