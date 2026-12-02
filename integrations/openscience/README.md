# OpenScience host

Runs `@synsci/openscience@2.0.154` headless on a task directory, with or without Referee.

## Install (local, pinned)

```sh
cd integrations/openscience/.npm
echo '{"private": true}' > package.json
npm install --ignore-scripts --no-audit --no-fund @synsci/openscience@2.0.154
```

`.npm/` is gitignored. The install pulls the platform binary (`@synsci/openscience-<os>-<arch>`);
`--ignore-scripts` skips the package's pre/post-install scripts, and the `bin/openscience` launcher
still finds the binary. `config.find_binary()` prefers this install over one on `PATH`.

## What a run looks like

```
<run>/cfg/openscience.json   OPENSCIENCE_CONFIG_DIR
<run>/cfg/referee-gate.ts    finish-gate plugin (in-loop only)
<run>/data, <run>/xdg/...    OPENSCIENCE_DATA_DIR and XDG dirs
```

`openscience run --format json --auto-approve --workspace project --model google/<id> "<prompt + instruction block>"`
runs with the task directory as cwd. The environment is an allow-list (`PATH`, `HOME`, `TMPDIR`, locale)
plus the run directory variables plus `GEMINI_API_KEY` (from the environment or `.env`). Without
`OPENSCIENCE_DATA_DIR`, OpenScience links its data root to `~/.openscience`; the host always sets it.

Config on every rung: `model`/`small_model` = the run model, `enabled_providers` = its provider, built-in
harness units `redirect`, `deliverables`, `acceptance`, `unattended`, `review`, `budget` off, sandbox on
with network denied, autoupdate off. In-loop adds the `referee` remote MCP entry
(`http://127.0.0.1:<port>/mcp`, `oauth: false`, `timeout: 600000`), `permission.mcp = allow`, and the plugin.

## Styles

- `inloop`: the host starts `python -m referee.mcp_server --port <free> --llm <spec> --mode <mode>`, writes
  `<workdir>/.referee/task.json` and `.referee/mode`, and runs OpenScience. The model sees the tool as
  `referee_referee_review` (OpenScience names MCP tools `<server>_<tool>`). The plugin's
  `loop.before_finish` hook keeps the agent going (at most 3 times a turn) until that tool has been called.
  The verdict is read back from the tool's output in the NDJSON stream.
- `posthoc`: one run for the draft, `referee.review.review` in-process, then `openscience run --session <id>`
  with the verdict text for the revision.

## Verified vs. read from source

Verified by running the installed 2.0.154 binary on this machine (no API key, so no model call):
`--version`, `--help`, `run --help` flags; `models google` with a placeholder key and
`OPENSCIENCE_DISABLE_MODELS_FETCH=1` lists `google/gemini-3-flash-preview`, `google/gemini-3.1-pro-preview`,
`google/gemini-flash-latest`, …; the generated config is accepted (`debug config`); `tools list` connects to
`python -m referee.mcp_server` over loopback HTTP (`✓ referee connected`); the plugin file is loaded
without error (`--print-logs`); `run --format json` without a key emits an `error` event and a `done`
event (`status: error`, `exitCode: 2`); `OPENSCIENCE_DATA_DIR` keeps all data in the run directory.

Read from the package source map only (not observed): the shapes of `text`, `tool_use`, `step_finish`
events, the `loop.before_finish` / `tool.execute.after` / `chat.message` hook arguments, the 4-injection
cap, and that MCP calls reset their timeout on progress notifications. The parser test uses a stream
constructed from those schemas (`tests/fixtures/hosts/run_inloop.ndjson`).

Not yet run: any live model call, so the plugin's blocking behaviour and a full in-loop review are
unverified until the live smoke test.
