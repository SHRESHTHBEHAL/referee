"""Per-run OpenScience configuration (pinned to @synsci/openscience 2.0.154).

`prepare_run_dir` writes a self-contained directory for one `openscience run`:

    <run>/cfg/openscience.json       OPENSCIENCE_CONFIG_DIR (global, non-project config)
    <run>/cfg/referee-gate.ts        the finish gate, listed under "plugin" (in-loop style only)
    <run>/data, <run>/xdg/...        OPENSCIENCE_DATA_DIR and XDG dirs, so nothing touches ~/.openscience

Facts read from the 2.0.154 source (not observed in a live model run): config files in
OPENSCIENCE_CONFIG_DIR are loaded as user (execution) config; plugins listed there are not project
plugins and so are not refused while the sandbox is on; `harness.<unit>: false` turns a built-in
unit off; a remote MCP entry accepts plain HTTP on loopback; MCP tools are exposed to the model as
`<server>_<tool>`, so the review tool is `referee_referee_review` with the server named `referee`.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

OPENSCIENCE_VERSION = "2.0.154"
MCP_SERVER_NAME = "referee"
REVIEW_TOOL = "referee_review"  # MCP tool name; the model sees f"{MCP_SERVER_NAME}_{REVIEW_TOOL}"
MCP_TIMEOUT_MS = 600_000
PLUGIN_SOURCE = Path(__file__).resolve().parent / "plugin" / "referee-gate.ts"
# Built-in harness units that add their own turns or injections. All off on every rung, so the
# baseline is plain OpenScience and the finish gate does not compete for the 4 injections a turn.
HARNESS_OFF = ("redirect", "deliverables", "acceptance", "unattended", "review", "budget")


def provider_of(model: str) -> str:
    if "/" not in model:
        raise ValueError(f"model must be provider/model-id, got {model!r}")
    return model.split("/", 1)[0]


def build_config(model: str, *, mcp_port: int | None = None, plugin_path: Path | None = None) -> dict:
    """The openscience.json for one run. `mcp_port`/`plugin_path` only for the in-loop style."""
    cfg: dict = {
        "model": model,
        "small_model": model,
        "enabled_providers": [provider_of(model)],
        "autoupdate": False,
        "harness": {unit: False for unit in HARNESS_OFF},
        "sandbox": {"enabled": True, "network": "deny"},
    }
    if mcp_port is not None:
        cfg["mcp"] = {
            MCP_SERVER_NAME: {
                "type": "remote",
                "url": f"http://127.0.0.1:{int(mcp_port)}/mcp",
                "oauth": False,
                "timeout": MCP_TIMEOUT_MS,
            }
        }
        cfg["permission"] = {"mcp": "allow"}
    if plugin_path is not None:
        cfg["plugin"] = [Path(plugin_path).resolve().as_uri()]
    return cfg


def env_vars(run_dir: Path) -> dict[str, str]:
    """OpenScience environment for a run directory (no secrets; the host adds the provider key)."""
    run_dir = Path(run_dir)
    return {
        "OPENSCIENCE_CONFIG_DIR": str(run_dir / "cfg"),
        "OPENSCIENCE_DATA_DIR": str(run_dir / "data"),
        "OPENSCIENCE_DISABLE_AUTOUPDATE": "1",
        "OPENSCIENCE_DISABLE_MODELS_FETCH": "1",
        "XDG_CONFIG_HOME": str(run_dir / "xdg" / "config"),
        "XDG_DATA_HOME": str(run_dir / "xdg" / "data"),
        "XDG_CACHE_HOME": str(run_dir / "xdg" / "cache"),
        "XDG_STATE_HOME": str(run_dir / "xdg" / "state"),
    }


def prepare_run_dir(run_dir: Path, model: str, *, mcp_port: int | None = None, gate_plugin: bool = False,
                    max_blocks: int = 3) -> Path:
    """Write the config (and the gate plugin when asked) into `run_dir`; returns the config file."""
    run_dir = Path(run_dir)
    cfg_dir = run_dir / "cfg"
    for d in (cfg_dir, run_dir / "data", *(run_dir / "xdg" / x for x in ("config", "data", "cache", "state"))):
        d.mkdir(parents=True, exist_ok=True)
    plugin_path = None
    if gate_plugin:
        # Not under <config dir>/plugin/: files there are auto-loaded, and it is also listed below.
        plugin_path = cfg_dir / "referee-gate.ts"
        text = PLUGIN_SOURCE.read_text().replace("const MAX_BLOCKS = 3", f"const MAX_BLOCKS = {int(max_blocks)}")
        plugin_path.write_text(text)
    cfg = build_config(model, mcp_port=mcp_port, plugin_path=plugin_path)
    path = cfg_dir / "openscience.json"
    path.write_text(json.dumps(cfg, indent=2) + "\n")
    return path


def find_binary(explicit: str | None = None) -> str | None:
    """The pinned local install first, then PATH."""
    if explicit:
        return explicit
    local = Path(__file__).resolve().parent / ".npm" / "node_modules" / ".bin" / "openscience"
    if local.exists():
        return str(local)
    return shutil.which("openscience")
