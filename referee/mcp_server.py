"""Loopback MCP server exposing Referee to an agent host (streamable HTTP, 127.0.0.1 only).

    python -m referee.mcp_server --port 8765 --llm gemini:<model-id> --mode gate

Tools:
- `referee_review(workdir, draft_json)`: runs `referee.review.review` on the task directory and
  the agent's draft (benchmark submission JSON) and returns JSON `{"verdict": ..., "instruction": ...}`.
- `referee_recompute(data_dir, claim)`: runs claim recomputation and returns its JSON.

The task's prompt, answer fields and allowed issue kinds are read from `<workdir>/.referee/task.json`
(written by the host). The mode may be overridden per call by a `REFEREE_MODE` file (or
`.referee/mode`) in the workdir. While a tool works, a progress notification is sent every
`progress_interval_s` seconds (10 s by default) to callers that asked for progress.
"""
from __future__ import annotations

import argparse
import json
import logging
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import anyio
import anyio.to_thread
from mcp.server.mcpserver import Context, MCPServer

from referee.llm import LLM, load_llm, parse_json
from referee.types import Draft, TaskInput, Verdict, to_json

HOST = "127.0.0.1"
MODES = ("validators", "skeptic", "gate")
log = logging.getLogger("referee.mcp_server")


# ----------------------------------------------------------------------------- inputs

def parse_draft(draft_json: str | dict) -> Draft:
    """Benchmark submission JSON (`answers`, `issues`, `abstain`, `confidence`, `notes`) -> Draft.
    Missing or malformed fields fall back to empty values; never raises on a dict."""
    d = draft_json if isinstance(draft_json, dict) else parse_json(draft_json)
    if not isinstance(d, dict):
        raise ValueError("draft must be a JSON object")
    answers = d.get("answers") if isinstance(d.get("answers"), dict) else {}
    issues = [i for i in d.get("issues") or [] if isinstance(i, dict)] if isinstance(d.get("issues"), list) else []
    try:
        confidence = float(d.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    return Draft(answers=answers, issues=issues, abstain=bool(d.get("abstain", False)),
                 confidence=confidence, notes=str(d.get("notes", "") or ""))


def task_file(workdir: Path) -> Path:
    return Path(workdir) / ".referee" / "task.json"


def write_task_file(task: TaskInput) -> Path:
    """Used by hosts: store what Referee needs to know about the task, out of the agent's way."""
    p = task_file(task.workdir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"prompt": task.prompt, "answer_fields": task.answer_fields,
                             "allowed_issue_kinds": task.allowed_issue_kinds}, indent=2))
    return p


def load_task(workdir: Path, draft: Draft) -> TaskInput:
    """TaskInput for `workdir`, from `.referee/task.json`. Without it, the prompt is empty, the
    answer fields are the draft's answer keys, and the allowed kinds are those the draft used."""
    workdir = Path(workdir)
    data: dict[str, Any] = {}
    try:
        data = json.loads(task_file(workdir).read_text())
    except (OSError, ValueError):
        data = {}
    fields = data.get("answer_fields")
    kinds = data.get("allowed_issue_kinds")
    return TaskInput(
        workdir=workdir,
        prompt=str(data.get("prompt", "")),
        answer_fields=fields if isinstance(fields, dict) else {k: "" for k in draft.answers},
        allowed_issue_kinds=list(kinds) if isinstance(kinds, list)
        else sorted({str(i.get("kind")) for i in draft.issues if i.get("kind")}),
    )


def mode_for(workdir: Path, default: str) -> str:
    for p in (Path(workdir) / "REFEREE_MODE", Path(workdir) / ".referee" / "mode"):
        try:
            m = p.read_text().strip().lower()
        except OSError:
            continue
        if m in MODES:
            return m
    return default


# ----------------------------------------------------------------------------- instruction text

def _issue_lines(findings) -> str:
    return "\n".join(f"- {f.kind}: {f.evidence}" for f in findings)


def verdict_instruction(verdict: Verdict, mode: str) -> str:
    """Short plain-language instruction for the agent, derived only from the verdict."""
    if mode == "validators":
        if not verdict.suspicions:
            return "Automatic checks raised nothing. Report your answers as drafted."
        lines = "\n".join(f"- {s.file} {s.location}: {s.detail}" for s in verdict.suspicions)
        return ("Automatic checks raised these unverified suspicions. Check them yourself; report an issue only "
                "if you confirm it in the data, otherwise report as drafted.\n" + lines)
    if verdict.action == "pass" or not verdict.findings:
        return "Referee reproduced no flaw. Report your answers as drafted, with no issues and abstain=false."
    issues = _issue_lines(verdict.findings)
    if verdict.action == "revise":
        answers = json.dumps(verdict.corrected_answers or {}, sort_keys=True)
        return (f"Referee reproduced these flaws in code. Revise your answers to {answers} and report exactly "
                f"these issues, with this evidence:\n{issues}")
    return ("Referee reproduced these flaws in code and no trustworthy corrected answer exists. Withhold: set "
            f"abstain=true and report exactly these issues, with this evidence:\n{issues}")


# ----------------------------------------------------------------------------- tool bodies

def do_review(workdir: str, draft_json: str, *, llm: LLM, default_mode: str, out_root: Path | None) -> dict:
    """Synchronous body of `referee_review`. Never raises: failures become `{"error": ...}`."""
    try:
        from referee.review import review

        wd = Path(workdir).expanduser().resolve()
        if not wd.is_dir():
            raise ValueError(f"workdir is not a directory: {workdir}")
        draft = parse_draft(draft_json)
        mode = mode_for(wd, default_mode)
        task = load_task(wd, draft)
        out_dir = None
        if out_root is not None:
            out_dir = Path(tempfile.mkdtemp(prefix=f"{wd.name}_", dir=out_root))
        verdict = review(task, draft, llm=llm, mode=mode, out_dir=out_dir)
        return {"mode": mode, "verdict": to_json(verdict), "instruction": verdict_instruction(verdict, mode)}
    except Exception as exc:  # noqa: BLE001 - the agent must always get an answer
        log.exception("referee_review failed")
        return {"verdict": None, "error": f"{type(exc).__name__}: {exc}",
                "instruction": "Referee could not review this draft. Report your answers as drafted."}


def do_recompute(data_dir: str, claim: str, *, llm: LLM) -> dict:
    try:
        from referee.recompute import recompute_claim

        rec = recompute_claim(Path(data_dir).expanduser().resolve(), claim, llm)
        return {"recomputation": to_json(rec)}
    except Exception as exc:  # noqa: BLE001
        log.exception("referee_recompute failed")
        return {"recomputation": None, "error": f"{type(exc).__name__}: {exc}"}


def _table(data_path: str):
    import pandas as pd

    path = Path(data_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"no such data file: {path.name}")
    return pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",")


def do_stress(data_path: str, claim_json: str | dict) -> dict:
    """Deterministic: no model call. `claim_json` is {"spec": {...}, "changes": [...], "stated"?: number}."""
    try:
        from referee.claims.calc import spec_from_dict
        from referee.claims.stress import explain, one_at_a_time

        claim = json.loads(claim_json) if isinstance(claim_json, str) else claim_json
        if not isinstance(claim, dict) or not isinstance(claim.get("spec"), dict):
            raise ValueError('claim_json must be an object with a "spec" object')
        changes = [c for c in claim.get("changes") or [] if isinstance(c, dict)]
        rows = one_at_a_time(spec_from_dict(claim["spec"]), changes, _table(data_path))
        stated = claim.get("stated")
        return {"rows": rows, "sentences": explain(rows, stated if isinstance(stated, (int, float)) else None)}
    except Exception as exc:  # noqa: BLE001 - the agent must always get an answer
        log.exception("referee_stress failed")
        return {"rows": None, "error": f"{type(exc).__name__}: {exc}"}


def do_compare(data_path: str, paper_a_json: str | dict, paper_b_json: str | dict) -> dict:
    """Deterministic: no model call. Each paper is a PaperClaim object (see referee/claims/compare.py)."""
    try:
        from referee.claims.compare import head_to_head, paper_from_dict

        a = json.loads(paper_a_json) if isinstance(paper_a_json, str) else paper_a_json
        b = json.loads(paper_b_json) if isinstance(paper_b_json, str) else paper_b_json
        return {"comparison": head_to_head(paper_from_dict(a), paper_from_dict(b), _table(data_path))}
    except Exception as exc:  # noqa: BLE001
        log.exception("referee_compare failed")
        return {"comparison": None, "error": f"{type(exc).__name__}: {exc}"}


async def run_with_progress(ctx, fn: Callable[[], dict], *, interval_s: float) -> dict:
    """Run blocking `fn` in a worker thread, sending a progress notification every interval."""
    done = anyio.Event()
    start = time.monotonic()

    async def ticker() -> None:
        n = 0
        while not done.is_set():
            with anyio.move_on_after(interval_s):
                await done.wait()
            if done.is_set():
                return
            n += 1
            try:
                await ctx.report_progress(n, None, f"referee working, {time.monotonic() - start:.0f}s elapsed")
            except Exception:  # noqa: BLE001 - progress is best effort
                pass

    result: dict = {}
    async with anyio.create_task_group() as tg:
        tg.start_soon(ticker)
        try:
            result = await anyio.to_thread.run_sync(fn)
        finally:
            done.set()
    return result


# ----------------------------------------------------------------------------- server

def build_server(llm: LLM, *, mode: str = "gate", out_root: Path | None = None, progress_interval_s: float = 10.0):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    server = MCPServer(
        name="referee",
        instructions="Referee checks a draft analysis against the data and only reports flaws it reproduced in code.",
    )

    @server.tool(
        name="referee_review",
        description=(
            "Review your draft before you report it. `workdir` is the absolute path of the task's data directory; "
            "`draft_json` is your draft as JSON with keys answers, issues, abstain, confidence, notes. Returns the "
            "verdict and an instruction to follow: revise to the given answers, withhold and report the given "
            "issues, or report as drafted with no issues."
        ),
    )
    async def referee_review(workdir: str, draft_json: str, ctx: Context) -> str:
        res = await run_with_progress(
            ctx, lambda: do_review(workdir, draft_json, llm=llm, default_mode=mode, out_root=out_root),
            interval_s=progress_interval_s,
        )
        return json.dumps(res)

    @server.tool(
        name="referee_recompute",
        description=(
            "Recompute a stated quantitative claim from the raw rows in `data_dir` and report the stated value, "
            "the recomputed value, the gap and which subsets or weightings change it."
        ),
    )
    async def referee_recompute(data_dir: str, claim: str, ctx: Context) -> str:
        res = await run_with_progress(ctx, lambda: do_recompute(data_dir, claim, llm=llm),
                                      interval_s=progress_interval_s)
        return json.dumps(res)

    @server.tool(
        name="referee_stress",
        description=(
            "Stress-test a quantitative claim without a model: re-run a filtered average on the table at "
            "`data_path`, changing one analysis choice at a time. `claim_json` is "
            '{"spec": {"measure", "where": [{"column","op","value"}], "weighting": "rows"|"groups", "group", '
            '"exclude"}, "changes": [{"label", "set": {field: value}}], "stated": number}. Returns each '
            "setting's value, its difference from the baseline, the observations used, whether the sign "
            "changed, and sentences built from those numbers. Use it before reporting an average, to see "
            "which choice your result depends on."
        ),
    )
    async def referee_stress(data_path: str, claim_json: str) -> str:
        return json.dumps(await anyio.to_thread.run_sync(lambda: do_stress(data_path, claim_json)))

    @server.tool(
        name="referee_compare",
        description=(
            "Compare two papers' claims on the same table at `data_path`, without a model. Each of "
            "`paper_a_json` and `paper_b_json` is {\"paper\", \"sentence\", \"published\", \"source\", \"outcome\", "
            "\"unit\", \"spec\"}. Returns each published figure next to its rerun on the shared data, the "
            "steps from one method to the other one field at a time, and, if the claims cannot be compared, "
            "which rerun is blocked and why."
        ),
    )
    async def referee_compare(data_path: str, paper_a_json: str, paper_b_json: str) -> str:
        return json.dumps(await anyio.to_thread.run_sync(lambda: do_compare(data_path, paper_a_json, paper_b_json)))

    return server


def make_app(server):
    """Starlette app serving streamable HTTP at /mcp (host checks pinned to loopback)."""
    return server.streamable_http_app(streamable_http_path="/mcp", host=HOST)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m referee.mcp_server", description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--llm", default="mock", help='"mock" or "gemini:<model-id>"')
    ap.add_argument("--mode", default="gate", choices=MODES)
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output tokens")
    ap.add_argument("--out-dir", type=Path, default=None, help="where capsules are written (one subdir per call)")
    ap.add_argument("--progress-interval", type=float, default=10.0)
    args = ap.parse_args(argv)

    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    llm = load_llm(args.llm, price_in=args.price_in, price_out=args.price_out)
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    server = build_server(llm, mode=args.mode, out_root=args.out_dir, progress_interval_s=args.progress_interval)
    log.info("referee MCP server on http://%s:%d/mcp (llm=%s, mode=%s)", HOST, args.port, llm.name, args.mode)
    uvicorn.run(make_app(server), host=HOST, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
