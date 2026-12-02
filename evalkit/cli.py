"""Command line for the evaluation.

    python -m evalkit.cli splits
    python -m evalkit.cli headroom --n 20 --model gemini:<id> --referee-model gemini:<id> --live
    python -m evalkit.cli ladder --split dev --rungs 0,1,2,3 --seeds 3 --model ... --live [--retry-crashes]
    python -m evalkit.cli prereg --headroom runs/headroom/headroom.json --code-commit <hash> \
        --host fallback --model gemini:<final-id> --referee-model gemini:<final-id>
    python -m evalkit.cli heldout --live
    python -m evalkit.cli report --run runs/ladder-dev

Any command that can call a real model needs ``--live`` unless every model spec is
``mock``. ``heldout`` checks the lock before anything else and takes no design
options: rungs, seeds, families, host, models and crash retries come from
``prereg/prereg.json`` in the locked commit, and the output is always
``runs/heldout`` under the repository root. Real hosts are imported lazily.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .split import make_split

ROOT = Path(__file__).resolve().parents[1]


# --- helpers ------------------------------------------------------------------
def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip() != ""]


def _prices(spec: str) -> tuple[float, float]:
    try:
        cfg = json.loads((ROOT / "config" / "models.json").read_text())
    except (OSError, ValueError):
        cfg = {}
    if cfg.get("dev", {}).get("spec") == spec:
        return float(cfg["dev"]["price_in"]), float(cfg["dev"]["price_out"])
    model = spec.split(":", 1)[-1]
    cand = cfg.get("final_candidates", {}).get(model)
    if cand:
        return float(cand["price_in"]), float(cand["price_out"])
    if spec != "mock":
        print(f"warning: no price for {spec} in config/models.json; cost will read 0", file=sys.stderr)
    return 0.0, 0.0


def _require_live(args) -> None:
    specs = [args.model, args.referee_model]
    if args.host == "openscience" or any(s != "mock" for s in specs):
        if not args.live:
            raise SystemExit("this command calls a real model: pass --live (or use --model mock --referee-model mock)")


def _make_host(args):
    _require_live(args)
    if args.host == "fallback":
        from integrations.fallback_host import FallbackHost  # lazy: written in another lane
        from referee.llm import load_llm

        pi, po = _prices(args.model)
        ri, ro = _prices(args.referee_model)
        return FallbackHost(load_llm(args.model, price_in=pi, price_out=po),
                            load_llm(args.referee_model, price_in=ri, price_out=ro))
    if args.host == "openscience":
        from integrations.openscience.host import OpenScienceHost

        # OpenScience names models "<provider>/<id>"; our specs are "gemini:<id>".
        provider, _, model_id = args.model.partition(":")
        os_model = f"{'google' if provider == 'gemini' else provider}/{model_id}" if model_id else args.model
        return OpenScienceHost(os_model, args.referee_model, args.style)
    raise SystemExit(f"unknown host {args.host}")


def _models(args) -> dict:
    d = {"host": args.host, "model": args.model, "referee_model": args.referee_model}
    if args.host == "openscience":
        d["openscience_style"] = args.style
    return d


def _run_config(models: dict, *, split: str, rungs, seeds, families, max_retries: int) -> dict:
    from . import lock

    state = lock.code_state()
    return {**models, "split": split, "rungs": [int(r) for r in rungs], "seeds": [int(s) for s in seeds],
            "families": list(families), "crash_retries": int(max_retries),
            "git_commit": state["git_commit"], "dirty": state["dirty"]}


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")


def headroom_refs(n: int) -> list:
    """``n`` (family, seed) twins from development families, round-robin, seeds from 0."""
    from .tasks import make_ref

    fams = make_split()["dev_families"]
    pairs = [(fams[i % len(fams)], i // len(fams)) for i in range(n)]
    return [make_ref(f, s, v) for v in ("clean", "trapped") for f, s in pairs]


# --- commands -----------------------------------------------------------------
def cmd_splits(args) -> int:
    s = make_split()
    print(json.dumps(s, indent=2))
    _write_json(Path(args.out), s)
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


def cmd_headroom(args) -> int:
    from .metrics import summarize, threshold_rule
    from .runner import DEFAULT_CRASH_RETRIES, read_rows, run

    host = _make_host(args)
    refs = headroom_refs(args.n)
    out = Path(args.runs) / "headroom"
    cfg = _run_config(_models(args), split="dev-headroom", rungs=[0], seeds=sorted({r.seed for r in refs}),
                      families=sorted({r.family for r in refs}), max_retries=DEFAULT_CRASH_RETRIES)
    run(0, refs, host, out, workers=args.workers, config=cfg, max_retries=DEFAULT_CRASH_RETRIES,
        retry_crashes=args.retry_crashes)
    ids = {r.task_id for r in refs}
    rows = [r for r in read_rows(out) if r["rung"] == 0 and r["task_id"] in ids]
    s = summarize(rows).get(0, {})
    s.update(seeds=sorted({r.seed for r in refs}), families=sorted({r.family for r in refs}),
             models=_models(args), threshold=threshold_rule(s["confident_wrong_rate"] or 0.0))
    _write_json(out / "headroom.json", s)
    print(json.dumps(s, indent=2, default=str))
    return 0


def cmd_ladder(args) -> int:
    from .runner import DEFAULT_CRASH_RETRIES, run
    from .tasks import make_refs

    if args.split != "dev":
        raise SystemExit("ladder runs development kinds only; the held-out split is `heldout`")
    fams = make_split()["dev_families"]
    seeds = list(range(args.seeds))
    rungs = _ints(args.rungs)
    refs = make_refs(fams, seeds)
    out = Path(args.runs) / "ladder-dev"
    cfg = _run_config(_models(args), split="dev", rungs=rungs, seeds=seeds, families=fams,
                      max_retries=DEFAULT_CRASH_RETRIES)
    host = _make_host(args)
    for rung in rungs:
        print(f"rung {rung}: {len(refs)} tasks -> {out}", file=sys.stderr)
        run(rung, refs, host, out, workers=args.workers, config=cfg, max_retries=DEFAULT_CRASH_RETRIES,
            retry_crashes=args.retry_crashes)
    return 0


# Keys of runs/heldout/run.json that must equal the locked design (and HEAD) to resume.
HELDOUT_RESUME_KEYS = ("host", "model", "referee_model", "openscience_style", "rungs", "seeds", "families",
                       "crash_retries", "locked_commit", "code_commit", "git_commit", "split")


def _heldout_design(cfg: dict) -> dict:
    """Validate the locked config against this code's split and return the run design."""
    from .prereg import HELDOUT_DIR
    from .runner import RUNG_MODES

    need = ("heldout_kinds", "heldout_families", "heldout_seeds", "rungs", "host", "model", "referee_model",
            "crash_retries", "code_commit")
    gone = [k for k in need if k not in cfg]
    if gone:
        raise SystemExit(f"locked prereg/prereg.json is missing {gone}; it cannot drive the held-out run")
    split = make_split()
    if list(cfg["heldout_kinds"]) != list(split["heldout_kinds"]) or \
            list(cfg["heldout_families"]) != list(split["heldout_families"]):
        raise SystemExit("locked held-out kinds/families differ from what this code's split produces; refusing")
    rungs = [int(r) for r in cfg["rungs"]]
    seeds = [int(s) for s in cfg["heldout_seeds"]]
    if not rungs or any(r not in RUNG_MODES for r in rungs) or not seeds:
        raise SystemExit(f"locked rungs {cfg['rungs']} / seeds {cfg['heldout_seeds']} are not usable")
    if int(cfg["crash_retries"]) < 0:
        raise SystemExit("locked crash_retries must be >= 0")
    if cfg.get("output_dir", HELDOUT_DIR) != HELDOUT_DIR:
        raise SystemExit(f"locked output_dir {cfg.get('output_dir')!r} != {HELDOUT_DIR!r}")
    models = {"host": cfg["host"], "model": cfg["model"], "referee_model": cfg["referee_model"]}
    if cfg.get("openscience_style"):
        models["openscience_style"] = cfg["openscience_style"]
    return {"models": models, "rungs": rungs, "seeds": seeds, "families": list(cfg["heldout_families"]),
            "crash_retries": int(cfg["crash_retries"]), "code_commit": cfg["code_commit"]}


def cmd_heldout(args) -> int:
    from . import lock
    from .prereg import HELDOUT_DIR
    from .runner import COMPLETE, missing, read_rows, read_run_config, run
    from .tasks import make_refs

    commit = lock.assert_heldout_allowed()  # before anything else, including building a host
    print(f"pre-registration locked at {commit}", file=sys.stderr)
    cfg = lock.locked_config()  # from the locked commit, not the working tree
    d = _heldout_design(cfg)
    state = lock.code_state()
    if state["dirty"] or not state["git_commit"]:
        raise SystemExit("held-out run refused: the working tree has uncommitted changes "
                         f"({', '.join(state['dirty_paths'][:10])}); commit or remove them first")
    changed = lock.code_changed_since(d["code_commit"])
    if changed:
        raise SystemExit(f"held-out run refused: {len(changed)} file(s) outside prereg/ differ from the "
                         f"pre-registered code commit {d['code_commit']}: {', '.join(changed[:10])}")
    out = lock.REPO_ROOT / HELDOUT_DIR
    if (out / COMPLETE).exists():
        raise SystemExit(f"held-out run refused: {out} already holds a completed run (the split is run once)")
    run_cfg = {**d["models"], "split": "heldout", "rungs": d["rungs"], "seeds": d["seeds"],
               "families": d["families"], "crash_retries": d["crash_retries"], "locked_commit": commit,
               "code_commit": d["code_commit"], "git_commit": state["git_commit"], "dirty": state["dirty"]}
    stored = read_run_config(out)
    if stored is not None:
        diff = [k for k in HELDOUT_RESUME_KEYS if stored.get(k) != run_cfg.get(k)]
        if diff:
            raise SystemExit(f"held-out run refused: {out}/run.json differs from the locked design or the "
                             f"current commit in {diff}; an incomplete run can only be resumed unchanged")
        print(f"resuming incomplete held-out run in {out}", file=sys.stderr)
    elif read_rows(out):
        raise SystemExit(f"held-out run refused: {out} has rows but no run.json")
    ns = argparse.Namespace(host=d["models"]["host"], model=d["models"]["model"],
                            referee_model=d["models"]["referee_model"],
                            style=d["models"].get("openscience_style", "inloop"), live=args.live)
    host = _make_host(ns)
    refs = make_refs(d["families"], d["seeds"])
    for rung in d["rungs"]:
        print(f"rung {rung}: {len(refs)} tasks -> {out}", file=sys.stderr)
        run(rung, refs, host, out, workers=args.workers, config=run_cfg, max_retries=d["crash_retries"])
    left = missing(out, d["rungs"], refs)
    if left:
        print(f"held-out run incomplete: {len(left)} (rung, task) pairs have no row", file=sys.stderr)
        return 1
    _write_json(out / COMPLETE, {"locked_commit": commit, "git_commit": state["git_commit"],
                                 "n_rows": len(d["rungs"]) * len(refs)})
    print(f"held-out run complete: {out}", file=sys.stderr)
    return 0


def cmd_prereg(args) -> int:
    from .prereg import prereg_config, render_prereg

    headroom = json.loads(Path(args.headroom).read_text())
    models = headroom.get("models") or {}
    for k in ("host", "model", "referee_model"):
        v = getattr(args, k, None)
        if v:
            models[k] = v
    split = make_split()
    cfg = prereg_config(split, headroom, models, args.code_commit)
    text = render_prereg(split, headroom, models, args.code_commit)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    _write_json(out.parent / "prereg.json", cfg)
    print(f"wrote {out} and {out.parent / 'prereg.json'}", file=sys.stderr)
    return 0


def cmd_report(args) -> int:
    from .charts import heatmap
    from .metrics import paired_bootstrap, summarize
    from .runner import read_rows

    run_dir = Path(args.run)
    rows = read_rows(run_dir)
    if not rows:
        raise SystemExit(f"no rows in {run_dir}")
    split = make_split()
    summary = summarize(rows)
    report: dict = {"summary": summary, "comparisons": {}}
    rungs = sorted(summary)
    base = [r for r in rows if r["rung"] == 0]
    for rung in rungs:
        if rung == 0 or not base:
            continue
        other = [r for r in rows if r["rung"] == rung]
        comp = {}
        for metric in ("confident_wrong_rate", "confident_wrong_or_crash_rate", "false_alarm_rate",
                       "clean_competence"):
            try:
                comp[metric] = paired_bootstrap(base, other, metric, n=args.resamples, seed=0)
            except ValueError as exc:
                comp[metric] = {"error": str(exc)}
        report["comparisons"][f"rung{rung}_minus_rung0"] = comp
    _write_json(run_dir / "report.json", report)
    png = heatmap(rows, split, run_dir / "heatmap.png")
    lines = ["| rung | conf-wrong | FA | clean comp | detect | gap closed | crash | $/task | n |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]

    def p(x):
        return "–" if x is None else f"{100 * x:.1f}%"

    for rung, d in summary.items():
        lines.append(f"| {rung} | {p(d['confident_wrong_rate'])} | {p(d['false_alarm_rate'])} | "
                     f"{p(d['clean_competence'])} | {p(d['detection_rate'])} | {p(d['gap_closed_vs_rung0'])} | "
                     f"{p(d['crash_rate'])} | {d['mean_cost_usd']:.4f} | {d['n']} |")
    for name, comp in report["comparisons"].items():
        for metric, r in comp.items():
            if "error" in r:
                lines.append(f"- {name} {metric}: {r['error']}")
            else:
                lines.append(f"- {name} {metric}: {100 * r['point']:+.1f} pts "
                             f"[{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}] ({r['n_pairs']} pairs)")
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"heatmap: {png}", file=sys.stderr)
    return 0


# --- parser -------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m evalkit.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def dev_opts(p):
        p.add_argument("--retry-crashes", action="store_true",
                       help="re-run tasks whose existing row is a crash and replace the row (development only)")

    def model_opts(p):
        p.add_argument("--host", choices=["fallback", "openscience"], default="fallback")
        p.add_argument("--model", default="mock", help='e.g. "gemini:<id>" or "mock"')
        p.add_argument("--referee-model", default="mock", help='e.g. "gemini:<id>" or "mock"')
        p.add_argument("--style", choices=["inloop", "posthoc"], default="inloop", help="OpenScience host style")
        p.add_argument("--live", action="store_true", help="required for any real model call")
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--runs", default=str(ROOT / "runs"))

    p = sub.add_parser("splits")
    p.add_argument("--out", default=str(ROOT / "prereg" / "split.json"))
    p.set_defaults(fn=cmd_splits)

    p = sub.add_parser("headroom")
    p.add_argument("--n", type=int, default=20, help="number of clean/trapped twins")
    model_opts(p)
    dev_opts(p)
    p.set_defaults(fn=cmd_headroom)

    p = sub.add_parser("ladder")
    p.add_argument("--split", default="dev")
    p.add_argument("--rungs", default="0,1,2,3")
    p.add_argument("--seeds", type=int, default=3)
    model_opts(p)
    dev_opts(p)
    p.set_defaults(fn=cmd_ladder)

    # No design options on purpose: everything comes from the locked prereg/prereg.json.
    p = sub.add_parser("heldout")
    p.add_argument("--live", action="store_true", help="required for any real model call")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(fn=cmd_heldout)

    p = sub.add_parser("prereg")
    p.add_argument("--headroom", required=True)
    p.add_argument("--code-commit", required=True)
    p.add_argument("--host")
    p.add_argument("--model")
    p.add_argument("--referee-model")
    p.add_argument("--out", default=str(ROOT / "prereg" / "PREREGISTRATION.md"))
    p.set_defaults(fn=cmd_prereg)

    p = sub.add_parser("report")
    p.add_argument("--run", required=True)
    p.add_argument("--resamples", type=int, default=10000)
    p.set_defaults(fn=cmd_report)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
