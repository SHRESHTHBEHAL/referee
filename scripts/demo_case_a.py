"""Three-beat demo: the commit, one blind real case, the heatmap.

    uv run python scripts/demo_case_a.py commit
    uv run python scripts/demo_case_a.py case [--model gemini:<id>] [--record FILE | --replay FILE]
    uv run python scripts/demo_case_a.py heatmap --report-dir runs/heldout [--no-open]

Beat 2 makes a model call unless --replay is given. --record saves the result as JSON so the
same output can be shown later with --replay and no network. Only panel.csv and claim.txt are
shown to the model: they are copied into an empty temporary directory first, so the unblinded
download in raw/ is never in its view.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RULE = "=" * 72


def banner(title: str) -> None:
    print(f"\n{RULE}\n  {title}\n{RULE}")


# --- beat 1 -------------------------------------------------------------------
def thresholds_section(md: str) -> str:
    out, inside = [], False
    for line in md.splitlines():
        if line.startswith("## "):
            if inside:
                break
            inside = "threshold" in line.lower()
        if inside:
            out.append(line)
    return "\n".join(out).strip()


def beat_commit(root: Path) -> int:
    banner("BEAT 1  The commit: thresholds were fixed before the held-out run")
    lock = root / "prereg" / "LOCK"
    if not lock.is_file():
        print("prereg/LOCK does not exist yet: the pre-registration has not been locked.")
        print("(Nothing to show for beat 1; carrying on.)")
        return 0
    commit = lock.read_text().strip().split()[0]

    def git(*args: str) -> str:
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip())
        return r.stdout

    try:
        date = git("show", "-s", "--format=%ci", commit).strip()
        md = git("show", f"{commit}:prereg/PREREGISTRATION.md")
    except RuntimeError as exc:
        print(f"prereg/LOCK names {commit}, but git could not read it: {exc}")
        return 0
    print(f"commit : {commit}")
    print(f"date   : {date}")
    print("source : git show <commit>:prereg/PREREGISTRATION.md\n")
    print(thresholds_section(md) or "(no thresholds section found in that file)")
    return 0


# --- beat 2 -------------------------------------------------------------------
def default_model() -> str:
    return json.loads((ROOT / "config" / "models.json").read_text())["dev"]["spec"]


def run_case(case: Path, spec: str) -> dict:
    from evalkit.cli import _prices
    from referee.llm import load_llm
    from referee.recompute import recompute_claim

    claim = (case / "claim.txt").read_text().strip()
    pi, po = _prices(spec)
    llm = load_llm(spec, price_in=pi, price_out=po)
    with tempfile.TemporaryDirectory(prefix="case_a_") as tmp:
        shutil.copy(case / "panel.csv", Path(tmp) / "panel.csv")  # blinded panel only
        rec = recompute_claim(Path(tmp), claim, llm)
    return {"claim": claim, "model": spec, "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "stated": rec.stated, "recomputed": rec.recomputed, "gap": rec.gap, "cell": rec.cell,
            "variants": [{k: v.get(k) for k in ("label", "value", "rows_used")} for v in rec.variants],
            "cost_usd": getattr(rec.usage, "cost_usd", None)}


def beat_case(args) -> int:
    banner("BEAT 2  One blind real case: recompute a published claim from raw rows")
    if args.replay:
        res = json.loads(Path(args.replay).read_text())
        print(f"(replay of a saved run: {args.replay}, recorded {res.get('recorded_at', '?')}, "
              f"model {res.get('model', '?')})")
    else:
        case = Path(args.case)
        if not (case / "panel.csv").is_file():
            print(f"{case}/panel.csv not found. Run: uv run python -I scripts/fetch_case_a.py")
            return 1
        print(f"model: {args.model}   data: {case}/panel.csv (units and periods blinded)")
        res = run_case(case, args.model)
        if args.record:
            Path(args.record).write_text(json.dumps(res, indent=2) + "\n")
            print(f"(saved to {args.record}; show again offline with --replay {args.record})")
    print(f"\nStated claim:\n  {res['claim']}\n")
    print(f"  stated value     : {res['stated']:+.2f}")
    print(f"  recomputed value : {res['recomputed']:+.2f}")
    print(f"  gap              : {res['gap']:+.2f}")
    variants = res.get("variants") or []
    if variants:
        print("\nOther ways to compute it (each run on the data, not written by the model):")
        for v in variants:
            print(f"  {v['value']:+7.2f}  rows={v['rows_used']:<5} {v['label']}")
    print("\nThe cell that produced the recomputed value:\n" + "-" * 72)
    print(res["cell"].strip())
    print("-" * 72)
    return 0


# --- beat 3 -------------------------------------------------------------------
def pct(x) -> str:
    return "  -  " if x is None else f"{100 * x:5.1f}%"


def beat_heatmap(args) -> int:
    banner("BEAT 3  The heatmap: rung x flaw kind, held-out kinds on the right")
    d = Path(args.report_dir)
    png, rep = d / "heatmap.png", d / "report.json"
    if not png.is_file():
        print(f"{png} not found. Run: uv run python -m evalkit.cli report --run {d}")
    elif args.no_open or sys.platform != "darwin":
        print(f"heatmap: {png}")
    else:
        subprocess.run(["open", str(png)], check=False)
        print(f"opened {png}")
    if not rep.is_file():
        print(f"(no {rep}; no headline numbers to print)")
        return 0
    report = json.loads(rep.read_text())
    print("\nrung  conf-wrong  false-alarm  clean-comp  detection  $/task     n")
    for rung, s in sorted(report.get("summary", {}).items(), key=lambda kv: int(kv[0])):
        print(f"  {rung}     {pct(s.get('confident_wrong_rate'))}      {pct(s.get('false_alarm_rate'))}"
              f"      {pct(s.get('clean_competence'))}     {pct(s.get('detection_rate'))}"
              f"   {s.get('mean_cost_usd', 0) or 0:.4f}  {s.get('n')}")
    comp = report.get("comparisons", {}).get("rung3_minus_rung0", {})
    if comp:
        print("\nRung 3 minus rung 0 (paired bootstrap, clustered by family, 95% interval):")
        for metric, r in comp.items():
            if "error" in r:
                print(f"  {metric:32s} {r['error']}")
            else:
                print(f"  {metric:32s} {100 * r['point']:+6.1f} pts  "
                      f"[{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]  ({r['n_pairs']} pairs)")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="beat", required=True)
    c = sub.add_parser("commit")
    c.add_argument("--root", default=str(ROOT), help="git repository holding prereg/LOCK")
    k = sub.add_parser("case")
    k.add_argument("--case", default=str(ROOT / "data" / "realworld" / "case_a"))
    k.add_argument("--model", default=None, help='e.g. "gemini:<id>"; default: config/models.json "dev"')
    g = k.add_mutually_exclusive_group()
    g.add_argument("--record", help="save the result to this JSON file")
    g.add_argument("--replay", help="show a saved result; no model call")
    h = sub.add_parser("heatmap")
    h.add_argument("--report-dir", required=True, help="directory written by `evalkit.cli report`")
    h.add_argument("--no-open", action="store_true", help="print the PNG path instead of opening it")
    args = p.parse_args(argv)
    if args.beat == "commit":
        return beat_commit(Path(args.root))
    if args.beat == "case":
        args.model = args.model or default_model()
        return beat_case(args)
    return beat_heatmap(args)


if __name__ == "__main__":
    raise SystemExit(main())
