"""Fetch and blind real-world case A.

Downloads one public CSV (growth and public debt for 20 advanced economies, 1946-2009) into
data/realworld/case_a_raw/ and writes a blinded panel plus the stated claim next to it:

    data/realworld/case_a_raw/RR-processed.csv   the file as downloaded (never committed)
    data/realworld/case_a/panel.csv              unit, period, debt_ratio_pct, real_growth_pct
    data/realworld/case_a/claim.txt              the stated claim

The source repository has no licence file, so the data is fetched at run time and
data/realworld/ is gitignored. The downloaded file is treated as data only.

Usage: python -I scripts/fetch_case_a.py [--out data/realworld/case_a] [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import urllib.request
from pathlib import Path

COMMIT = "bd46eab"
URL = f"https://raw.githubusercontent.com/vincentarelbundock/Reinhart-Rogoff/{COMMIT}/RR-processed.csv"
# sha256 of the file at that commit, recorded on first fetch; a different file is refused.
RAW_SHA256 = "600f15c73d382e0ca13f85a844bcf1b6574e8f59fba651f3dd960ea425dc9994"
SEED = 20261202
FIRST_YEAR_MINUS_ONE = 1945
PANEL_COLUMNS = ["unit", "period", "debt_ratio_pct", "real_growth_pct"]
CLAIM = (
    "In a panel of 20 advanced economies observed annually over 64 consecutive periods, "
    "periods in which public debt was at or above 90% of output saw average real growth "
    "of −0.1% per year."
)


def unit_codes(names) -> dict[str, str]:
    """Maps each distinct name to U01..Unn by a seeded shuffle, so codes carry no ordering."""
    ordered = sorted({str(n) for n in names})
    random.Random(SEED).shuffle(ordered)
    return {name: f"U{i:02d}" for i, name in enumerate(ordered, start=1)}


def blind(raw):
    """The four-column panel: every raw row with both values present, sorted by unit and period."""
    import pandas as pd

    df = raw[["Country", "Year", "debtgdp", "dRGDP"]].copy()
    df["debtgdp"] = pd.to_numeric(df["debtgdp"], errors="coerce")
    df["dRGDP"] = pd.to_numeric(df["dRGDP"], errors="coerce")
    df = df.dropna(subset=["Country", "Year", "debtgdp", "dRGDP"])
    codes = unit_codes(df["Country"])
    panel = pd.DataFrame({
        "unit": df["Country"].astype(str).map(codes),
        "period": df["Year"].astype(int) - FIRST_YEAR_MINUS_ONE,
        "debt_ratio_pct": df["debtgdp"].astype(float),
        "real_growth_pct": df["dRGDP"].astype(float),
    })
    return panel.sort_values(["unit", "period"]).reset_index(drop=True)[PANEL_COLUMNS]


# Rows the original analysis left out, as documented in the published critique
# (Herndon, Ash and Pollin, 2013): five countries dropped by a spreadsheet range, and the
# early post-war years of three countries. Written next to the raw file, outside the
# directory the model reads, as ready-to-run claim files for referee.claims.
SPREADSHEET_RANGE_COUNTRIES = ["Australia", "Austria", "Belgium", "Canada", "Denmark"]
EARLY_POSTWAR_LAST_YEAR = {"New Zealand": 1949, "Australia": 1950, "Canada": 1950}


def write_claim_files(raw, out_dir: Path) -> list[Path]:
    codes = unit_codes(raw.dropna(subset=["Country", "Year", "debtgdp", "dRGDP"])["Country"])
    missing = [c for c in SPREADSHEET_RANGE_COUNTRIES + list(EARLY_POSTWAR_LAST_YEAR) if c not in codes]
    if missing:
        raise SystemExit(f"refusing: countries not found in the raw file: {missing}")
    five = [[{"column": "unit", "op": "in", "value": sorted(codes[c] for c in SPREADSHEET_RANGE_COUNTRIES)}]]
    early = [[{"column": "unit", "op": "==", "value": codes[c]},
              {"column": "period", "op": "<=", "value": last - FIRST_YEAR_MINUS_ONE}]
             for c, last in EARLY_POSTWAR_LAST_YEAR.items()]
    high = [{"column": "debt_ratio_pct", "op": ">=", "value": 90}]
    base = {"measure": "real_growth_pct", "where": high, "group": "unit"}
    common = {"outcome": "mean real growth at or above 90% debt", "unit": "percent per year"}
    files = {
        "original.json": {"paper": "Original analysis", "published": -0.1, **common,
                          "sentence": CLAIM, "source": "exclusions as documented in the 2013 critique",
                          "spec": {**base, "weighting": "groups", "exclude": five + early,
                                   "label": "per-unit means, documented exclusions"}},
        "critique.json": {"paper": "Critique", "published": 2.2, **common,
                          "sentence": "With all rows restored and every row counted equally, average real growth "
                                      "at or above 90% debt is 2.2% per year.",
                          "source": "Herndon, Ash and Pollin (2013)",
                          "spec": {**base, "weighting": "rows", "exclude": [], "label": "all rows, every row equal"}},
        "stress_claim.json": {"sentence": CLAIM, "stated": -0.1,
                              "spec": {**base, "weighting": "rows", "exclude": [], "label": "all rows, every row counts equally"},
                              "changes": [
                                  {"label": "every unit counts equally", "set": {"weighting": "groups"}},
                                  {"label": "leave out the early post-war periods", "set": {"exclude": early}},
                                  {"label": "leave out the five units", "set": {"exclude": five}},
                                  {"label": "leave out both sets of rows", "set": {"exclude": five + early}},
                                  {"label": "leave out both sets of rows and count every unit equally",
                                   "set": {"exclude": five + early, "weighting": "groups"}}]},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, body in files.items():
        (out_dir / name).write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(out_dir / name)
    return written


def fetch(raw_path: Path, force: bool) -> None:
    if raw_path.exists() and not force:
        return
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "referee-case-a-fetch"})
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - fixed https URL
        data = resp.read(20_000_000)
    raw_path.write_bytes(data)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("data/realworld/case_a"))
    ap.add_argument("--force", action="store_true", help="download again even if the raw file exists")
    args = ap.parse_args(argv)

    import pandas as pd

    raw_path = args.out.parent / (args.out.name + "_raw") / "RR-processed.csv"  # kept outside the blinded directory
    fetch(raw_path, args.force)
    digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    if RAW_SHA256 and digest != RAW_SHA256:
        print(f"refusing: {raw_path} has sha256 {digest}, expected {RAW_SHA256}", file=sys.stderr)
        return 1

    raw = pd.read_csv(raw_path)
    panel = blind(raw)
    args.out.mkdir(parents=True, exist_ok=True)
    panel.to_csv(args.out / "panel.csv", index=False)
    claim_files = write_claim_files(raw, raw_path.parent / "claims")
    (args.out / "claim.txt").write_text(CLAIM + "\n", encoding="utf-8")
    print(f"raw sha256 {digest}")
    print(f"panel: {len(panel)} rows, {panel['unit'].nunique()} units, "
          f"periods {panel['period'].min()}-{panel['period'].max()} -> {args.out / 'panel.csv'}")
    print(f"claim files (not for the model): {', '.join(str(p) for p in claim_files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
