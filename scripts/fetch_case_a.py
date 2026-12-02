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

    panel = blind(pd.read_csv(raw_path))
    panel.to_csv(args.out / "panel.csv", index=False)
    (args.out / "claim.txt").write_text(CLAIM + "\n", encoding="utf-8")
    print(f"raw sha256 {digest}")
    print(f"panel: {len(panel)} rows, {panel['unit'].nunique()} units, "
          f"periods {panel['period'].min()}-{panel['period'].max()} -> {args.out / 'panel.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
