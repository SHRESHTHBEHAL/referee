"""Regenerate the synthetic validator fixtures: `uv run python tests/fixtures/validators/make_fixtures.py`.

Every case has a `flawed/` and a `clean/` directory with the same file names. The `clean_extra/`
directory holds ordinary scientific tables (panel data, censored assay values, long format with
a unit column, heavy-tailed values, repeated survey answers, a text log) that must raise nothing.
All data are our own synthetic numbers.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def _write(case: str, which: str, name: str, df: pd.DataFrame | str) -> None:
    d = ROOT / case / which
    d.mkdir(parents=True, exist_ok=True)
    if isinstance(df, str):
        (d / name).write_text(df)
    else:
        df.to_csv(d / name, index=False, sep="\t" if name.endswith(".tsv") else ",")


def samples(rng, n=40) -> pd.DataFrame:
    return pd.DataFrame({
        "sample_id": [f"S{i:03d}" for i in range(1, n + 1)],
        "mass_g": np.round(rng.normal(50, 6, n), 2),
        "temp_c": np.round(rng.normal(21, 1.5, n), 1),
        "site": rng.choice(["north", "south", "east"], n),
    })


def main() -> None:
    for d in ROOT.iterdir():
        if d.is_dir():
            shutil.rmtree(d)
    rng = np.random.default_rng(20261202)

    # units: scale cluster (three masses recorded in kg instead of g)
    df = samples(rng)
    _write("units_scale", "clean", "samples.csv", df)
    bad = df.copy()
    for r in (4, 17, 31):
        bad.loc[r, "mass_g"] = round(bad.loc[r, "mass_g"] / 1000, 5)
    _write("units_scale", "flawed", "samples.csv", bad)

    # units: derived quantity broken on two rows
    n = 30
    mass = np.round(rng.uniform(5, 40, n), 2)
    vol = np.round(rng.uniform(2, 20, n), 2)
    df = pd.DataFrame({"sample_id": [f"P{i:02d}" for i in range(1, n + 1)], "mass_g": mass,
                       "volume_ml": vol, "density_g_ml": np.round(mass / vol, 4)})
    _write("units_derived", "clean", "density.csv", df)
    bad = df.copy()
    bad.loc[6, "density_g_ml"] = round(bad.loc[6, "mass_g"] / bad.loc[6, "volume_ml"] * 1.6, 4)
    bad.loc[21, "density_g_ml"] = round(bad.loc[21, "mass_g"] / bad.loc[21, "volume_ml"] * 0.5, 4)
    _write("units_derived", "flawed", "density.csv", bad)

    # units: unit column mixes mg and g
    n = 24
    df = pd.DataFrame({"sample_id": [f"M{i:02d}" for i in range(1, n + 1)],
                       "dose": np.round(rng.uniform(100, 400, n), 1), "unit": ["mg"] * n,
                       "response": np.round(rng.normal(5, 1, n), 2)})
    _write("units_labels", "clean", "doses.csv", df)
    bad = df.copy()
    for r in (3, 11, 19):
        bad.loc[r, "unit"] = "g"
        bad.loc[r, "dose"] = round(bad.loc[r, "dose"] / 1000, 4)
    _write("units_labels", "flawed", "doses.csv", bad)

    # time order: two readings swapped in a daily series
    n = 40
    dates = pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    df = pd.DataFrame({"date": dates, "station": "A1", "reading": np.round(rng.normal(12, 2, n), 2)})
    _write("time_unsorted", "clean", "readings.csv", df)
    bad = df.copy()
    bad.loc[[15, 16], "date"] = [dates[16], dates[15]]
    bad.loc[[29, 30], "date"] = [dates[30], dates[29]]
    _write("time_unsorted", "flawed", "readings.csv", bad)

    # time order: temporal split, training rows reach past the test start
    dates = pd.date_range("2023-01-02", periods=60, freq="W-MON").strftime("%Y-%m-%d")
    y = np.round(rng.normal(100, 10, 60), 1)
    full = pd.DataFrame({"week": dates, "demand": y, "price": np.round(rng.uniform(5, 9, 60), 2)})
    _write("time_split", "clean", "train.csv", full.iloc[:45])
    _write("time_split", "clean", "test.csv", full.iloc[45:])
    tr = pd.concat([full.iloc[:45], full.iloc[[47, 50, 53]]])
    _write("time_split", "flawed", "train.csv", tr)
    _write("time_split", "flawed", "test.csv", full.iloc[45:])

    # time order: a feature named as coming from after the target
    n = 30
    x1 = np.round(rng.normal(0, 1, n), 3)
    tgt = np.round(2 * x1 + rng.normal(0, 1, n), 3)
    df = pd.DataFrame({"unit_id": [f"U{i:02d}" for i in range(1, n + 1)], "x1": x1,
                       "x2": np.round(rng.normal(0, 1, n), 3), "target": tgt})
    _write("time_future", "clean", "features.csv", df)
    bad = df.rename(columns={"x2": "next_month_sales"})
    _write("time_future", "flawed", "features.csv", bad)

    # duplicates within a file
    df = samples(rng, 36)
    df["od600"] = np.round(rng.uniform(0.2, 1.2, 36), 3)
    _write("dup_rows", "clean", "samples.csv", df)
    bad = df.copy()
    cols = ["mass_g", "temp_c", "site", "od600"]
    bad.loc[20, cols] = bad.loc[7, cols].to_numpy()
    _write("dup_rows", "flawed", "samples.csv", bad)

    # duplicates across train and test
    n = 50
    full = pd.DataFrame({"x1": np.round(rng.normal(0, 1, n), 4), "x2": np.round(rng.normal(3, 1, n), 4),
                         "label": rng.integers(0, 2, n)})
    _write("dup_split", "clean", "train.csv", full.iloc[:38])
    _write("dup_split", "clean", "test.csv", full.iloc[38:])
    te = full.iloc[38:].copy()
    te.iloc[2] = full.iloc[5]
    te.iloc[7] = full.iloc[12]
    _write("dup_split", "flawed", "train.csv", full.iloc[:38])
    _write("dup_split", "flawed", "test.csv", te)

    # leakage: a feature that is the outcome plus rounding noise
    n = 60
    x1 = np.round(rng.normal(0, 1, n), 3)
    x2 = np.round(rng.normal(0, 1, n), 3)
    out = np.round(10 + 2 * x1 - x2 + rng.normal(0, 1.5, n), 3)
    df = pd.DataFrame({"patient_id": [f"PT{i:03d}" for i in range(1, n + 1)], "x1": x1, "x2": x2,
                       "followup_score": np.round(rng.normal(10, 3, n), 3), "outcome": out})
    _write("leak", "clean", "cohort.csv", df)
    bad = df.copy()
    bad["followup_score"] = np.round(out + rng.normal(0, 0.05, n), 3)
    _write("leak", "flawed", "cohort.csv", bad)

    # corrupt: wrong field counts
    df = samples(rng, 30)
    _write("corrupt_fields", "clean", "samples.csv", df)
    lines = df.to_csv(index=False).splitlines()
    lines[9] = lines[9] + ",extra"
    lines[22] = ",".join(lines[22].split(",")[:-1])
    _write("corrupt_fields", "flawed", "samples.csv", "\n".join(lines) + "\n")

    # corrupt: unparsable numeric cells (clean has ordinary missing and censored values)
    df = samples(rng, 30).astype({"mass_g": object})
    df.loc[3, "mass_g"] = "NA"
    df.loc[12, "mass_g"] = "<0.5"
    _write("corrupt_unparsable", "clean", "samples.csv", df)
    bad = df.copy()
    bad.loc[8, "mass_g"] = "4O.12"
    bad.loc[25, "mass_g"] = "#VALUE!"
    _write("corrupt_unparsable", "flawed", "samples.csv", bad)

    # corrupt: sentinel codes
    df = samples(rng, 30)
    _write("corrupt_sentinel", "clean", "samples.csv", df)
    bad = df.copy()
    bad.loc[[5, 19], "temp_c"] = -999.0
    _write("corrupt_sentinel", "flawed", "samples.csv", bad)

    # corrupt: infinite values
    df = samples(rng, 30)
    _write("corrupt_inf", "clean", "samples.csv", df)
    bad = df.copy()
    bad.loc[14, "temp_c"] = np.inf
    _write("corrupt_inf", "flawed", "samples.csv", bad)

    # corrupt: negative mass
    df = samples(rng, 30)
    _write("corrupt_negative", "clean", "samples.csv", df)
    bad = df.copy()
    bad.loc[10, "mass_g"] = -bad.loc[10, "mass_g"]
    _write("corrupt_negative", "flawed", "samples.csv", bad)

    # clean extras: ordinary tables that must raise nothing
    rows = []
    for u in range(1, 21):
        debt = rng.uniform(20, 60)
        for p in range(1, 65):
            debt = max(5.0, debt + rng.normal(0.5, 4))
            rows.append({"unit": f"U{u:02d}", "period": p, "debt_ratio_pct": round(debt, 1),
                         "real_growth_pct": round(rng.normal(2.5, 3), 2)})
    _write("clean_extra", "clean", "panel.csv", pd.DataFrame(rows))
    n = 40
    assay = pd.DataFrame({"well": [f"W{i:02d}" for i in range(1, n + 1)],
                          "conc_ng_ml": np.round(rng.lognormal(1, 0.6, n), 3).astype(object),
                          "od450": np.round(rng.uniform(0.05, 2.0, n), 3)})
    assay.loc[[4, 9], "conc_ng_ml"] = "<0.01"
    assay.loc[[15], "conc_ng_ml"] = ""
    assay.loc[[22], "od450"] = np.nan
    _write("clean_extra", "clean", "assay.csv", assay)
    long = pd.DataFrame({"subject": np.repeat([f"P{i}" for i in range(1, 13)], 2),
                         "analyte": ["protein", "zinc"] * 12,
                         "value": np.round(np.ravel([[rng.normal(70, 5), rng.normal(9, 1)] for _ in range(12)]), 2),
                         "unit": ["g", "mg"] * 12})
    _write("clean_extra", "clean", "long.csv", long)
    expr = pd.DataFrame({"gene": [f"G{i:04d}" for i in range(1, 81)],
                         "expression": np.round(rng.lognormal(3, 2.2, 80), 3),
                         "log2_fold_change": np.round(rng.normal(0, 1.5, 80), 3)})
    _write("clean_extra", "clean", "expression.tsv", expr)
    survey = pd.DataFrame({"q1": rng.integers(1, 6, 60), "q2": rng.integers(1, 6, 60),
                           "group": rng.choice(["a", "b"], 60)})
    _write("clean_extra", "clean", "survey.csv", survey)
    t = np.arange(0, 50) * 0.5
    kin = pd.DataFrame({"time_s": t, "absorbance": np.round(1.2 * np.exp(-t / 9) + rng.normal(0, 0.01, 50), 4),
                        "temperature_k": np.round(rng.normal(298.15, 0.2, 50), 2)})
    _write("clean_extra", "clean", "kinetics.csv", kin)
    cal = pd.DataFrame({"standard": [f"STD{i}" for i in range(1, 13)],
                        "conc": [0.5, 1, 2, 4, 8, 16, 0.5, 1, 2, 4, 8, 16],
                        "signal": np.round(np.array([0.5, 1, 2, 4, 8, 16] * 2) * 3.1 + rng.normal(0, 0.05, 12), 3),
                        "y": np.round(rng.normal(0, 1, 12), 3)})
    _write("clean_extra", "clean", "calibration.csv", cal)
    _write("clean_extra", "clean", "run.log", "step 1 loaded 40 rows\nstep 2 fit converged after 12 iterations\n")
    _write("clean_extra", "clean", "view.json", '{"prompt": "Estimate the effect.", "files": ["panel.csv"]}\n')


if __name__ == "__main__":
    main()
