import pandas as pd

from referee.validators import units
from validator_helpers import assert_case


def test_scale_cluster_flags_kg_rows():
    s = assert_case("units_scale", "units.scale_cluster", "samples.csv", column="mass_g", rows=[5, 18, 32],
                    hint="unit_mismatch")
    assert "1000x smaller" in s.detail


def test_derived_quantity_mismatch():
    s = assert_case("units_derived", "units.derived_mismatch", "density.csv", column="density_g_ml",
                    rows=[7, 22], hint="unit_mismatch")
    assert "mass_g / volume_ml" in s.detail


def test_mixed_unit_labels():
    s = assert_case("units_labels", "units.mixed_unit_labels", "doses.csv", column="unit", hint="unit_mismatch")
    assert "'g' on 3 row(s)" in s.detail


def test_unit_column_explained_by_analyte_is_clean():
    df = pd.DataFrame({"analyte": ["protein", "zinc"] * 6, "value": [70.0, 9.0] * 6, "unit": ["g", "mg"] * 6})
    assert units.check({"long.csv": df}, {}) == []


def test_heavy_tailed_column_is_not_a_scale_cluster():
    import numpy as np

    v = np.random.default_rng(0).lognormal(3, 2.5, 60)
    df = pd.DataFrame({"expression": v.round(3)})
    assert units.check({"e.csv": df}, {}) == []
