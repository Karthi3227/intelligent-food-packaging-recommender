import math

import pandas as pd
import pytest

from packrec.core.settings import REPO_ROOT
from packrec.features.build import (
    FORBIDDEN_INPUTS,
    SPECS,
    derive_light_barrier,
    interpolate_respiration,
    make_preprocessor,
    to_model_frame,
)
from packrec.ml.datasets import load_demo_table

LIB = REPO_ROOT / "data" / "synthetic" / "library"


@pytest.mark.parametrize("task", ["shelf_life", "suitability"])
def test_features_exist_and_exclude_leaky_columns(task):
    spec = SPECS[task]
    df = load_demo_table(task).frame
    assert set(spec.columns) <= set(df.columns)
    assert not set(spec.columns) & FORBIDDEN_INPUTS
    assert spec.target not in spec.columns


def test_bool_columns_become_numeric_and_missing_columns_raise():
    spec = SPECS["shelf_life"]
    df = load_demo_table("shelf_life").frame.head(3).copy()
    df["is_multilayer"] = [True, "false", None]
    X = to_model_frame(df, spec)
    assert X["is_multilayer"].iloc[0] == 1.0 and X["is_multilayer"].iloc[1] == 0.0
    assert math.isnan(X["is_multilayer"].iloc[2])
    with pytest.raises(KeyError):
        to_model_frame(df.drop(columns=["wvtr_g_m2_day"]), spec)


def test_preprocessor_handles_unseen_category():
    spec = SPECS["shelf_life"]
    df = load_demo_table("shelf_life").frame
    pre = make_preprocessor(spec).fit(to_model_frame(df, spec))
    new = df.head(1).copy()
    new["package_format"] = "never-seen-format"
    assert pre.transform(to_model_frame(new, spec)).shape[0] == 1


def test_light_barrier_derivation_matches_training_tables():
    """Inference derives light_barrier from material classes; it must equal the training value."""
    layers = pd.read_csv(LIB / "structure_layers.csv")
    classes = dict(zip(pd.read_csv(LIB / "materials.csv")["name"],
                       pd.read_csv(LIB / "materials.csv")["material_class"]))
    classes["High-density polyethylene"] = "polymer"  # the real (curated) material
    table = load_demo_table("shelf_life").frame
    for structure, g in layers.groupby("structure"):
        derived = derive_light_barrier([classes[m] for m in g["material"]])
        trained = set(table.loc[table["structure"] == structure, "light_barrier"])
        assert trained == {derived}, structure
    assert derive_light_barrier([]) is None and derive_light_barrier(["polymer", None]) is None


def test_respiration_interpolation_reproduces_library_points():
    pts = [(0.0, 9.49), (5.0, 15.0), (10.0, 23.7), (20.0, 59.3)]
    assert interpolate_respiration(pts, 5.0) == pytest.approx(15.0)
    mid = interpolate_respiration(pts, 7.5)
    assert 15.0 < mid < 23.7
    assert mid == pytest.approx(math.sqrt(15.0 * 23.7), rel=1e-6)  # log-linear
    assert interpolate_respiration([], 5.0) == 0.0
