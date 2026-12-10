"""Consistency checks for the SYNTHETIC generator (ADR 005).

These verify the *logic* of the simulator and the real/synthetic separation. They say nothing
about real-world accuracy.
"""

import json

import pandas as pd
import pytest

from packrec.core.settings import REPO_ROOT
from packrec.data.validation import (
    SyntheticDataError,
    check_origin,
    has_errors,
    read_curated,
    read_dataset,
    require_origin,
    validate_dataset,
)
from packrec.synthetic import packaging, simulator
from packrec.synthetic.generate import (
    DIAGNOSTIC_COLUMNS,
    SHELF_LIFE_FEATURES,
    SUITABILITY_FEATURES,
    generate_all,
)
from packrec.synthetic.params import load_params

CURATED = REPO_ROOT / "data" / "curated"


@pytest.fixture(scope="module")
def params():
    return load_params()


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    out = tmp_path_factory.mktemp("syn")
    manifest = generate_all(out, seed=42)
    return out, manifest


def _props(params, name):
    s = next(s for s in params.structures if s.name == name)
    return packaging.structure_props(s, params.materials)


def _commodity(params, name):
    return next(c for c in params.commodities if c.commodity == name)


# --- determinism --------------------------------------------------------------------
def test_same_seed_identical_output(generated, tmp_path):
    out, manifest = generated
    again = generate_all(tmp_path, seed=42)
    assert again["files"] == manifest["files"]


def test_different_seed_changes_ml_tables(generated, tmp_path):
    _, manifest = generated
    other = generate_all(tmp_path, seed=7)
    key = "ml/SYNTHETIC_shelf_life_scenarios.csv"
    assert other["files"][key]["sha256"] != manifest["files"][key]["sha256"]
    # The packaging library has no randomness: same for any seed.
    assert other["files"]["library/barrier_properties.csv"] == manifest["files"]["library/barrier_properties.csv"]


# --- packaging physics ----------------------------------------------------------------
def test_series_barrier_below_best_single_layer(params):
    for s in params.structures:
        if len(s.layers) > 1 and s.perforation_otr_add == 0:
            p = packaging.structure_props(s, params.materials)
            best = min(packaging.layer_transmission(params.materials[a].otr_25um, t)
                       for a, t in s.layers)
            assert p.otr < best, s.name


def test_thicker_monolayer_has_lower_transmission():
    assert packaging.layer_transmission(7000, 50) == pytest.approx(3500)
    assert packaging.layer_transmission(7000, 100) < packaging.layer_transmission(7000, 50)


def test_recyclability_principles():
    assert packaging.recyclability(["PE"]) == "widely_recyclable"
    assert packaging.recyclability(["PET", "ALU", "PE"]) == "not_recyclable"
    assert packaging.recyclability(["PLA"]) == "compostable_industrial"
    assert packaging.recyclability(["PAPER", "PE"]) == "limited_recyclability"


# --- simulator monotonicity / mechanisms ------------------------------------------------
@pytest.mark.parametrize("commodity,structure,atm,o2,co2", [
    ("Chicken breast (skinless)", "SYN PA/LDPE vacuum pouch", "vacuum", 0, 0),
    ("Mozzarella (whole milk)", "SYN PET/EVOH/LDPE barrier lid", "map", 0, 30),
    ("Potato chips (plain salted)", "SYN metBOPP/BOPP snack bag", "map", 1, 0),
    ("Apple", "SYN Microperforated BOPP 30um", "air", 21, 0),
])
def test_warmer_storage_never_increases_shelf_life(params, commodity, structure, atm, o2, co2):
    c, p = _commodity(params, commodity), _props(params, structure)
    lives = [simulator.simulate_shelf_life(c, p, simulator.Storage(t, 75, atm, o2, co2)).shelf_life_days
             for t in (0, 5, 10, 15, 20)]
    assert all(a >= b for a, b in zip(lives, lives[1:])), lives


def test_vacuum_barrier_beats_air_for_meat(params):
    c = _commodity(params, "Beef (top sirloin steak)")
    air = simulator.simulate_shelf_life(c, _props(params, "SYN PVC overwrap on EPS tray"),
                                        simulator.Storage(4, 85, "air", 21, 0))
    vac = simulator.simulate_shelf_life(c, _props(params, "SYN PA/EVOH/LDPE vacuum skin pack"),
                                        simulator.Storage(4, 85, "vacuum", 0, 0))
    assert vac.shelf_life_days > 2 * air.shelf_life_days


def test_high_barrier_film_makes_fast_respiring_produce_anaerobic(params):
    c = _commodity(params, "Mushroom (white button)")
    out = simulator.simulate_shelf_life(c, _props(params, "SYN PET/EVOH/LDPE barrier lid"),
                                        simulator.Storage(10, 90, "air", 21, 0))
    assert "anaerobic_risk" in out.failures


def test_snack_moisture_barrier_matters(params):
    c = _commodity(params, "Saltine crackers")
    st = simulator.Storage(25, 85, "air", 21, 0)
    paper = simulator.simulate_shelf_life(c, _props(params, "SYN Paper/LDPE bag"), st)
    foil = simulator.simulate_shelf_life(c, _props(params, "SYN PET/ALU/LDPE laminate pouch"), st)
    assert paper.limiting_mechanism == "moisture_gain"
    assert foil.shelf_life_days > 10 * paper.shelf_life_days


def test_unsealed_wrap_only_for_local_transport(params):
    p = _props(params, "SYN PVC overwrap on EPS tray")
    ok = simulator.Outcome(10.0, "microbial")
    assert simulator.suitability(ok, p, "local", 5, 10)[0] is True
    assert simulator.suitability(ok, p, "long_distance", 5, 10)[0] is False


# --- generated tables -------------------------------------------------------------------
def test_ml_tables_are_all_synthetic_and_balanced(generated):
    out, manifest = generated
    shelf = pd.read_csv(out / "ml" / "SYNTHETIC_shelf_life_scenarios.csv")
    suit = pd.read_csv(out / "ml" / "SYNTHETIC_suitability_scenarios.csv")
    for df in (shelf, suit):
        require_origin(df, "synthetic")
        assert df["group_id"].nunique() >= 50
    assert 0.40 <= suit["is_suitable"].mean() <= 0.60
    assert (shelf["shelf_life_days"] > 0).all()
    assert manifest["notice"].startswith("SYNTHETIC")


def test_diagnostics_never_listed_as_features():
    for features in (SHELF_LIFE_FEATURES, SUITABILITY_FEATURES):
        assert not set(features) & set(DIAGNOSTIC_COLUMNS)
        assert "shelf_life_days" not in features  # regression target / simulator answer


def test_real_features_carry_their_origin(generated):
    out, _ = generated
    shelf = pd.read_csv(out / "ml" / "SYNTHETIC_shelf_life_scenarios.csv")
    thigh = shelf[shelf["commodity"] == "Chicken thigh (with skin)"]
    assert set(thigh["ph_origin"]) == {"real"} and set(thigh["ph"]) == {6.02}
    beef = shelf[shelf["commodity"] == "Beef (ground 80/20)"]
    assert set(beef["ph_origin"]) == {"synthetic"}


# --- separation --------------------------------------------------------------------------
def test_real_and_synthetic_library_validate_together(generated):
    out, _ = generated
    frames, origin_issues = read_dataset(CURATED, out / "library")
    issues, _ = validate_dataset(frames)
    assert not has_errors(origin_issues + issues), [str(i) for i in origin_issues + issues][:5]


def test_synthetic_source_in_real_set_is_rejected(generated):
    out, _ = generated
    syn = read_curated(out / "library")
    issues = check_origin(syn, "real", "curated")
    assert any("may not contain synthetic source" in i.message for i in issues)


def test_require_origin_rejects_mixed_tables():
    mixed = pd.DataFrame({"data_origin": ["synthetic", "real"]})
    with pytest.raises(SyntheticDataError):
        require_origin(mixed, "synthetic")
    with pytest.raises(SyntheticDataError):
        require_origin(pd.DataFrame({"x": [1]}), "real")


def test_committed_files_match_generator(tmp_path):
    """data/synthetic/ in the repo must be exactly what the current generator produces."""
    syn = REPO_ROOT / "data" / "synthetic"
    manifest = json.loads((syn / "manifest.json").read_text(encoding="utf-8"))
    regenerated = generate_all(tmp_path, seed=manifest["seed"])  # never writes into the repo
    assert regenerated["files"] == manifest["files"], "run scripts/generate_synthetic.py"
    for rel, info in manifest["files"].items():
        assert packaging_sha256(syn / rel) == info["sha256"], f"{rel} edited by hand?"


def packaging_sha256(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()
