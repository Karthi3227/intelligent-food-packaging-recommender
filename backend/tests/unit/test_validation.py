import pandas as pd
import pytest

from packrec.data.validation import (
    SyntheticDataError,
    has_errors,
    read_curated,
    training_eligible,
    validate_dataset,
)
from tests.curated_fixture import SYN, base_rows, write_curated


def _validate(tmp_path, mutate=None):
    rows = base_rows()
    if mutate:
        mutate(rows)
    return validate_dataset(read_curated(write_curated(tmp_path, rows)))[0]


def _messages(issues, severity="error"):
    return [f"{i.table}[{i.column}]: {i.message}" for i in issues if i.severity == severity]


def test_valid_fixture_has_no_errors(tmp_path):
    issues = _validate(tmp_path)
    assert not has_errors(issues), _messages(issues)


def test_missing_files_are_empty_tables(tmp_path):
    issues, parsed = validate_dataset(read_curated(tmp_path))
    assert not has_errors(issues)
    assert all(rows == [] for rows in parsed.values())


def test_unexpected_column_is_error(tmp_path):
    write_curated(tmp_path)
    (tmp_path / "commodities.csv").write_text("name,category,typo\nx,dry_snacks,1\n",
                                              encoding="utf-8")
    issues, _ = validate_dataset(read_curated(tmp_path))
    assert any("unexpected columns" in m for m in _messages(issues))


@pytest.mark.parametrize("table,field,value,fragment", [
    ("commodities", "category", "frozen_desserts", "not in allowed"),
    ("barrier_properties", "test_rh_percent", "120", "above maximum"),
    ("barrier_properties", "unit", "furlongs", "not convertible"),
    ("barrier_properties", "test_temp_c", "", "without test temperature"),
    ("food_properties", "unit", "pH units", "canonical unit"),
    ("shelf_life_experiments", "shelf_life_days", "-3", "below minimum"),
    ("shelf_life_experiments", "is_censored", "maybe", "not a boolean"),
    ("shelf_life_experiments", "shelf_life_derivation", "derived_threshold", "must state the threshold"),
    ("shelf_life_experiments", "commodity", "unknown-food", "unknown commodities.name"),
    ("suitability_labels", "evidence_quote", "", "verbatim quote"),
    ("sustainability_records", "carbon_footprint_kgco2e_per_kg", "2.0", "LCA boundary"),
])
def test_domain_errors_detected(tmp_path, table, field, value, fragment):
    def mutate(rows):
        rows[table][0][field] = value
    msgs = _messages(_validate(tmp_path, mutate))
    assert any(fragment in m for m in msgs), msgs


def test_wvtr_without_rh_is_error_but_otr_is_warning(tmp_path):
    def mutate(rows):
        rows["barrier_properties"][0]["test_rh_percent"] = ""
        rows["barrier_properties"].append({**rows["barrier_properties"][0],
                                           "property_type": "WVTR", "unit": "g/(m2*day)"})
    issues = _validate(tmp_path, mutate)
    assert any("test RH" in m for m in _messages(issues, "error"))
    assert any("test RH" in m for m in _messages(issues, "warning"))


def test_temperature_dependent_property_needs_temperature(tmp_path):
    def mutate(rows):
        rows["food_properties"][0].update(property_name="respiration_rate",
                                          unit="mg CO2/(kg*h)", value="20")
    assert any("needs a temperature" in m for m in _messages(_validate(tmp_path, mutate)))


def test_duplicate_natural_key(tmp_path):
    def mutate(rows):
        rows["commodities"].append(dict(rows["commodities"][0]))
    assert any("duplicate key" in m for m in _messages(_validate(tmp_path, mutate)))


def test_gas_mix_over_100_percent(tmp_path):
    def mutate(rows):
        rows["shelf_life_experiments"][0].update(atmosphere="map", gas_o2_percent="70",
                                                 gas_co2_percent="30", gas_n2_percent="20")
    assert any("more than 100" in m for m in _messages(_validate(tmp_path, mutate)))


def test_training_guard_refuses_synthetic_sources():
    rows = pd.DataFrame({"source_key": [SYN, "real"], "verification_status": ["verified"] * 2})
    with pytest.raises(SyntheticDataError):
        training_eligible(rows, {SYN})


def test_training_guard_keeps_only_verified():
    rows = pd.DataFrame({"source_key": ["a", "b", "c"],
                         "verification_status": ["verified", "extracted", "rejected"]})
    assert list(training_eligible(rows, set())["source_key"]) == ["a"]
