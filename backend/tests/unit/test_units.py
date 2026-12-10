"""Unit conversions checked against independent arithmetic.

1 m^2 = (1 / 0.0254 in)^2 = 1550.0031 in^2; 1 mil = 0.001 in = 25.4 um; 1 atm = 1.01325 bar.
"""

import math

import pytest

from packrec.data import units


def test_area_constant_derived_from_inch_definition():
    assert math.isclose(units.IN2_PER_M2, (1 / 0.0254) ** 2, rel_tol=1e-12)


@pytest.mark.parametrize("unit,value,expected", [
    ("cm3/(m2*day*atm)", 10.0, 10.0),
    ("cc/(m²·24h·atm)", 10.0, 10.0),           # common alternative spelling
    ("mL/(m2*day*atm)", 10.0, 10.0),
    ("cm3/(m2*day*bar)", 10.0, 10.13250),      # per bar -> per atm
    ("cc/(100in2*day*atm)", 1.0, 15.500031),   # per 100 in^2 -> per m^2
])
def test_otr_conversions(unit, value, expected):
    converted, canonical = units.convert(value, unit, "otr")
    assert canonical == "cm3/(m2*day*atm)"
    assert converted == pytest.approx(expected, rel=1e-6)


def test_wvtr_and_thickness_and_temperature():
    assert units.convert(1.0, "g/(100in2*day)", "wvtr")[0] == pytest.approx(15.500031)
    assert units.convert(2.0, "mil", "thickness") == (pytest.approx(50.8), "um")
    assert units.convert(100.0, "°F", "temperature")[0] == pytest.approx(37.7777778)
    assert units.convert(277.15, "K", "temperature")[0] == pytest.approx(4.0)


def test_seal_strength_width_normalization():
    # 10 N over 25 mm width = 6 N over 15 mm
    assert units.convert(10.0, "N/25mm", "seal_strength")[0] == pytest.approx(6.0)


def test_unknown_unit_is_refused_not_guessed():
    with pytest.raises(units.UnknownUnitError):
        units.convert(1.0, "cm3*mm/(m2*day*atm)", "otr")  # permeability, not transmission
    with pytest.raises(units.UnknownUnitError):
        units.convert(1.0, "g/(m2*day)", "nonsense")


def test_missing_value_rejected():
    with pytest.raises(ValueError):
        units.convert(float("nan"), "um", "thickness")


def test_thickness_normalization_refuses_multilayer():
    assert units.thickness_normalized_transmission(10.0, 25.0, is_multilayer=False) == 250.0
    with pytest.raises(ValueError):
        units.thickness_normalized_transmission(10.0, 25.0, is_multilayer=True)
