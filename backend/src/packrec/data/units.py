"""Unit conversion to canonical units.

Approach: **explicit whitelists**, not a general unit parser. Every accepted spelling maps
to a factor (or a function) for one quantity. An unknown unit raises ``UnknownUnitError``
instead of being guessed. Conversions:

* area: 1 m^2 = 1550.0031 in^2, so "per 100 in^2" -> "per m^2" multiplies by 15.500031
* thickness: 1 mil = 25.4 um
* pressure: 1 atm = 1.01325 bar = 101.325 kPa; 0.1 MPa = 1 bar

OTR given "per day" without a pressure term is accepted *only* when the source states the
standard 1 atm O2 partial-pressure difference (ASTM D3985 / ISO 15105-2 with 100 % O2). The
validator therefore warns on that spelling.
"""

from __future__ import annotations

import math
from collections.abc import Callable

IN2_PER_M2 = 1550.0031000062
PER_100IN2_TO_PER_M2 = IN2_PER_M2 / 100.0
UM_PER_MIL = 25.4
BAR_PER_ATM = 1.01325


class UnknownUnitError(ValueError):
    pass


def normalize_unit(unit: str) -> str:
    """Canonical spelling for lookup: lower-case, no spaces, ASCII symbols."""
    s = unit.strip().lower()
    for a, b in (("·", "*"), ("×", "*"), ("²", "2"), ("³", "3"), ("µ", "u"), ("μ", "u"),
                 ("°", "deg"), (" ", ""), ("24h", "day"), ("d)", "day)"), ("cc", "cm3"),
                 ("ml", "cm3"), ("[", "("), ("]", ")")):
        s = s.replace(a, b)
    return s


Converter = Callable[[float], float]


def _factor(f: float) -> Converter:
    return lambda v: v * f


# quantity -> (canonical unit, {normalized alias: converter})
_TABLES: dict[str, tuple[str, dict[str, Converter]]] = {
    "otr": ("cm3/(m2*day*atm)", {
        "cm3/(m2*day*atm)": _factor(1.0),
        "cm3/(m2*day*bar)": _factor(BAR_PER_ATM),            # per bar -> per atm
        "cm3/(m2*day*0.1mpa)": _factor(BAR_PER_ATM),         # 0.1 MPa = 1 bar
        "cm3/(m2*day)": _factor(1.0),                         # assumes 1 atm delta-p (warned)
        "cm3/(100in2*day*atm)": _factor(PER_100IN2_TO_PER_M2),
        "cm3/(100in2*day)": _factor(PER_100IN2_TO_PER_M2),    # assumes 1 atm (warned)
    }),
    "wvtr": ("g/(m2*day)", {
        "g/(m2*day)": _factor(1.0),
        "g/m2/day": _factor(1.0),
        "g/(100in2*day)": _factor(PER_100IN2_TO_PER_M2),
    }),
    "thickness": ("um", {
        "um": _factor(1.0),
        "mm": _factor(1000.0),
        "nm": _factor(0.001),
        "mil": _factor(UM_PER_MIL),
    }),
    "temperature": ("degC", {
        "degc": _factor(1.0),
        "c": _factor(1.0),
        "degf": lambda v: (v - 32.0) * 5.0 / 9.0,
        "f": lambda v: (v - 32.0) * 5.0 / 9.0,
        "k": lambda v: v - 273.15,
    }),
    "seal_strength": ("N/15mm", {
        "n/15mm": _factor(1.0),
        "n/25mm": _factor(15.0 / 25.0),
        "n/25.4mm": _factor(15.0 / 25.4),
        "n/in": _factor(15.0 / 25.4),
        "n/mm": _factor(15.0),
        "n/m": _factor(0.015),
    }),
    "stress": ("MPa", {
        "mpa": _factor(1.0),
        "n/mm2": _factor(1.0),
        "kpa": _factor(0.001),
        "gpa": _factor(1000.0),
        "psi": _factor(0.00689475729),
    }),
}

# OTR spellings that silently assume a 1 atm partial-pressure difference.
OTR_PRESSURE_ASSUMED = frozenset({"cm3/(m2*day)", "cm3/(100in2*day)"})

# Barrier property type -> quantity key.
BARRIER_QUANTITY = {"OTR": "otr", "CO2TR": "otr", "WVTR": "wvtr"}


def canonical_unit(quantity: str) -> str:
    return _TABLES[quantity][0]


def is_known_unit(quantity: str, unit: str) -> bool:
    return quantity in _TABLES and normalize_unit(unit) in _TABLES[quantity][1]


def convert(value: float, unit: str, quantity: str) -> tuple[float, str]:
    """Convert ``value`` in ``unit`` to the canonical unit of ``quantity``."""
    if quantity not in _TABLES:
        raise UnknownUnitError(f"unknown quantity {quantity!r}")
    canonical, aliases = _TABLES[quantity]
    key = normalize_unit(unit)
    if key not in aliases:
        raise UnknownUnitError(
            f"unit {unit!r} not accepted for {quantity}; accepted: {sorted(aliases)}"
        )
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError("value is missing")
    return aliases[key](float(value)), canonical


def thickness_normalized_transmission(transmission: float, thickness_um: float,
                                      *, is_multilayer: bool) -> float:
    """Transmission rate x thickness (e.g. cm3*um/(m2*day*atm)), i.e. a permeability proxy.

    Only valid for **homogeneous monolayers**. For multilayers, transmission is not
    proportional to 1/thickness (layers act in series), so this refuses to compute.
    """
    if is_multilayer:
        raise ValueError("thickness normalization is not valid for multilayer structures")
    if thickness_um <= 0:
        raise ValueError("thickness must be positive")
    return transmission * thickness_um
