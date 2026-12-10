"""Controlled vocabularies for curated data.

Database-level vocabularies (CHECK constraints) are re-exported from ``packrec.db.models``,
so there is a single source of truth. Food-property and mechanical-property names live here
because they grow during data collection.
"""

from __future__ import annotations

from packrec.db.models import (  # noqa: F401  (re-exported)
    ATMOSPHERES,
    BARRIER_TYPES,
    ENDPOINT_TYPES,
    EXTRACTION_METHODS,
    LABEL_BASES,
    MATERIAL_CLASSES,
    MODEL_TASKS,
    PACKAGE_FORMATS,
    RECYCLABILITY_CLASSES,
    SHELF_LIFE_DERIVATIONS,
    SOURCE_TYPES,
    STORAGE_TYPES,
    VERIFICATION_STATUSES,
)

# Category keys for the four approved commodity groups (D6).
COMMODITY_CATEGORIES = (
    "fresh_fruits_vegetables",
    "chilled_meat_poultry",
    "dairy_cheese",
    "dry_snacks",
)

# property_name -> canonical unit (the unit quantity key in units.py).
FOOD_PROPERTIES: dict[str, str] = {
    "moisture": "g/100g",
    "fat": "g/100g",
    "protein": "g/100g",
    "carbohydrate": "g/100g",
    "ash": "g/100g",
    "ph_min": "pH",
    "ph_max": "pH",
    "water_activity": "aw",
    "respiration_rate": "mg CO2/(kg*h)",  # always with measurement_temp_c
    "ethylene_production": "uL C2H4/(kg*h)",
    "optimal_storage_temp_min": "degC",
    "optimal_storage_temp_max": "degC",
    "optimal_storage_rh_min": "%",
    "optimal_storage_rh_max": "%",
    "recommended_o2_min": "%",
    "recommended_o2_max": "%",
    "recommended_co2_min": "%",
    "recommended_co2_max": "%",
}

# Properties whose value is meaningless without a measurement temperature.
TEMPERATURE_DEPENDENT_PROPERTIES = frozenset({"respiration_rate", "ethylene_production"})

MECHANICAL_PROPERTIES: dict[str, str] = {
    "tensile_strength": "MPa",
    "elongation_at_break": "%",
    "elastic_modulus": "MPa",
    "puncture_force": "N",
    "seal_strength": "N/15mm",
    "seal_initiation_temp": "degC",
}

COST_BASES = ("per_m2", "per_kg", "per_unit")
REDISTRIBUTION = ("yes", "values_only", "no")
