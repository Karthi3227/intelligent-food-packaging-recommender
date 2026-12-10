"""Declarative specifications of the curated CSV files (``data/curated/*.csv``).

The curated CSVs use **natural keys** (source_key, commodity name, structure name,
study_key, experiment_key) instead of database IDs, so people can edit them and review them
in Git. The loader resolves the keys to IDs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from packrec.data import vocab


@dataclass(frozen=True)
class Col:
    name: str
    kind: str = "str"  # str | float | int | bool | date
    required: bool = False
    allowed: tuple[str, ...] | None = None
    min: float | None = None
    max: float | None = None


@dataclass(frozen=True)
class TableSpec:
    name: str
    columns: tuple[Col, ...]
    key: tuple[str, ...] = ()  # natural key: must be unique when all parts present
    refs: dict[str, tuple[str, str]] = field(default_factory=dict)  # col -> (table, col)

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


def _evidence(source_required: bool = True) -> tuple[Col, ...]:
    return (
        Col("source_key", required=source_required),
        Col("source_locator"),
        Col("verification_status", allowed=vocab.VERIFICATION_STATUSES),
        Col("notes"),
    )


PCT = dict(min=0.0, max=100.0)

SPECS: dict[str, TableSpec] = {s.name: s for s in [
    TableSpec("sources", (
        Col("source_key", required=True),
        Col("source_type", required=True, allowed=vocab.SOURCE_TYPES),
        Col("citation", required=True),
        Col("doi"), Col("url"), Col("license"),
        Col("accessed_on", "date"),
        Col("reliability_tier", "int", min=1, max=3),
        Col("is_synthetic", "bool", required=True),
        Col("redistributable", required=True, allowed=vocab.REDISTRIBUTION),
        Col("notes"),
    ), key=("source_key",)),

    TableSpec("commodities", (
        Col("name", required=True),
        Col("category", required=True, allowed=vocab.COMMODITY_CATEGORIES),
        Col("perishability_class"),
        Col("description"),
    ), key=("name",)),

    TableSpec("food_properties", (
        Col("commodity", required=True),
        Col("property_name", required=True, allowed=tuple(vocab.FOOD_PROPERTIES)),
        Col("value", "float", required=True),
        Col("unit", required=True),
        Col("measurement_temp_c", "float", min=-50, max=100),
        *_evidence(),
    ), refs={"commodity": ("commodities", "name"), "source_key": ("sources", "source_key")}),

    TableSpec("materials", (
        Col("name", required=True),
        Col("abbreviation"),
        Col("material_class", required=True, allowed=vocab.MATERIAL_CLASSES),
        Col("food_contact_notes"),
        Col("source_key"),
    ), key=("name",), refs={"source_key": ("sources", "source_key")}),

    TableSpec("structures", (
        Col("name", required=True),
        Col("package_format", required=True, allowed=vocab.PACKAGE_FORMATS),
        Col("total_thickness_um", "float", min=0.001),
        Col("is_multilayer", "bool"),  # blank = not reported
        Col("is_heat_sealable", "bool"),
        Col("description"),
    ), key=("name",)),

    TableSpec("structure_layers", (
        Col("structure", required=True),
        Col("layer_order", "int", required=True, min=1),
        Col("material", required=True),
        Col("thickness_um", "float", min=0.001),
    ), key=("structure", "layer_order"),
        refs={"structure": ("structures", "name"), "material": ("materials", "name")}),

    TableSpec("barrier_properties", (
        Col("structure", required=True),
        Col("property_type", required=True, allowed=vocab.BARRIER_TYPES),
        Col("value", "float", required=True, min=0),
        Col("unit", required=True),
        Col("test_temp_c", "float", min=-50, max=100),
        Col("test_rh_percent", "float", **PCT),
        Col("specimen_thickness_um", "float", min=0.001),
        Col("test_standard"),
        *_evidence(),
    ), refs={"structure": ("structures", "name"), "source_key": ("sources", "source_key")}),

    TableSpec("mechanical_properties", (
        Col("structure", required=True),
        Col("property_type", required=True, allowed=tuple(vocab.MECHANICAL_PROPERTIES)),
        Col("value", "float", required=True),
        Col("unit", required=True),
        Col("test_direction", allowed=("MD", "TD")),
        Col("test_standard"),
        *_evidence(),
    ), refs={"structure": ("structures", "name"), "source_key": ("sources", "source_key")}),

    TableSpec("cost_records", (
        Col("structure", required=True),
        Col("value", "float", required=True, min=0),
        Col("currency", required=True),
        Col("cost_basis", required=True, allowed=vocab.COST_BASES),
        Col("region"),
        Col("reference_year", "int", min=1950, max=2100),
        *_evidence(),
    ), refs={"structure": ("structures", "name"), "source_key": ("sources", "source_key")}),

    TableSpec("sustainability_records", (
        Col("structure", required=True),
        Col("recyclability_class", required=True, allowed=vocab.RECYCLABILITY_CLASSES),
        Col("recycled_content_percent", "float", **PCT),
        Col("carbon_footprint_kgco2e_per_kg", "float", min=0),
        Col("lca_boundary"),
        Col("certification"),
        Col("region"),
        *_evidence(),
    ), refs={"structure": ("structures", "name"), "source_key": ("sources", "source_key")}),

    TableSpec("studies", (
        Col("study_key", required=True),
        Col("source_key", required=True),
        Col("title"),
        Col("shelf_life_definition", required=True),
        Col("endpoint_type", required=True, allowed=vocab.ENDPOINT_TYPES),
        Col("method_description"),
        Col("notes"),
    ), key=("study_key",), refs={"source_key": ("sources", "source_key")}),

    TableSpec("shelf_life_experiments", (
        Col("experiment_key", required=True),
        Col("study_key", required=True),
        Col("batch_id"),
        Col("commodity", required=True),
        Col("structure", required=True),
        Col("atmosphere", required=True, allowed=vocab.ATMOSPHERES),
        Col("gas_o2_percent", "float", **PCT),
        Col("gas_co2_percent", "float", **PCT),
        Col("gas_n2_percent", "float", **PCT),
        Col("storage_temp_c", "float", required=True, min=-50, max=60),
        Col("storage_rh_percent", "float", **PCT),
        Col("shelf_life_days", "float", required=True, min=0),
        Col("is_censored", "bool", required=True),
        Col("extraction_method", required=True, allowed=vocab.EXTRACTION_METHODS),
        Col("shelf_life_derivation", required=True, allowed=vocab.SHELF_LIFE_DERIVATIONS),
        Col("derivation_note"),
        Col("source_locator"),
        Col("verification_status", allowed=vocab.VERIFICATION_STATUSES),
        Col("notes"),
    ), key=("experiment_key",), refs={
        "study_key": ("studies", "study_key"), "commodity": ("commodities", "name"),
        "structure": ("structures", "name")}),

    TableSpec("suitability_labels", (
        Col("commodity", required=True),
        Col("structure", required=True),
        Col("storage_type", required=True, allowed=vocab.STORAGE_TYPES),
        Col("storage_temp_c", "float", min=-50, max=60),
        Col("storage_rh_percent", "float", **PCT),
        Col("transport_mode"),
        Col("target_shelf_life_days", "float", min=0),
        Col("is_suitable", "bool", required=True),
        Col("label_basis", required=True, allowed=vocab.LABEL_BASES),
        Col("criteria", required=True),
        Col("evidence_quote"),
        Col("reviewer"),
        Col("experiment_key"),
        *_evidence(),
    ), refs={"commodity": ("commodities", "name"), "structure": ("structures", "name"),
             "source_key": ("sources", "source_key"),
             "experiment_key": ("shelf_life_experiments", "experiment_key")}),
]}

# Dependency order for loading into the database.
LOAD_ORDER = (
    "sources", "commodities", "food_properties", "materials", "structures",
    "structure_layers", "barrier_properties", "mechanical_properties", "cost_records",
    "sustainability_records", "studies", "shelf_life_experiments", "suitability_labels",
)
assert set(LOAD_ORDER) == set(SPECS)
