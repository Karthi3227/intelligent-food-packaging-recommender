"""ORM schema for the packaging recommendation system.

Design principles (see docs/database.md):
* **Provenance everywhere.** Every measured value points to a ``source`` row. Sources
  can be flagged ``is_synthetic`` so training code can refuse demo data.
* **Measurement conditions are first-class columns.** OTR/WVTR mean nothing without
  temperature, RH and thickness.
* **Long format for properties.** One row per (entity, property, source, condition), because
  values differ between sources and conditions.
* **Categorical fields are strings + CHECK constraints** rather than native PG ENUMs.
  Adding a category is then a one-line migration, and the schema stays portable for tests.
* Raw values keep their original units. Unit normalization is a Phase 2 preprocessing step.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    false,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from packrec.db.base import Base, TimestampMixin


def _in(column: str, values: tuple[str, ...]) -> str:
    """SQL fragment ``column IN ('a', 'b')`` for CHECK constraints."""
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


def _nullable_range(column: str, low: float, high: float) -> str:
    return f"{column} IS NULL OR ({column} >= {low} AND {column} <= {high})"


# --- Controlled vocabularies --------------------------------------------------------
SOURCE_TYPES = (
    "journal_article", "standard", "supplier_datasheet", "database",
    "handbook", "report", "expert_review", "other",
)
MATERIAL_CLASSES = (
    "polymer", "bio_based_polymer", "paper_board", "glass", "metal", "composite", "other",
)
PACKAGE_FORMATS = (
    "pouch", "bag", "tray_lidding", "wrap", "bottle", "jar", "can", "box", "other",
)
BARRIER_TYPES = ("OTR", "WVTR", "CO2TR")
STORAGE_TYPES = ("ambient", "chilled", "frozen")
ATMOSPHERES = ("air", "vacuum", "map", "active", "other")
ENDPOINT_TYPES = ("microbial", "sensory", "chemical", "physical", "combined", "other")
EXTRACTION_METHODS = ("table", "text", "figure_digitized", "supplementary_data", "other")
RECYCLABILITY_CLASSES = (
    "widely_recyclable", "limited_recyclability", "not_recyclable",
    "compostable_industrial", "compostable_home", "unknown",
)
LABEL_BASES = ("experimental", "published_statement", "expert_review", "specification_derived")
VERIFICATION_STATUSES = ("extracted", "verified", "rejected")
SHELF_LIFE_DERIVATIONS = ("reported", "derived_threshold")
MODEL_TASKS = ("suitability", "shelf_life")


# --- Provenance ---------------------------------------------------------------------
class EvidenceMixin:
    """Locator + verification state for any extracted value (ADR 003, Phase 2 P3/P6).

    ``verification_status`` starts as ``extracted``. Only rows a human has checked against
    the source document become ``verified``, and only verified rows may be used for training.
    """

    source_locator: Mapped[str | None] = mapped_column(String(200))  # e.g. "Table 3, p. 6"
    verification_status: Mapped[str] = mapped_column(
        String(20),
        CheckConstraint(_in("verification_status", VERIFICATION_STATUSES),
                        name="verification_status_valid"),
        default="extracted",
        server_default="extracted",
    )


class Source(TimestampMixin, Base):
    """A citable origin of data: paper, standard, datasheet, database or expert review."""

    __tablename__ = "source"
    __table_args__ = (
        CheckConstraint(_in("source_type", SOURCE_TYPES), name="source_type_valid"),
        CheckConstraint(_nullable_range("reliability_tier", 1, 3), name="reliability_tier_range"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    source_key: Mapped[str] = mapped_column(String(100), unique=True)  # e.g. "usda-fdc-sr-legacy"
    source_type: Mapped[str] = mapped_column(String(40))
    citation: Mapped[str] = mapped_column(Text)
    doi: Mapped[str | None] = mapped_column(String(255))
    url: Mapped[str | None] = mapped_column(Text)
    license: Mapped[str | None] = mapped_column(String(255))
    accessed_on: Mapped[date | None] = mapped_column(Date)
    reliability_tier: Mapped[int | None] = mapped_column(Integer)  # 1 = highest; criteria in docs
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    notes: Mapped[str | None] = mapped_column(Text)


# --- Food ---------------------------------------------------------------------------
class FoodCommodity(TimestampMixin, Base):
    __tablename__ = "food_commodity"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    category: Mapped[str] = mapped_column(String(100))  # e.g. "fresh_produce", "meat"
    perishability_class: Mapped[str | None] = mapped_column(String(50))
    description: Mapped[str | None] = mapped_column(Text)

    properties: Mapped[list[FoodProperty]] = relationship(
        back_populates="commodity", cascade="all, delete-orphan"
    )


class FoodProperty(EvidenceMixin, Base):
    """One measured property value of a commodity (moisture, fat, pH, a_w, respiration rate...).

    ``property_name`` vocabulary is validated in Phase 2 preprocessing, not by a CHECK,
    because the list is expected to grow during data collection.
    """

    __tablename__ = "food_property"

    id: Mapped[int] = mapped_column(primary_key=True)
    commodity_id: Mapped[int] = mapped_column(
        ForeignKey("food_commodity.id", ondelete="CASCADE"), index=True
    )
    property_name: Mapped[str] = mapped_column(String(60))
    value: Mapped[float] = mapped_column(Float)
    unit: Mapped[str] = mapped_column(String(40))
    measurement_temp_c: Mapped[float | None] = mapped_column(Float)
    notes: Mapped[str | None] = mapped_column(Text)
    source_id: Mapped[int] = mapped_column(ForeignKey("source.id"), index=True)

    commodity: Mapped[FoodCommodity] = relationship(back_populates="properties")
    source: Mapped[Source] = relationship()


# --- Packaging ----------------------------------------------------------------------
class PackagingMaterial(TimestampMixin, Base):
    """A base material such as LDPE, PET, EVOH, aluminium foil or kraft paper."""

    __tablename__ = "packaging_material"
    __table_args__ = (
        CheckConstraint(_in("material_class", MATERIAL_CLASSES), name="material_class_valid"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    abbreviation: Mapped[str | None] = mapped_column(String(30))
    material_class: Mapped[str] = mapped_column(String(40))
    food_contact_notes: Mapped[str | None] = mapped_column(Text)
    source_id: Mapped[int | None] = mapped_column(ForeignKey("source.id"))


class PackagingStructure(TimestampMixin, Base):
    """A recommendable packaging option: one or more layers in a given format."""

    __tablename__ = "packaging_structure"
    __table_args__ = (
        CheckConstraint(_in("package_format", PACKAGE_FORMATS), name="package_format_valid"),
        CheckConstraint(
            "total_thickness_um IS NULL OR total_thickness_um > 0", name="thickness_positive"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True)  # e.g. "PET12/ALU9/LDPE50"
    package_format: Mapped[str] = mapped_column(String(40))
    total_thickness_um: Mapped[float | None] = mapped_column(Float)
    # None = not reported by the source (do not guess).
    is_multilayer: Mapped[bool | None] = mapped_column(Boolean)
    is_heat_sealable: Mapped[bool | None] = mapped_column(Boolean)
    description: Mapped[str | None] = mapped_column(Text)

    layers: Mapped[list[StructureLayer]] = relationship(
        back_populates="structure", cascade="all, delete-orphan", order_by="StructureLayer.layer_order"
    )


class StructureLayer(Base):
    """Association between a structure and its materials, outermost layer = 1."""

    __tablename__ = "structure_layer"
    __table_args__ = (
        UniqueConstraint("structure_id", "layer_order", name="uq_structure_layer_order"),
        CheckConstraint("layer_order >= 1", name="layer_order_positive"),
        CheckConstraint("thickness_um IS NULL OR thickness_um > 0", name="thickness_positive"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    structure_id: Mapped[int] = mapped_column(
        ForeignKey("packaging_structure.id", ondelete="CASCADE"), index=True
    )
    material_id: Mapped[int] = mapped_column(ForeignKey("packaging_material.id"), index=True)
    layer_order: Mapped[int] = mapped_column(Integer)
    thickness_um: Mapped[float | None] = mapped_column(Float)

    structure: Mapped[PackagingStructure] = relationship(back_populates="layers")
    material: Mapped[PackagingMaterial] = relationship()


class BarrierProperty(EvidenceMixin, Base):
    """OTR / WVTR / CO2TR measurement. Test conditions are required for comparability."""

    __tablename__ = "barrier_property"
    __table_args__ = (
        CheckConstraint(_in("property_type", BARRIER_TYPES), name="property_type_valid"),
        CheckConstraint("value >= 0", name="value_non_negative"),
        CheckConstraint(_nullable_range("test_rh_percent", 0, 100), name="rh_range"),
        CheckConstraint(
            "specimen_thickness_um IS NULL OR specimen_thickness_um > 0",
            name="thickness_positive",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    structure_id: Mapped[int] = mapped_column(
        ForeignKey("packaging_structure.id", ondelete="CASCADE"), index=True
    )
    property_type: Mapped[str] = mapped_column(String(10))
    value: Mapped[float] = mapped_column(Float)
    unit: Mapped[str] = mapped_column(String(60))  # original unit, e.g. "cm3/(m2*day*atm)"
    test_temp_c: Mapped[float | None] = mapped_column(Float)
    test_rh_percent: Mapped[float | None] = mapped_column(Float)
    specimen_thickness_um: Mapped[float | None] = mapped_column(Float)
    test_standard: Mapped[str | None] = mapped_column(String(100))  # e.g. "ASTM D3985"
    source_id: Mapped[int] = mapped_column(ForeignKey("source.id"), index=True)


class MechanicalProperty(EvidenceMixin, Base):
    """Tensile strength, elongation, puncture resistance, seal strength, ..."""

    __tablename__ = "mechanical_property"
    __table_args__ = (
        CheckConstraint(
            "test_direction IS NULL OR test_direction IN ('MD', 'TD')", name="direction_valid"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    structure_id: Mapped[int] = mapped_column(
        ForeignKey("packaging_structure.id", ondelete="CASCADE"), index=True
    )
    property_type: Mapped[str] = mapped_column(String(60))
    value: Mapped[float] = mapped_column(Float)
    unit: Mapped[str] = mapped_column(String(40))
    test_direction: Mapped[str | None] = mapped_column(String(2))  # machine / transverse
    test_standard: Mapped[str | None] = mapped_column(String(100))
    source_id: Mapped[int] = mapped_column(ForeignKey("source.id"), index=True)


class CostRecord(EvidenceMixin, Base):
    __tablename__ = "cost_record"
    __table_args__ = (
        CheckConstraint("value >= 0", name="value_non_negative"),
        CheckConstraint(_in("cost_basis", ("per_m2", "per_kg", "per_unit")), name="basis_valid"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    structure_id: Mapped[int] = mapped_column(
        ForeignKey("packaging_structure.id", ondelete="CASCADE"), index=True
    )
    value: Mapped[float] = mapped_column(Float)
    currency: Mapped[str] = mapped_column(String(3))  # ISO 4217
    cost_basis: Mapped[str] = mapped_column(String(20))
    region: Mapped[str | None] = mapped_column(String(100))
    reference_year: Mapped[int | None] = mapped_column(Integer)
    source_id: Mapped[int] = mapped_column(ForeignKey("source.id"), index=True)


class SustainabilityRecord(EvidenceMixin, Base):
    __tablename__ = "sustainability_record"
    __table_args__ = (
        CheckConstraint(
            _in("recyclability_class", RECYCLABILITY_CLASSES), name="recyclability_valid"
        ),
        CheckConstraint(_nullable_range("recycled_content_percent", 0, 100), name="recycled_range"),
        CheckConstraint(
            "carbon_footprint_kgco2e_per_kg IS NULL OR lca_boundary IS NOT NULL",
            name="footprint_needs_boundary",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    structure_id: Mapped[int] = mapped_column(
        ForeignKey("packaging_structure.id", ondelete="CASCADE"), index=True
    )
    recyclability_class: Mapped[str] = mapped_column(String(40))
    recycled_content_percent: Mapped[float | None] = mapped_column(Float)
    carbon_footprint_kgco2e_per_kg: Mapped[float | None] = mapped_column(Float)
    lca_boundary: Mapped[str | None] = mapped_column(String(100))  # e.g. "cradle-to-gate"
    certification: Mapped[str | None] = mapped_column(String(200))
    region: Mapped[str | None] = mapped_column(String(100))
    source_id: Mapped[int] = mapped_column(ForeignKey("source.id"), index=True)


# --- Experiments and labels (ML training data) ---------------------------------------
class Study(TimestampMixin, Base):
    """A shelf-life study. Its ID is the grouping key for group-based cross-validation."""

    __tablename__ = "study"
    __table_args__ = (
        CheckConstraint(_in("endpoint_type", ENDPOINT_TYPES), name="endpoint_type_valid"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    study_key: Mapped[str] = mapped_column(String(100), unique=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("source.id"), index=True)
    title: Mapped[str | None] = mapped_column(Text)
    shelf_life_definition: Mapped[str] = mapped_column(Text)  # required: what "end of shelf life" means
    endpoint_type: Mapped[str] = mapped_column(String(30))
    method_description: Mapped[str | None] = mapped_column(Text)
    notes: Mapped[str | None] = mapped_column(Text)

    experiments: Mapped[list[ShelfLifeExperiment]] = relationship(back_populates="study")


class ShelfLifeExperiment(EvidenceMixin, Base):
    """One observed shelf-life result (a treatment arm) extracted from a study."""

    __tablename__ = "shelf_life_experiment"
    __table_args__ = (
        CheckConstraint(_in("atmosphere", ATMOSPHERES), name="atmosphere_valid"),
        CheckConstraint(_in("extraction_method", EXTRACTION_METHODS), name="extraction_valid"),
        CheckConstraint("shelf_life_days >= 0", name="shelf_life_non_negative"),
        CheckConstraint(_in("shelf_life_derivation", SHELF_LIFE_DERIVATIONS),
                        name="derivation_valid"),
        CheckConstraint(
            "shelf_life_derivation <> 'derived_threshold' OR derivation_note IS NOT NULL",
            name="derived_needs_note",
        ),
        CheckConstraint(_nullable_range("storage_rh_percent", 0, 100), name="rh_range"),
        CheckConstraint(_nullable_range("gas_o2_percent", 0, 100), name="o2_range"),
        CheckConstraint(_nullable_range("gas_co2_percent", 0, 100), name="co2_range"),
        CheckConstraint(_nullable_range("gas_n2_percent", 0, 100), name="n2_range"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    study_id: Mapped[int] = mapped_column(ForeignKey("study.id", ondelete="CASCADE"), index=True)
    # Stable natural key used by curated CSVs, e.g. "smith2020-beef-T3".
    experiment_key: Mapped[str | None] = mapped_column(String(120), unique=True)
    batch_id: Mapped[str | None] = mapped_column(String(100))
    commodity_id: Mapped[int] = mapped_column(ForeignKey("food_commodity.id"), index=True)
    structure_id: Mapped[int] = mapped_column(ForeignKey("packaging_structure.id"), index=True)
    atmosphere: Mapped[str] = mapped_column(String(20))
    gas_o2_percent: Mapped[float | None] = mapped_column(Float)
    gas_co2_percent: Mapped[float | None] = mapped_column(Float)
    gas_n2_percent: Mapped[float | None] = mapped_column(Float)
    storage_temp_c: Mapped[float] = mapped_column(Float)
    storage_rh_percent: Mapped[float | None] = mapped_column(Float)
    shelf_life_days: Mapped[float] = mapped_column(Float)
    # True = the study ended before the endpoint was reached (shelf life >= the value given).
    is_censored: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    extraction_method: Mapped[str] = mapped_column(String(30))
    # "reported" = stated by the authors. "derived_threshold" = computed from a time series
    # with a cited standard threshold (P5); derivation_note must say which threshold and source.
    shelf_life_derivation: Mapped[str] = mapped_column(
        String(20), default="reported", server_default="reported"
    )
    derivation_note: Mapped[str | None] = mapped_column(Text)
    notes: Mapped[str | None] = mapped_column(Text)

    study: Mapped[Study] = relationship(back_populates="experiments")


class SuitabilityLabel(EvidenceMixin, Base):
    """A suitable / not-suitable label for (commodity, structure, conditions).

    Labels must come from evidence, never from the rule engine (circularity). An
    ``expert_review`` label must name its reviewer.
    """

    __tablename__ = "suitability_label"
    __table_args__ = (
        CheckConstraint(_in("label_basis", LABEL_BASES), name="label_basis_valid"),
        CheckConstraint(_in("storage_type", STORAGE_TYPES), name="storage_type_valid"),
        CheckConstraint(_nullable_range("storage_rh_percent", 0, 100), name="rh_range"),
        CheckConstraint(
            "label_basis <> 'expert_review' OR reviewer IS NOT NULL", name="expert_needs_reviewer"
        ),
        CheckConstraint(
            "label_basis <> 'experimental' OR derived_from_experiment_id IS NOT NULL",
            name="experimental_needs_experiment",
        ),
        CheckConstraint(
            "label_basis <> 'published_statement' OR evidence_quote IS NOT NULL",
            name="published_needs_quote",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    commodity_id: Mapped[int] = mapped_column(ForeignKey("food_commodity.id"), index=True)
    structure_id: Mapped[int] = mapped_column(ForeignKey("packaging_structure.id"), index=True)
    storage_type: Mapped[str] = mapped_column(String(20))
    storage_temp_c: Mapped[float | None] = mapped_column(Float)
    storage_rh_percent: Mapped[float | None] = mapped_column(Float)
    transport_mode: Mapped[str | None] = mapped_column(String(50))
    target_shelf_life_days: Mapped[float | None] = mapped_column(Float)
    is_suitable: Mapped[bool] = mapped_column(Boolean)
    label_basis: Mapped[str] = mapped_column(String(30))
    criteria: Mapped[str] = mapped_column(Text)  # the documented criterion used for the label
    reviewer: Mapped[str | None] = mapped_column(String(200))
    evidence_quote: Mapped[str | None] = mapped_column(Text)  # verbatim author statement
    derived_from_experiment_id: Mapped[int | None] = mapped_column(
        ForeignKey("shelf_life_experiment.id")
    )
    source_id: Mapped[int] = mapped_column(ForeignKey("source.id"), index=True)


# --- Model registry, configuration and audit -----------------------------------------
class ModelVersion(TimestampMixin, Base):
    __tablename__ = "model_version"
    __table_args__ = (CheckConstraint(_in("task", MODEL_TASKS), name="task_valid"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    task: Mapped[str] = mapped_column(String(20))
    algorithm: Mapped[str] = mapped_column(String(60))
    version_tag: Mapped[str] = mapped_column(String(100), unique=True)
    training_data_hash: Mapped[str] = mapped_column(String(128))
    cv_scheme: Mapped[str] = mapped_column(String(200))  # e.g. "GroupKFold(k=5, group=study_id)"
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON)
    feature_list: Mapped[list[str]] = mapped_column(JSON)
    library_versions: Mapped[dict[str, str]] = mapped_column(JSON)
    artifact_path: Mapped[str] = mapped_column(Text)
    # Set True only after documented validation; never by default.
    is_validated: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    notes: Mapped[str | None] = mapped_column(Text)


class WeightProfile(TimestampMixin, Base):
    __tablename__ = "weight_profile"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    weights: Mapped[dict[str, float]] = mapped_column(JSON)
    justification: Mapped[str] = mapped_column(Text)
    # Illustrative until justified by stakeholder elicitation / literature.
    is_illustrative: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())


class RecommendationRequest(TimestampMixin, Base):
    """Audit record: everything needed to reproduce a recommendation."""

    __tablename__ = "recommendation_request"

    id: Mapped[int] = mapped_column(primary_key=True)
    input_payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    rule_set_version: Mapped[str] = mapped_column(String(100))
    weight_profile_id: Mapped[int | None] = mapped_column(ForeignKey("weight_profile.id"))
    suitability_model_id: Mapped[int | None] = mapped_column(ForeignKey("model_version.id"))
    shelf_life_model_id: Mapped[int | None] = mapped_column(ForeignKey("model_version.id"))

    results: Mapped[list[RecommendationResult]] = relationship(
        back_populates="request", cascade="all, delete-orphan"
    )


class RecommendationResult(Base):
    __tablename__ = "recommendation_result"
    __table_args__ = (
        CheckConstraint("rank IS NULL OR rank >= 1", name="rank_positive"),
        CheckConstraint("is_feasible OR rank IS NULL", name="infeasible_unranked"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    request_id: Mapped[int] = mapped_column(
        ForeignKey("recommendation_request.id", ondelete="CASCADE"), index=True
    )
    structure_id: Mapped[int] = mapped_column(ForeignKey("packaging_structure.id"))
    is_feasible: Mapped[bool] = mapped_column(Boolean)
    rank: Mapped[int | None] = mapped_column(Integer)
    total_score: Mapped[float | None] = mapped_column(Float)
    predicted_suitability_prob: Mapped[float | None] = mapped_column(Float)
    predicted_shelf_life_days: Mapped[float | None] = mapped_column(Float)
    score_breakdown: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    rule_outcomes: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    warnings: Mapped[list[str] | None] = mapped_column(JSON)

    request: Mapped[RecommendationRequest] = relationship(back_populates="results")
