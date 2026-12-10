"""Plain data objects passed between the repository, the pure engines and the API layer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

TRANSPORT_MODES = ("local", "regional", "long_distance")


class RequestError(ValueError):
    pass


@dataclass(frozen=True)
class RecommendationRequest:
    commodity: str
    storage_temp_c: float
    storage_rh_percent: float
    transport_mode: str
    target_shelf_life_days: float
    weight_profile: str = "balanced"

    def __post_init__(self):
        if self.transport_mode not in TRANSPORT_MODES:
            raise RequestError(f"transport_mode must be one of {TRANSPORT_MODES}")
        if not 0 <= self.storage_rh_percent <= 100:
            raise RequestError("storage_rh_percent must be between 0 and 100")
        if not -5 <= self.storage_temp_c <= 45:
            raise RequestError("storage_temp_c must be between -5 and 45 °C")
        if self.target_shelf_life_days <= 0:
            raise RequestError("target_shelf_life_days must be positive")


@dataclass(frozen=True)
class Evidence:
    """Where one value came from. ``origin`` is 'real' or 'synthetic'."""
    field: str
    value: object
    source_key: str
    origin: str
    locator: str | None = None


@dataclass
class FoodRecord:
    name: str
    category: str
    moisture_g100g: float | None
    fat_g100g: float | None
    protein_g100g: float | None
    ph: float | None
    water_activity: float | None
    respiration_points: list[tuple[float, float]]
    evidence: list[Evidence] = field(default_factory=list)


@dataclass
class StructureRecord:
    name: str
    package_format: str
    total_thickness_um: float | None
    n_layers: int
    is_multilayer: bool | None
    is_heat_sealable: bool | None
    light_barrier: bool | None
    otr_cm3_m2_day_atm: float | None
    wvtr_g_m2_day: float | None
    tensile_strength_mpa: float | None
    seal_strength_n15mm: float | None
    cost_index_per_m2: float | None
    cost_currency: str | None
    recyclability_class: str | None
    carbon_kgco2e_per_kg: float | None
    evidence: list[Evidence] = field(default_factory=list)

    @property
    def is_synthetic(self) -> bool:
        return bool(self.evidence) and all(e.origin == "synthetic" for e in self.evidence)


@dataclass
class CandidateOutcome:
    candidate_id: str
    structure: str
    atmosphere: str
    gas_o2_percent: float
    gas_co2_percent: float
    status: str  # recommended | alternative | ranked | models_disagree | predicted_unsuitable | excluded
    rank: int | None = None
    total_score: float | None = None
    suitability_probability: float | None = None
    predicted_shelf_life_days: float | None = None
    shelf_life_spread_days: tuple[float, float] | None = None
    criteria: dict[str, float | None] = field(default_factory=dict)
    normalized: dict[str, float] = field(default_factory=dict)
    contributions: dict[str, float] = field(default_factory=dict)
    pareto_optimal: bool | None = None
    exclusion_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    out_of_domain: list[str] = field(default_factory=list)
    rules_not_evaluable: list[str] = field(default_factory=list)
    data_origin: str = "synthetic"


@dataclass
class RecommendationResult:
    request: RecommendationRequest
    top: CandidateOutcome | None
    alternatives: list[CandidateOutcome]
    ranked: list[CandidateOutcome]
    models_disagree: list[CandidateOutcome]
    predicted_unsuitable: list[CandidateOutcome]
    excluded: list[CandidateOutcome]
    not_assessed: list[str]
    request_warnings: list[str]
    explanation: list[str]
    evidence: list[Evidence]
    limitations: list[str]
    versions: dict[str, object]
    disclaimer: str

    def to_dict(self) -> dict:
        return asdict(self)
