"""Derive SYNTHETIC structure properties from assumed layer parameters.

Physics and conventions used:
* Monolayer transmission scales with 1/thickness: T = T_25um * 25 / thickness.
* Layers act as resistances in series: 1/T_total = sum(1/T_layer).
* Micro-perforations add gas flow in parallel: OTR_total += perforation_otr_add.
* Mass per m2 = sum(thickness_um * density) / 1000 (kg/m2).
* Tensile strength = thickness-weighted mean of layers (a simplification).
* Seal strength (N/15mm) = 0.15 x sealant thickness (um), capped at 20. This needs an inner
  heat-sealable layer; otherwise it is None.
* Recyclability follows design-for-recycling principles (mono-material polyolefins recyclable,
  foil laminates and mixed-polymer laminates not, PLA industrially compostable).
"""

from __future__ import annotations

from dataclasses import dataclass

from packrec.synthetic.params import Material, StructureDef

SEAL_PER_UM = 0.15
SEAL_CAP = 20.0
LAMINATION_COST_PER_EXTRA_LAYER = 0.01  # cost index per m2


@dataclass(frozen=True)
class StructureProps:
    otr: float  # cm3/(m2*day*atm), 23 C, 0 % RH
    wvtr: float  # g/(m2*day), 38 C, 90 % RH
    total_thickness_um: float
    n_layers: int
    is_multilayer: bool
    light_barrier: bool
    tensile_mpa: float
    seal_strength_n15mm: float | None
    is_heat_sealable: bool
    mass_kg_m2: float
    cost_index_per_m2: float
    co2e_kg_per_kg: float
    recyclability_class: str


def layer_transmission(t_25um: float, thickness_um: float) -> float:
    if thickness_um <= 0:
        raise ValueError("thickness must be positive")
    return t_25um * 25.0 / thickness_um


def series_transmission(values: list[float]) -> float:
    """Total transmission of layers in series (each value must be > 0)."""
    return 1.0 / sum(1.0 / v for v in values)


def recyclability(families: list[str]) -> str:
    fams = set(families)
    if "ALU" in fams:
        return "not_recyclable"
    if fams == {"PLA"}:
        return "compostable_industrial"
    if "PAPER" in fams:
        return "limited_recyclability"
    if fams <= {"PE"} or fams <= {"PP"}:
        return "widely_recyclable"
    if fams <= {"PE", "EVOH"} or fams <= {"PP", "EVOH"}:
        return "limited_recyclability"
    return "not_recyclable"


def structure_props(s: StructureDef, materials: dict[str, Material]) -> StructureProps:
    mats = [(materials[a], t) for a, t in s.layers]
    otr = series_transmission([layer_transmission(m.otr_25um, t) for m, t in mats])
    otr += s.perforation_otr_add
    wvtr = series_transmission([layer_transmission(m.wvtr_25um, t) for m, t in mats])
    thickness = sum(t for _, t in mats)
    mass = sum(t * m.density_g_cm3 for m, t in mats) / 1000.0
    tensile = sum(m.tensile_mpa * t for m, t in mats) / thickness
    inner, inner_t = mats[-1]
    sealable = inner.is_sealant
    seal = min(SEAL_CAP, SEAL_PER_UM * inner_t) if sealable else None
    cost = sum(t * m.density_g_cm3 / 1000.0 * m.price_index_per_kg for m, t in mats)
    cost += LAMINATION_COST_PER_EXTRA_LAYER * (len(mats) - 1)
    co2 = sum(t * m.density_g_cm3 * m.co2e_kg_per_kg for m, t in mats) / (mass * 1000.0)
    return StructureProps(
        otr=otr, wvtr=wvtr, total_thickness_um=thickness, n_layers=len(mats),
        is_multilayer=len(mats) > 1, light_barrier=any(m.light_barrier for m, _ in mats),
        tensile_mpa=tensile, seal_strength_n15mm=seal, is_heat_sealable=sealable,
        mass_kg_m2=mass, cost_index_per_m2=cost, co2e_kg_per_kg=co2,
        recyclability_class=recyclability([m.polymer_family for m, _ in mats]),
    )
