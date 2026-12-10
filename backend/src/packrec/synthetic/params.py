"""Load the assumed parameters (CSV) that drive the synthetic generator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from packrec.core.settings import REPO_ROOT

PARAMS_DIR = REPO_ROOT / "data" / "synthetic" / "params"


def _bool(v: str) -> bool | None:
    v = str(v).strip().lower()
    return None if v == "" else v == "true"


def _float(v: str) -> float | None:
    v = str(v).strip()
    return None if v == "" else float(v)


@dataclass(frozen=True)
class Material:
    name: str
    abbreviation: str
    material_class: str
    polymer_family: str
    otr_25um: float  # cm3/(m2*day*atm) at 25 um, 23 C, 0 % RH
    wvtr_25um: float  # g/(m2*day) at 25 um, 38 C, 90 % RH
    density_g_cm3: float
    tensile_mpa: float
    price_index_per_kg: float
    co2e_kg_per_kg: float
    is_sealant: bool
    light_barrier: bool


@dataclass(frozen=True)
class StructureDef:
    name: str
    package_format: str
    layers: tuple[tuple[str, float], ...]  # (material abbreviation, thickness um), outermost first
    perforation_otr_add: float
    atmospheres: tuple[str, ...]
    categories: tuple[str, ...]
    description: str


@dataclass(frozen=True)
class CommodityParams:
    commodity: str
    category: str
    mechanism: str
    t_ref_c: float
    base_life_days: float | None
    q10: float
    storage_temps_c: tuple[float, ...]
    chilling_threshold_c: float | None
    respiration_ref_mg_kg_h: float | None  # at 5 C
    resp_q10: float | None
    ph_assumed: float | None
    aw_assumed: float
    soft_cheese: bool | None
    moisture_capacity: float | None
    ox_base_days: float | None


@dataclass(frozen=True)
class Params:
    materials: dict[str, Material]  # keyed by abbreviation
    structures: list[StructureDef]
    commodities: list[CommodityParams]


def load_params(directory: Path = PARAMS_DIR) -> Params:
    read = lambda n: pd.read_csv(directory / n, dtype=str, keep_default_na=False)  # noqa: E731
    materials = {
        r["abbreviation"]: Material(
            r["material"], r["abbreviation"], r["material_class"], r["polymer_family"],
            float(r["otr_25um"]), float(r["wvtr_25um"]), float(r["density_g_cm3"]),
            float(r["tensile_mpa"]), float(r["price_index_per_kg"]), float(r["co2e_kg_per_kg"]),
            bool(_bool(r["is_sealant"])), bool(_bool(r["light_barrier"])))
        for _, r in read("materials.csv").iterrows()
    }
    structures = []
    for _, r in read("structures.csv").iterrows():
        layers = tuple((m, float(t)) for m, t in (x.split(":") for x in r["layers"].split("|")))
        for abbr, _t in layers:
            if abbr not in materials:
                raise ValueError(f"{r['name']}: unknown material {abbr!r}")
        structures.append(StructureDef(
            r["name"], r["package_format"], layers, float(r["perforation_otr_add"] or 0),
            tuple(r["atmospheres"].split("|")), tuple(r["categories"].split("|")),
            r["description"]))
    commodities = [
        CommodityParams(
            r["commodity"], r["category"], r["mechanism"], float(r["t_ref_c"]),
            _float(r["base_life_days"]), float(r["q10"]),
            tuple(float(t) for t in r["storage_temps_c"].split("|")),
            _float(r["chilling_threshold_c"]), _float(r["respiration_ref_mg_kg_h"]),
            _float(r["resp_q10"]), _float(r["ph_assumed"]), float(r["aw_assumed"]),
            _bool(r["soft_cheese"]), _float(r["moisture_capacity"]), _float(r["ox_base_days"]))
        for _, r in read("commodities.csv").iterrows()
    ]
    return Params(materials, structures, commodities)
