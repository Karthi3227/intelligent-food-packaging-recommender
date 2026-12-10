"""Generate all SYNTHETIC datasets deterministically from a seed.

Outputs (under ``out_dir``, normally ``data/synthetic/``):
* ``library/*.csv``: synthetic packaging library + food-property gaps, in the curated CSV
  format (validated and loaded like real data, but every row cites a synthetic source).
* ``ml/SYNTHETIC_shelf_life_scenarios.csv``: ML-2 demonstration table.
* ``ml/SYNTHETIC_suitability_scenarios.csv``: ML-1 demonstration table.
* ``manifest.json``: generator version, seed, row counts and SHA-256 of every file.

Real values (FDC composition, FDA/study pH) are read from ``data/curated`` and used as food
features. Each such feature records its origin (``ph_origin``).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from packrec.core.settings import REPO_ROOT
from packrec.data.specs import SPECS
from packrec.synthetic import (
    GENERATOR_VERSION,
    SYNTHETIC_SOURCE_FOOD,
    SYNTHETIC_SOURCE_PACKAGING,
)
from packrec.synthetic.packaging import StructureProps, structure_props
from packrec.synthetic.params import CommodityParams, Params, load_params
from packrec.synthetic.simulator import Storage, respiration_rate, simulate_shelf_life, suitability

CURATED = REPO_ROOT / "data" / "curated"
DEFAULT_OUT = REPO_ROOT / "data" / "synthetic"

GROUPS_PER_COMMODITY = 6
SHELF_ROWS_PER_GROUP = 20
SUIT_ROWS_PER_GROUP = 25
GROUP_SIGMA = 0.10  # between-"study" variation (log scale)
ROW_SIGMA = 0.12  # within-study noise (log scale)
TARGET_LOG_RANGE = (-0.9, 0.6)  # target = nominal life * exp(U(range))
LABEL_FLIP_RATE = 0.04

ATMOSPHERES_BY_CATEGORY = {
    "chilled_meat_poultry": ("air", "vacuum", "map"),
    "dairy_cheese": ("air", "vacuum", "map"),
    "fresh_fruits_vegetables": ("air", "map"),
    "dry_snacks": ("air", "map"),
}
MAP_GAS = {  # (O2 %, CO2 %)
    "chilled_meat_poultry": [(0, 30), (0, 60)],
    "dairy_cheese": [(0, 30), (0, 50)],
    "fresh_fruits_vegetables": [(5, 10), (3, 15)],
    "dry_snacks": [(1, 0)],  # nitrogen flush
}
RED_MEAT_HIGH_O2 = (70, 30)
RH_CHOICES = {
    "chilled_meat_poultry": (80, 85, 90),
    "dairy_cheese": (80, 85, 90),
    "fresh_fruits_vegetables": (85, 90, 95),
    "dry_snacks": (50, 65, 75, 85),
}
TRANSPORT_MODES = ("local", "regional", "long_distance")

FOOD_FEATURES = ["moisture_g100g", "fat_g100g", "protein_g100g", "ph", "water_activity",
                 "respiration_rate_mg_kg_h"]
PACKAGING_FEATURES = ["package_format", "otr_cm3_m2_day_atm", "wvtr_g_m2_day",
                      "total_thickness_um", "n_layers", "is_multilayer", "light_barrier"]
STORAGE_FEATURES = ["category", "atmosphere", "gas_o2_percent", "gas_co2_percent",
                    "storage_temp_c", "storage_rh_percent"]
SHELF_LIFE_FEATURES = FOOD_FEATURES + PACKAGING_FEATURES + STORAGE_FEATURES
SUITABILITY_FEATURES = SHELF_LIFE_FEATURES + [
    "tensile_strength_mpa", "seal_strength_n15mm", "is_heat_sealable",
    "transport_mode", "target_shelf_life_days"]
SHELF_LIFE_TARGET = "shelf_life_days"
SUITABILITY_TARGET = "is_suitable"
# Never use as model inputs: they are the simulator's internal answers (leakage).
DIAGNOSTIC_COLUMNS = ["limiting_mechanism", "simulated_shelf_life_days", "failure_reason",
                      "label_flipped"]
ID_COLUMNS = ["scenario_id", "group_id", "data_origin", "generator_version", "commodity",
              "structure", "ph_origin"]


# --- real food features -------------------------------------------------------------
def real_food_features(curated_dir: Path) -> dict[str, dict]:
    fp = pd.read_csv(curated_dir / "food_properties.csv", dtype=str, keep_default_na=False)
    sources = pd.read_csv(curated_dir / "sources.csv", dtype=str, keep_default_na=False)
    synthetic = set(sources.loc[sources["is_synthetic"].str.lower() == "true", "source_key"])
    if set(fp["source_key"]) & synthetic:
        raise ValueError("curated food properties cite a synthetic source")
    out: dict[str, dict] = {}
    for commodity, g in fp.groupby("commodity"):
        vals = {r["property_name"]: float(r["value"]) for _, r in g.iterrows()}
        entry = {k: vals.get(k) for k in ("moisture", "fat", "protein")}
        if "ph_min" in vals and "ph_max" in vals:
            entry["ph"] = (vals["ph_min"] + vals["ph_max"]) / 2.0
        out[commodity] = entry
    return out


# --- library (curated-format) --------------------------------------------------------
def _source_rows() -> list[dict]:
    base = dict(source_type="other", doi="", url="", license="Project-generated synthetic data",
                accessed_on="", reliability_tier="", is_synthetic="true", redistributable="yes")
    return [
        dict(base, source_key=SYNTHETIC_SOURCE_PACKAGING,
             citation=f"SYNTHETIC - packrec.synthetic v{GENERATOR_VERSION}: packaging properties "
                      "derived from assumed parameters in data/synthetic/params. NOT measured data.",
             notes="Demonstration only. Order-of-magnitude assumptions; see docs/data/synthetic_data.md."),
        dict(base, source_key=SYNTHETIC_SOURCE_FOOD,
             citation=f"SYNTHETIC - packrec.synthetic v{GENERATOR_VERSION}: food-property gaps "
                      "(pH, water activity, respiration) from assumed parameters. NOT measured data.",
             notes="Only fills gaps where no real value was collected."),
    ]


def build_library(params: Params, real: dict[str, dict], curated_dir: Path
                  ) -> tuple[dict[str, pd.DataFrame], dict[str, StructureProps]]:
    curated_materials = set(pd.read_csv(curated_dir / "materials.csv", dtype=str,
                                        keep_default_na=False)["name"])
    sp = SYNTHETIC_SOURCE_PACKAGING
    lib: dict[str, list[dict]] = {k: [] for k in (
        "sources", "materials", "structures", "structure_layers", "barrier_properties",
        "mechanical_properties", "cost_records", "sustainability_records", "food_properties")}
    lib["sources"] = _source_rows()
    for m in params.materials.values():
        if m.name not in curated_materials:
            lib["materials"].append(dict(name=m.name, abbreviation=m.abbreviation,
                                         material_class=m.material_class, source_key=sp))
    props: dict[str, StructureProps] = {}
    ev = dict(source_key=sp, source_locator="generated", verification_status="")
    for s in params.structures:
        p = structure_props(s, params.materials)
        props[s.name] = p
        lib["structures"].append(dict(
            name=s.name, package_format=s.package_format,
            total_thickness_um=f"{p.total_thickness_um:g}",
            is_multilayer=str(p.is_multilayer).lower(),
            is_heat_sealable=str(p.is_heat_sealable).lower(),
            description=f"SYNTHETIC. {s.description}."))
        for i, (abbr, t) in enumerate(s.layers, start=1):
            lib["structure_layers"].append(dict(structure=s.name, layer_order=str(i),
                                                material=params.materials[abbr].name,
                                                thickness_um=f"{t:g}"))
        lib["barrier_properties"] += [
            dict(structure=s.name, property_type="OTR", value=f"{p.otr:.4g}",
                 unit="cm3/(m2*day*atm)", test_temp_c="23", test_rh_percent="0",
                 specimen_thickness_um=f"{p.total_thickness_um:g}", test_standard="", **ev),
            dict(structure=s.name, property_type="WVTR", value=f"{p.wvtr:.4g}",
                 unit="g/(m2*day)", test_temp_c="38", test_rh_percent="90",
                 specimen_thickness_um=f"{p.total_thickness_um:g}", test_standard="", **ev)]
        lib["mechanical_properties"].append(dict(
            structure=s.name, property_type="tensile_strength", value=f"{p.tensile_mpa:.4g}",
            unit="MPa", test_direction="", test_standard="", **ev))
        if p.seal_strength_n15mm is not None:
            lib["mechanical_properties"].append(dict(
                structure=s.name, property_type="seal_strength",
                value=f"{p.seal_strength_n15mm:.4g}", unit="N/15mm", test_direction="",
                test_standard="", **ev))
        lib["cost_records"].append(dict(
            structure=s.name, value=f"{p.cost_index_per_m2:.4f}", currency="XXX",
            cost_basis="per_m2", region="synthetic", reference_year="", **ev))
        lib["sustainability_records"].append(dict(
            structure=s.name, recyclability_class=p.recyclability_class,
            recycled_content_percent="0", carbon_footprint_kgco2e_per_kg=f"{p.co2e_kg_per_kg:.3f}",
            lca_boundary="cradle-to-gate (synthetic assumption)", certification="",
            region="synthetic", **ev))

    fev = dict(source_key=SYNTHETIC_SOURCE_FOOD, source_locator="generated",
               verification_status="", notes="SYNTHETIC assumption")
    for c in params.commodities:
        if real.get(c.commodity, {}).get("ph") is None and c.ph_assumed is not None:
            for n in ("ph_min", "ph_max"):
                lib["food_properties"].append(dict(commodity=c.commodity, property_name=n,
                                                   value=f"{c.ph_assumed:g}", unit="pH",
                                                   measurement_temp_c="", **fev))
        lib["food_properties"].append(dict(commodity=c.commodity, property_name="water_activity",
                                           value=f"{c.aw_assumed:g}", unit="aw",
                                           measurement_temp_c="", **fev))
        if c.respiration_ref_mg_kg_h is not None:
            for t in (0.0, 5.0, 10.0, 20.0):
                lib["food_properties"].append(dict(
                    commodity=c.commodity, property_name="respiration_rate",
                    value=f"{respiration_rate(c, t):.3g}", unit="mg CO2/(kg*h)",
                    measurement_temp_c=f"{t:g}", **fev))
    frames = {k: pd.DataFrame(v).reindex(columns=SPECS[k].column_names).astype(object).fillna("")
              for k, v in lib.items()}
    return frames, props


# --- ML scenario tables ---------------------------------------------------------------
def _scenario(rng: np.random.Generator, c: CommodityParams, params: Params) -> tuple:
    structures = [s for s in params.structures if c.category in s.categories]
    while True:
        s = structures[rng.integers(len(structures))]
        atms = [a for a in s.atmospheres if a in ATMOSPHERES_BY_CATEGORY[c.category]]
        if atms:
            break
    atm = atms[rng.integers(len(atms))]
    if atm == "air":
        o2, co2 = 21.0, 0.0
    elif atm == "vacuum":
        o2, co2 = 0.0, 0.0
    else:
        options = list(MAP_GAS[c.category])
        if c.commodity.startswith(("Beef", "Pork")):
            options.append(RED_MEAT_HIGH_O2)
        o2, co2 = options[rng.integers(len(options))]
    temp = c.storage_temps_c[rng.integers(len(c.storage_temps_c))]
    rh_opts = RH_CHOICES[c.category]
    rh = float(rh_opts[rng.integers(len(rh_opts))])
    return s, Storage(temp, rh, atm, float(o2), float(co2))


def _row(c: CommodityParams, s, p: StructureProps, st: Storage, real: dict) -> dict:
    food = real.get(c.commodity, {})
    ph = food.get("ph")
    ph_origin = "real" if ph is not None else "synthetic"
    if ph is None:
        ph = c.ph_assumed
    return dict(
        data_origin="synthetic", generator_version=GENERATOR_VERSION,
        commodity=c.commodity, category=c.category,
        moisture_g100g=food.get("moisture"), fat_g100g=food.get("fat"),
        protein_g100g=food.get("protein"), ph=None if ph is None else round(ph, 2),
        ph_origin=ph_origin if ph is not None else "missing",
        water_activity=c.aw_assumed,
        respiration_rate_mg_kg_h=round(respiration_rate(c, st.temp_c), 3),
        structure=s.name, package_format=s.package_format,
        otr_cm3_m2_day_atm=round(p.otr, 4), wvtr_g_m2_day=round(p.wvtr, 4),
        total_thickness_um=p.total_thickness_um, n_layers=p.n_layers,
        is_multilayer=p.is_multilayer, light_barrier=p.light_barrier,
        atmosphere=st.atmosphere, gas_o2_percent=st.o2_percent, gas_co2_percent=st.co2_percent,
        storage_temp_c=st.temp_c, storage_rh_percent=st.rh_percent)


def _noisy(days: float, group_effect: float, rng: np.random.Generator) -> float:
    value = days * group_effect * math.exp(rng.normal(0.0, ROW_SIGMA))
    return max(0.5, round(value * 2) / 2)


def build_ml_tables(params: Params, props: dict[str, StructureProps], real: dict, seed: int
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    shelf, suit = [], []
    for ci, c in enumerate(params.commodities):
        for g in range(GROUPS_PER_COMMODITY):
            group_id = f"SYN-G{ci:02d}{g}"
            effect = math.exp(rng.normal(0.0, GROUP_SIGMA))
            for _ in range(SHELF_ROWS_PER_GROUP):
                s, st = _scenario(rng, c, params)
                p = props[s.name]
                out = simulate_shelf_life(c, p, st)
                row = _row(c, s, p, st, real)
                row.update(group_id=group_id, shelf_life_days=_noisy(out.shelf_life_days, effect, rng),
                           limiting_mechanism=out.limiting_mechanism)
                shelf.append(row)
            for _ in range(SUIT_ROWS_PER_GROUP):
                s, st = _scenario(rng, c, params)
                p = props[s.name]
                out = simulate_shelf_life(c, p, st)
                simulated = _noisy(out.shelf_life_days, effect, rng)
                target = max(1.0, round(out.shelf_life_days * math.exp(rng.uniform(*TARGET_LOG_RANGE))))
                mode = TRANSPORT_MODES[rng.integers(len(TRANSPORT_MODES))]
                ok, reason = suitability(out, p, mode, target, simulated)
                flipped = bool(rng.random() < LABEL_FLIP_RATE)
                row = _row(c, s, p, st, real)
                row.update(
                    group_id=group_id, tensile_strength_mpa=round(p.tensile_mpa, 2),
                    seal_strength_n15mm=round(p.seal_strength_n15mm or 0.0, 2),
                    is_heat_sealable=p.is_heat_sealable, transport_mode=mode,
                    target_shelf_life_days=target, is_suitable=int(ok != flipped),
                    simulated_shelf_life_days=simulated, failure_reason=reason,
                    label_flipped=flipped)
                suit.append(row)

    def finish(rows: list[dict], features: list[str], target: str) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        df.insert(0, "scenario_id", [f"SYN-{target[:2].upper()}-{i:05d}" for i in range(len(df))])
        diag = [c for c in DIAGNOSTIC_COLUMNS if c in df.columns]
        return df[ID_COLUMNS[:4] + ["commodity", "structure", "ph_origin"]
                  + [f for f in features if f not in ("commodity",)] + [target] + diag]

    return (finish(shelf, SHELF_LIFE_FEATURES, SHELF_LIFE_TARGET),
            finish(suit, SUITABILITY_FEATURES, SUITABILITY_TARGET))


# --- write ---------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_all(out_dir: Path = DEFAULT_OUT, seed: int = 42,
                 curated_dir: Path = CURATED, params: Params | None = None) -> dict:
    params = params or load_params()
    real = real_food_features(curated_dir)
    library, props = build_library(params, real, curated_dir)
    shelf, suit = build_ml_tables(params, props, real, seed)

    (out_dir / "library").mkdir(parents=True, exist_ok=True)
    (out_dir / "ml").mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for name, df in library.items():
        path = out_dir / "library" / f"{name}.csv"
        df.to_csv(path, index=False, lineterminator="\n")
        written[f"library/{name}.csv"] = path
    for name, df in (("SYNTHETIC_shelf_life_scenarios", shelf),
                     ("SYNTHETIC_suitability_scenarios", suit)):
        path = out_dir / "ml" / f"{name}.csv"
        df.to_csv(path, index=False, lineterminator="\n")
        written[f"ml/{name}.csv"] = path

    manifest = {
        "notice": "SYNTHETIC DATA - generated for demonstration; not measurements or evidence.",
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "files": {k: {"rows": int(sum(1 for _ in open(p, encoding="utf-8")) - 1),
                      "sha256": _sha256(p)} for k, p in sorted(written.items())},
        "suitability_positive_rate": round(float(suit["is_suitable"].mean()), 4),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
