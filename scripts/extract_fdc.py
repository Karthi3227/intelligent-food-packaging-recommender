"""Extract proximate composition from USDA FoodData Central SR Legacy into curated CSVs.

Deterministic: the same inputs always give the same output. It reads
``data/mappings/fdc_commodity_map.csv`` (commodity -> fdc_id, reviewed by a human) and the
SR Legacy CSVs in ``data/raw/fdc_sr_legacy/`` (see docs/data/obtaining_data.md). It then:

* adds missing commodities to ``data/curated/commodities.csv`` (existing rows are kept)
* replaces only this source's rows in ``data/curated/food_properties.csv``
* ensures the source row exists in ``data/curated/sources.csv``

Each row's ``verification_status`` is copied from the mapping file. A person verifies the
commodity -> FDC item mapping. The numbers themselves come straight from the official file.

Usage (repo root): .venv/Scripts/python.exe scripts/extract_fdc.py
"""

from __future__ import annotations

import pandas as pd

from packrec.core.settings import REPO_ROOT
from packrec.data.specs import SPECS

SOURCE_KEY = "usda-fdc-sr-legacy-2018"
SOURCE_ROW = {
    "source_key": SOURCE_KEY,
    "source_type": "database",
    "citation": ("U.S. Department of Agriculture, Agricultural Research Service. FoodData "
                 "Central: SR Legacy (April 2018 release). fdc.nal.usda.gov."),
    "doi": "",
    "url": "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_csv_2018-04.zip",
    "license": "CC0 1.0 (public domain), per https://fdc.nal.usda.gov/api-guide/ 'Licensing'",
    "accessed_on": "2026-12-10",
    "reliability_tier": "1",
    "is_synthetic": "false",
    "redistributable": "yes",
    "notes": "Final SR release (frozen). Zip SHA-256 b80817294b8850530aaedf2e515c02593b1824f763a0ff356e5c2081643e6fd0",
}
# FDC nutrient id -> our property name. All are amounts per 100 g edible portion (unit G).
NUTRIENTS = {1051: "moisture", 1004: "fat", 1003: "protein", 1005: "carbohydrate", 1007: "ash"}

RAW = REPO_ROOT / "data" / "raw" / "fdc_sr_legacy"
CURATED = REPO_ROOT / "data" / "curated"
MAPPING = REPO_ROOT / "data" / "mappings" / "fdc_commodity_map.csv"


def _read(name: str) -> pd.DataFrame:
    path = CURATED / f"{name}.csv"
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _write(name: str, df: pd.DataFrame) -> None:
    df[SPECS[name].column_names].to_csv(CURATED / f"{name}.csv", index=False, encoding="utf-8")


def main() -> int:
    mapping = pd.read_csv(MAPPING, dtype=str, keep_default_na=False)
    food = pd.read_csv(RAW / "extracted_food.csv", dtype={"fdc_id": str})
    fn = pd.read_csv(RAW / "extracted_food_nutrient.csv", dtype={"fdc_id": str})
    nutrient = pd.read_csv(RAW / "extracted_nutrient.csv")

    # Guard against a wrong mapping: the description must match the official one exactly.
    merged = mapping.merge(food[["fdc_id", "description"]], on="fdc_id", how="left")
    bad = merged[merged["description"] != merged["fdc_description"]]
    if not bad.empty:
        raise SystemExit(f"mapping/description mismatch:\n{bad[['commodity', 'fdc_id']]}")

    unit_of = dict(zip(nutrient["id"], nutrient["unit_name"]))
    assert all(unit_of[n] == "G" for n in NUTRIENTS), "unexpected nutrient units"

    sub = fn[fn["fdc_id"].isin(mapping["fdc_id"]) & fn["nutrient_id"].isin(NUTRIENTS)]
    rows = []
    for _, m in mapping.iterrows():
        values = sub[sub["fdc_id"] == m["fdc_id"]].set_index("nutrient_id")["amount"]
        for nid, prop in NUTRIENTS.items():
            if nid not in values.index:
                print(f"  note: {m['commodity']}: no value for {prop}; left absent (not imputed)")
                continue
            rows.append({
                "commodity": m["commodity"], "property_name": prop,
                "value": f"{float(values[nid]):g}", "unit": "g/100g", "measurement_temp_c": "",
                "source_key": SOURCE_KEY,
                "source_locator": f"fdc_id {m['fdc_id']}; nutrient_id {nid}",
                "verification_status": m["verification_status"], "notes": "",
            })

    props = _read("food_properties")
    props = props[props["source_key"] != SOURCE_KEY]
    _write("food_properties", pd.concat([props, pd.DataFrame(rows)], ignore_index=True))

    commodities = _read("commodities")
    new = mapping[~mapping["commodity"].isin(commodities["name"])]
    add = pd.DataFrame({"name": new["commodity"], "category": new["category"],
                        "perishability_class": "", "description": new["fdc_description"]})
    _write("commodities", pd.concat([commodities, add], ignore_index=True))

    sources = _read("sources")
    if SOURCE_KEY not in set(sources["source_key"]):
        sources = pd.concat([sources, pd.DataFrame([SOURCE_ROW])], ignore_index=True)
        _write("sources", sources)

    print(f"food_properties: {len(rows)} rows from {len(mapping)} commodities; "
          f"commodities added: {len(add)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
