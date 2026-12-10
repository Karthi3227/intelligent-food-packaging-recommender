# Data dictionary

The **authoritative column definitions** are code: `backend/src/packrec/data/specs.py`
(types, required fields, allowed values, ranges) and `backend/src/packrec/data/vocab.py`
(vocabularies, canonical units). Empty templates for each table are in `data/templates/`.

## Files

| File | One row per | Natural key |
|---|---|---|
| `data/curated/sources.csv` | citable source | `source_key` |
| `commodities.csv` | food commodity | `name` |
| `food_properties.csv` | property value per commodity per source per condition | (none) |
| `materials.csv` | base packaging material | `name` |
| `structures.csv` | recommendable packaging structure | `name` |
| `structure_layers.csv` | layer of a structure (1 = outermost) | `structure` + `layer_order` |
| `barrier_properties.csv` | OTR / WVTR / CO2TR measurement | (none) |
| `mechanical_properties.csv` | mechanical / seal measurement | (none) |
| `cost_records.csv` | cost observation | (none) |
| `sustainability_records.csv` | recyclability / footprint record | (none) |
| `studies.csv` | shelf-life study (the CV grouping unit) | `study_key` |
| `shelf_life_experiments.csv` | one observed treatment arm | `experiment_key` |
| `suitability_labels.csv` | evidence-based suitability label | (none) |
| `data/mappings/fdc_commodity_map.csv` | commodity → FDC item (human-reviewed) | `commodity` |
| `data/synthetic/library/*.csv` | **SYNTHETIC** rows in the same formats (`SYN ` prefix) | as above |
| `data/synthetic/ml/SYNTHETIC_*.csv` | **SYNTHETIC** ML scenario (see `docs/data/synthetic_data.md`) | `scenario_id` |

**Origin rule:** `data/curated/` = real only, `data/synthetic/` = synthetic only (`check_origin`).

## Conventions

- **Blank = not reported.** Never write 0 or a guess for missing values. For example, `is_multilayer`
  blank means the source does not say.
- **Units.** Food properties are curated in canonical units (`g/100g`, `pH`, `aw`,
  `mg CO2/(kg*h)`, ...). Barrier and mechanical values keep the source's original unit, which
  must be convertible (`packrec.data.units`).
- **Barrier values** need `test_temp_c`. WVTR also needs `test_rh_percent`; for OTR, missing RH is a
  warning.
- **`verification_status`:**
  - `extracted` (default): drafted, not yet checked;
  - `verified`: a human checked it against the source;
  - `rejected`: kept for traceability, never used.
- **`shelf_life_derivation`:** `reported` (stated by authors) or `derived_threshold`.
  A derived value requires a `derivation_note` naming the threshold and its source.
- **`is_censored = true`:** the study ended before the endpoint, so the true shelf life is at least the value.
- **`source_locator`:** where in the source the value is (e.g. `Section 3.7`, `p. 6, item "Romaine"`).

## Canonical units (barrier)

| Quantity | Canonical | Accepted examples |
|---|---|---|
| OTR, CO2TR | cm3/(m2·day·atm) | cc/(m²·24h·atm), cm3/(m2*day*bar), cc/(100in2*day*atm) |
| WVTR | g/(m2·day) | g/m2/day, g/(100in2*day) |
| thickness | µm | mm, nm, mil |
