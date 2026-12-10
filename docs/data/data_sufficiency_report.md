# Data sufficiency report

Generated 2026-12-10 by `scripts/data_report.py` from `data/curated/`.
Only **verified, non-synthetic** rows count toward sufficiency. Thresholds (at least 15 independent studies and at least 100 rows) are planning guidelines, not scientific rules.

## Table row counts (all rows)

| Table | Rows | Verified |
|---|---|---|
| sources | 5 | - |
| commodities | 18 | - |
| food_properties | 168 | 0 |
| materials | 12 | - |
| structures | 16 | - |
| structure_layers | 25 | - |
| barrier_properties | 28 | 0 |
| mechanical_properties | 27 | 0 |
| cost_records | 14 | 0 |
| sustainability_records | 14 | 0 |
| studies | 1 | - |
| shelf_life_experiments | 6 | 0 |
| suitability_labels | 0 | - |

## Shelf-life experiments by category (ML-2 training data)

| Category | Commodities | Studies (verified) | Rows (all) | Rows (verified) | Censored (verified) | Endpoint types | Verdict |
|---|---|---|---|---|---|---|---|
| chilled_meat_poultry | 0 | 0 | 6 | 0 | 0 | - | INSUFFICIENT |
| dairy_cheese | 0 | 0 | 0 | 0 | 0 | - | INSUFFICIENT |
| dry_snacks | 0 | 0 | 0 | 0 | 0 | - | INSUFFICIENT |
| fresh_fruits_vegetables | 0 | 0 | 0 | 0 | 0 | - | INSUFFICIENT |

**Overall (pooled):** 0 verified studies, 0 verified rows, so pooled modelling is **NOT yet supported**.

## Suitability labels (ML-1 training data)

| Label basis | Rows (all) | Verified | Suitable / Not suitable (verified) | Used for training by default |
|---|---|---|---|---|
| published_statement | 0 | 0 | 0 / 0 | yes |
| experimental | 0 | 0 | 0 / 0 | yes |
| specification_derived | 0 | 0 | 0 / 0 | no (sensitivity analysis only) |
| expert_review | 0 | 0 | 0 / 0 | yes |

## SYNTHETIC data (demonstration only; never counted above)

| Table | Synthetic rows | Real rows |
|---|---|---|
| food_properties | 58 | 110 |
| materials | 11 | 1 |
| barrier_properties | 28 | 0 |
| mechanical_properties | 27 | 0 |
| cost_records | 14 | 0 |
| sustainability_records | 14 | 0 |
| studies | 0 | 1 |

Generator v1.0.0, seed 42.

**SYNTHETIC_shelf_life_scenarios**: 2160 rows, 108 simulated groups, origin ['synthetic'].
Shelf life (days) median by category: chilled_meat_poultry 7, dairy_cheese 14, dry_snacks 27.75, fresh_fruits_vegetables 8.

**SYNTHETIC_suitability_scenarios**: 2700 rows, 108 simulated groups, origin ['synthetic'].
Positive (suitable) rate: 43.8%.

Synthetic-trained model metrics show only that a model can learn the simulator. They are **not** evidence of real-world accuracy.

## Validation

Errors: 0, warnings: 0.
