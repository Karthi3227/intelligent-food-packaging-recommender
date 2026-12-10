# Database design

Source of truth: `backend/src/packrec/db/models.py`. Migrations live in `backend/migrations/`.

## Entity–relationship diagram

```mermaid
erDiagram
    SOURCE ||--o{ FOOD_PROPERTY : "evidences"
    SOURCE ||--o{ BARRIER_PROPERTY : "evidences"
    SOURCE ||--o{ MECHANICAL_PROPERTY : "evidences"
    SOURCE ||--o{ COST_RECORD : "evidences"
    SOURCE ||--o{ SUSTAINABILITY_RECORD : "evidences"
    SOURCE ||--o{ STUDY : "publishes"
    SOURCE ||--o{ SUITABILITY_LABEL : "evidences"

    FOOD_COMMODITY ||--o{ FOOD_PROPERTY : has
    PACKAGING_STRUCTURE ||--o{ STRUCTURE_LAYER : "made of"
    PACKAGING_MATERIAL ||--o{ STRUCTURE_LAYER : "used in"
    PACKAGING_STRUCTURE ||--o{ BARRIER_PROPERTY : has
    PACKAGING_STRUCTURE ||--o{ MECHANICAL_PROPERTY : has
    PACKAGING_STRUCTURE ||--o{ COST_RECORD : has
    PACKAGING_STRUCTURE ||--o{ SUSTAINABILITY_RECORD : has

    STUDY ||--o{ SHELF_LIFE_EXPERIMENT : contains
    FOOD_COMMODITY ||--o{ SHELF_LIFE_EXPERIMENT : "tested in"
    PACKAGING_STRUCTURE ||--o{ SHELF_LIFE_EXPERIMENT : "tested in"
    SHELF_LIFE_EXPERIMENT |o--o{ SUITABILITY_LABEL : "derives"
    FOOD_COMMODITY ||--o{ SUITABILITY_LABEL : labelled
    PACKAGING_STRUCTURE ||--o{ SUITABILITY_LABEL : labelled

    WEIGHT_PROFILE |o--o{ RECOMMENDATION_REQUEST : "used by"
    MODEL_VERSION |o--o{ RECOMMENDATION_REQUEST : "used by"
    RECOMMENDATION_REQUEST ||--o{ RECOMMENDATION_RESULT : produces
    PACKAGING_STRUCTURE ||--o{ RECOMMENDATION_RESULT : "ranked in"
```

## Table groups

| Group | Tables | Purpose |
|---|---|---|
| Provenance | `source` | Every measured value cites one. `is_synthetic` marks demo data that training must refuse. |
| Food | `food_commodity`, `food_property` | Long format: one row per property per source per condition. |
| Packaging | `packaging_material`, `packaging_structure`, `structure_layer` | A *structure* (e.g. PET12/ALU9/LDPE50) is what gets recommended. Layers link it to materials, many-to-many. |
| Performance | `barrier_property`, `mechanical_property` | Raw value + original unit + **test conditions** (temperature, RH, thickness, standard). |
| Economics / environment | `cost_record`, `sustainability_record` | Region- and year-specific. A carbon footprint needs an LCA boundary. |
| ML training data | `study`, `shelf_life_experiment`, `suitability_label` | `study.id` is the CV grouping key. Censoring flag. Label basis + criteria. |
| Registry / config | `model_version`, `weight_profile` | Models default to `is_validated = false`. Weights default to `is_illustrative = true`. |
| Audit | `recommendation_request`, `recommendation_result` | Reproduce any recommendation: inputs + rule/model/weight versions. |

## Integrity rules enforced in the database

- CHECK constraints on controlled vocabularies, % ranges (0–100), non-negative values and thickness > 0.
- `suitability_label`: `expert_review` requires `reviewer`, and `experimental` requires a linked experiment.
- `sustainability_record`: a carbon footprint requires `lca_boundary`.
- `recommendation_result`: infeasible candidates cannot have a rank.
- `structure_layer`: layer order is unique within a structure.

## Phase 2 additions (migration `c3f1a9d4e210`, additive)

- `source_locator` and `verification_status` (`extracted` / `verified` / `rejected`) on all evidence tables.
- `shelf_life_experiment`: `experiment_key` (unique), `shelf_life_derivation`
  (`reported` / `derived_threshold`), `derivation_note`. A derived value requires the note.
- `suitability_label`: `evidence_quote` (required for `published_statement`), plus a new basis
  `specification_derived`.
- `packaging_structure.is_multilayer` is nullable: NULL means "not reported by the source".

## Deliberate choices

- **Strings + CHECK instead of native ENUM types.** Adding a category is a simple migration, and
  the schema also runs on SQLite for fast unit tests.
- **`food_property.property_name` has no CHECK.** The vocabulary will grow during Phase 2. It is
  validated in preprocessing instead.
- **Original units are stored.** Unit normalization is a Phase 2 preprocessing step, so the
  source value is always recoverable.
- **Rules are not stored in the DB.** They are version-controlled YAML (Phase 5). Requests record
  `rule_set_version`.
