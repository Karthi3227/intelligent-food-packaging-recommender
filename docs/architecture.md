# Architecture

## Request flow

```
User input (commodity, storage, transport, target shelf life, weight profile)
   │
   ▼
Recommendation orchestrator (Phase 5)
   1. Context builder: commodity properties + candidate structures (DB via repositories)
   2. Rule engine: hard constraints → feasible set + rejected (with rule IDs and reasons)
                   soft rules → warnings
   3. Feature builder: the same module used in training → one row per feasible candidate
   4. ML-1 suitability classifier → P(suitable) + applicability-domain flag
   5. ML-2 shelf-life regressor   → predicted days + applicability-domain flag
   6. Optimizer: normalize objectives → weighted score → ranking (Pareto strategy later)
   7. Explanation builder: rules fired, score breakdown, evidence, limitations, versions
   │
   ▼
FastAPI (Phase 6) → React dashboard (Phase 7); each request is audited in recommendation_request/_result
```

## Layering rules

| Layer | Package | May depend on | Must not |
|---|---|---|---|
| Config | `packrec.core` | stdlib | anything else in packrec |
| Persistence | `packrec.db` | core, SQLAlchemy | rules / models / optimizer |
| Data processing | `packrec.data` (Phase 2) | core | API |
| Features | `packrec.features` (Phase 4) | core | DB |
| ML | `packrec.models` (Phase 4) | features | DB, API |
| Rules | `packrec.rules` (Phase 5) | core, YAML config | DB, ML |
| Optimization | `packrec.optimization` (Phase 5) | core | DB, ML |
| Orchestration | `packrec.recommendation` (Phase 5) | all of the above | HTTP concerns |
| API | `packrec.api` (Phase 6) | recommendation, db | business logic |

The rule engine, the ML models and the optimizer are **pure**: they take plain objects in and give
results out. This keeps them unit-testable and replaceable.

## Component interfaces (planned for Phase 5; signatures may be refined)

```python
RuleEngine.evaluate(ctx: FoodContext, cands: list[Candidate]) -> list[RuleOutcome]
SuitabilityModel.predict(rows: DataFrame) -> list[SuitabilityResult]   # prob, domain_flag
ShelfLifeModel.predict(rows: DataFrame) -> list[ShelfLifeResult]       # days, domain_flag
Optimizer.rank(options: list[ScoredOption], weights: WeightProfile) -> RankingResult
```

## ML workflow (Phase 4)

Training: validated tables, with synthetic sources refused → shared feature builder → sklearn Pipeline
(preprocessing fitted inside CV) → GroupKFold / LeaveOneGroupOut by `study_id` → baselines vs
DT/RF/XGB (classifier) and LinReg/RF/XGB (regressor) → persist pipeline + metadata → model card.

Inference: load the pipeline → same feature builder → predict → applicability-domain check.
If a model is not validated (`model_version.is_validated = false`), its outputs are shown as
low-confidence, and the system can still rank using rules + cost + sustainability.

## Open decisions (to settle before the phase that needs them)

| ID | Decision | Needed by |
|---|---|---|
| D5 | Suitability-label strategy (experiment-derived vs published vs expert-reviewed) | Phase 2 |
| D6 | Initial commodity scope (a few categories in depth vs broad) | Phase 2 |
| D7 | Objective normalization (in-set min-max vs fixed reference ranges); capping shelf life at target | Phase 5 |
| D8 | Named domain-expert reviewer (e.g. faculty guide) | Phase 2 |
| D9 | Whether raw source extracts are committed to Git (licensing) | Phase 2 |
| D10 | DB driver (psycopg) and test runner (pytest) | When live PostgreSQL is used |
