# ADR 006: Model comparison, selection and evaluation protocol

**Status:** Accepted (Phase 3, 2026-12-10).

## Context
CLAUDE.md specifies Random Forest for both tasks, to be compared with alternatives and with naive
baselines under leakage-safe validation. Only synthetic demonstration data exists (ADR 005).

## Decision
- **Candidates.**
  - Suitability: majority-class baseline, Decision Tree, Random Forest, XGBoost.
  - Shelf life: mean baseline, per-category-median baseline, Linear Regression, Random Forest,
    XGBoost.
- **Target transform.** Shelf life is modelled as ln(days). It spans 0.5 to about 900 days, so
  relative errors matter more than absolute ones.
- **Validation.**
  - 20 % of simulated study groups are held out once (GroupShuffleSplit).
  - Small grids are tuned with GroupKFold(5) on the rest.
  - Preprocessing is fitted inside each fold's pipeline.
  - The test groups are never used for tuning or selection.
- **Selection metric.** CV ROC-AUC (classifier) and CV MAE of ln(days) (regressor).
- **Selection rule.** Choose the best mean CV score. Keep Random Forest if it is within one CV
  standard deviation of the best, because it is the specified model and is simpler to explain.
  Baselines are never selectable, and the selected model must beat the best baseline.
- **Extra checks.**
  - Leave-one-commodity-out: generalisation to an unseen food.
  - Empirical coverage of the RF tree-spread band.
  - Permutation importance and partial dependence on held-out groups.
- **Persistence.** `artifacts/models/DEMO-*`, with metadata that includes:
  - the features and the training-data SHA-256;
  - the CV scheme and all metrics;
  - the training domain and the library versions;
  - `is_validated = false`.

  The registry refuses to mark non-real models validated.
- **Hybrid agreement rule.** A candidate is recommended only if the classifier gives
  P ≥ 0.5 **and** the regressor's predicted shelf life meets the target. Disagreements are shown
  separately. This is the conservative choice for a food-safety-adjacent tool.

## Outcome (seed 42, synthetic data)
- **Suitability:** XGBoost was selected (CV ROC-AUC 0.875 ± 0.009). RF scored 0.863, outside one SD.
- **Shelf life:** RF was kept (CV MAE ln 0.184 ± 0.014). XGBoost scored 0.173, within one SD.
- **Baselines:** both selected models beat them by a wide margin.
- **Unseen foods:** shelf-life error roughly quadruples for an unseen commodity, which is a known
  limitation, so unseen commodities are flagged out of domain.
- See `docs/ml/model_report.md`. All of these numbers describe agreement with the simulator,
  **not** real-world accuracy.

## Consequences
- The real training path (`--mode real`) shares this protocol, but it refuses to run until at least
  100 verified rows from 15 studies exist.
- SHAP was not added, to avoid a heavy dependency. Permutation importance and partial dependence
  cover global explanations, and the score breakdown plus rule trace cover local ones.
