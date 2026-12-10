# CLAUDE.md — AI-Based Intelligent Food Packaging Material Recommendation System

Project-wide instructions for Claude Code. Read fully before any work in this repository.

## 1. Project summary

A decision-support application that recommends food packaging materials/structures for a food
commodity, given food properties, storage, transport, desired shelf life, packaging performance,
cost and sustainability. It is a **hybrid system**:

1. **Food-science rule engine**: hard constraints filter candidates. It is deterministic, versioned and cited.
2. **ML Model 1, suitability classifier**: Random Forest. Compare against Decision Tree and XGBoost.
3. **ML Model 2, shelf-life regressor**: Random Forest. Compare against Linear Regression and XGBoost.
4. **Optimization engine**: transparent weighted scoring after normalization, applied after the hard
   constraints. It is an algorithm, *not* an ML model. It must be designed so that Pareto/NSGA-II can be added later.
5. **Material database**: structured, sourced packaging data (PostgreSQL).
6. **Recommendation output**: the top option, alternatives, suitability, predicted shelf life, cost and
   sustainability comparison, an explanation, evidence and limitations.

Stack: Python, Pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Jupyter, FastAPI, PostgreSQL,
React + TypeScript, Git/GitHub.

## 2. Phase discipline (mandatory)

**Reduced to four phases by user decision (2026-12-10):**

| Phase | Scope |
|---|---|
| 1 | Foundation: requirements, architecture, repo structure, database design (**done**) |
| 2 | Data engineering and dataset preparation: real + clearly labelled synthetic data (**in progress**) |
| 3 | ML models (RF classifier + RF regressor, with comparisons), EDA as needed, rule engine, recommendation engine, optimization |
| 4 | FastAPI, React frontend, integration, testing, local run scripts, documentation |

- Work **only** on the currently approved phase. Do not skip phases or implement future phases early.
- Before implementing each phase, explain: the objective, design/architecture, tools/algorithms, the files
  to create, and the implementation plan. **Then wait for approval.**
- After implementing, explain: the key code, how modules communicate, the decisions made, how to run and test,
  limitations/improvements, and a short interview-oriented learning summary.
- The user is an AIML student building this for internships. Explanations should teach, not just report.

**Current status (2026-12-10):** Phase 1 committed (`dd29eb3`). Phase 2 (real reference data,
meat pilot, synthetic data) committed (`6477a03`, `b5f4bf7`) and pushed to GitHub `origin/main`
(Karthi3227/intelligent-food-packaging-recommender, public). Phase 3 plan approved and implemented
(`packrec.features/ml/rules/optimization/recommendation`, ADR 006/007, `docs/ml/model_report.md`).
It is awaiting review and commit approval. Next: Phase 4 (FastAPI, React, integration) needs a plan
and approval first.

**Scope (user decision):** a portfolio project. A **locally running** full-stack app demonstrated on a
laptop. No cloud hosting or production infrastructure. Use local datasets and locally saved models,
and prefer simple, reliable local tools. Phase 4 means "local run scripts + docs", not online deployment.

**Approved data decisions (2026-12-10):**
- D5 labels: published experimental studies and validated specifications are primary. Expert/rule-derived
  labels are allowed only as a clearly separate basis. Never fabricate. Report insufficiency.
- D6 scope: fresh fruits & vegetables, chilled meat & poultry, dairy & cheese, dry snacks. Choose
  commodities by real data availability, not forced coverage.
- D8: no named expert reviewer. Expert review is not a dependency; it is a future improvement.
- D9: main raw datasets stay local (gitignored). Commit only small licence-permitting samples + data
  docs + instructions for obtaining data. Never commit DBs, large or restricted data, or secrets.
- Do not discard or rewrite existing migrations without explaining the impact and getting approval.

**Environment facts:**
- Python 3.14 venv at `.venv/`. Approved deps: SQLAlchemy, Alembic, pandas, pytest, and for
  Phase 3: scikit-learn, xgboost, matplotlib, PyYAML. Not approved: psycopg, pydantic-settings, SHAP.
- Models: `scripts/train_models.py --mode demo-synthetic` → `artifacts/models/DEMO-*` (gitignored).
- Tests: `cd backend && ../.venv/Scripts/python.exe -m pytest -q`
- Database: **SQLite** `data/packrec.db` (ADR 004), rebuilt from `data/curated/` by
  `scripts/ingest.py --reset`. The schema stays PostgreSQL-compatible.
- Data workflow: AI-drafted rows are `extracted`. Only the user marks rows `verified`, and only verified,
  non-synthetic rows count for training. Never resolve in-paper conflicts silently; record them in `notes`.

## 3. Scientific integrity rules (non-negotiable)

- **Never fabricate data, labels, shelf-life values, sources or model metrics.**
- Synthetic data is allowed for software demos, tests and an **explicitly configured demonstration-
  training workflow** (user decision, 2026-12-10). It must be labelled synthetic in its source,
  filename/metadata and outputs. The **real** training path must keep refusing synthetic rows. Synthetic and
  real records are **never silently mixed**. Synthetic-trained models are marked as demo, unvalidated,
  and their metrics are never presented as real-world accuracy.
- Suitability labels must come from validated experiments, published evidence, or documented
  expert-reviewed criteria (record the reviewer and the criteria). Labels must **not** be generated by the same
  rules the rule engine uses to filter, because that is circular.
- Every shelf-life record must state its shelf-life definition/endpoint (microbial limit, sensory,
  quality attribute), its measurement method, storage conditions and source. Record censoring (study ended
  before the endpoint was reached).
- Keep provenance for every value: source, units, test conditions (e.g. OTR at 23 °C/0 % RH, WVTR
  at 38 °C/90 % RH, thickness), study ID and batch ID.
- Prevent leakage: use group-based validation (GroupKFold / LeaveOneGroupOut by study or batch).
  Fit preprocessing inside CV pipelines only. Never tune on the test fold.
- Always compare against a naive baseline (majority class / mean predictor).
- If the data is insufficient, **say so explicitly**. Do not present weak models as validated.
- Optimization weights are configurable and documented. Never present illustrative weights as
  scientifically validated.
- Outputs are decision support, not regulatory/food-safety certification. State this in the UI and docs.

## 4. Architecture rules

- Keep responsibilities separate: data processing, feature building, ML training, inference,
  rule evaluation, optimization, recommendation orchestration, API, frontend.
- Rules live in version-controlled config (YAML) with an ID, rationale, severity (hard/soft) and source.
  They are kept separate from ML code.
- Rules, models and the optimizer are pure components: **no DB access inside them**. The orchestrator
  fetches data through repositories and passes plain objects in.
- Training and inference share one feature-building module (avoid train/serve skew).
- Persisted models carry metadata: feature list, training-data hash, CV scheme, metrics, library versions.
- Inference flags out-of-domain inputs (unseen commodity/material, feature values outside training range).
- The optimizer exposes a common interface so a Pareto/NSGA-II strategy can replace weighted sum.

## 5. Engineering rules

- Inspect existing files before modifying them. Preserve working code. Never overwrite user work
  without permission.
- Never commit or expose secrets. Use `.env` (gitignored) plus `.env.example`.
- Don't install unnecessary libraries. Justify any new dependency and get approval.
- Write readable, modular, typed Python (type hints) and TypeScript.
- Add tests for important functionality (pytest; frontend tests in Phase 7). Run them after
  implementation and **report actual results**. Never claim untested functionality works.

## 6. Git workflow

- Inspect `git status` before changes. Never discard or overwrite existing user changes.
- Phase-based, meaningful commits (e.g. `phase-2: add OTR/WVTR unit normalization`).
- Before each commit: run the relevant tests and inspect the diff. **Ask for approval before committing.**
- **Never push** to a remote unless explicitly approved. Use the configured Git identity. Never
  fabricate history.
