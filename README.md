# AI-Based Intelligent Food Packaging Material Recommendation System

A decision-support system that recommends food packaging materials and structures. It combines a
food-science rule engine, two ML models (suitability classification and shelf-life regression)
and a transparent multi-criteria optimizer. Outputs are decision support, **not** regulatory or
food-safety certification.

**Status:** Phase 3 (intelligence engine) of 4 implemented. See `CLAUDE.md` for the phase plan and rules.
Runs fully locally: SQLite database file, local datasets, no server needed.

**Data:** real reference data (USDA FDC composition, FDA pH, one published shelf-life study) plus
**clearly labelled synthetic** packaging and scenario data for demonstrating the ML pipeline
(`data/synthetic/`, ADR 005). Synthetic-trained model scores are not real-world accuracy.

## Repository layout

```
backend/            Python package `packrec` (src layout), Alembic migrations, tests
config/             rules (rules.yaml) and illustrative weight profiles (weights/*.json)
data/               raw / interim / processed / demo (synthetic, NOT for training)
docs/               architecture, database design, ADRs, data docs, ML model report (docs/ml/)
artifacts/models/   Trained model files (gitignored)
scripts/            CLI entry points
frontend/           React + TypeScript (Phase 4)
```

## Setup (Windows, Git Bash)

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e "backend[dev]"
# optional: cp .env.example .env   (default DB is data/packrec.db)
```

## Data pipeline

```bash
.venv/Scripts/python.exe scripts/ingest.py --validate-only   # check data/curated/*.csv
.venv/Scripts/python.exe scripts/generate_synthetic.py      # regenerate SYNTHETIC demo data
.venv/Scripts/python.exe scripts/ingest.py --reset           # rebuild data/packrec.db (real + synthetic library)
.venv/Scripts/python.exe scripts/data_report.py              # sufficiency report
```

See `docs/data/obtaining_data.md` to re-download the raw sources.

## Models and recommendations (Phase 3)

```bash
.venv/Scripts/python.exe scripts/train_models.py --mode demo-synthetic   # DEMO models + docs/ml/model_report.md (~1 min)
.venv/Scripts/python.exe scripts/train_models.py --mode real             # refuses: real data insufficient
.venv/Scripts/python.exe scripts/recommend.py --list
.venv/Scripts/python.exe scripts/recommend.py --commodity "Chicken breast (skinless)" \
    --temp 4 --rh 85 --transport regional --target 10 [--profile cost_first] [--json]
```

DEMO models are trained only on synthetic data and are **not validated**: their scores show
agreement with the simulator, not real-world accuracy (ADR 005, ADR 006).

## Run tests

```bash
cd backend
../.venv/Scripts/python.exe -m pytest -q
```

## Database migrations

```bash
cd backend
DATABASE_URL="postgresql+psycopg://u:p@localhost/x" ../.venv/Scripts/alembic.exe upgrade head --sql   # print PostgreSQL DDL (no server needed)
../.venv/Scripts/alembic.exe upgrade head         # apply to the configured DB (SQLite by default)
```

## Documentation

- `docs/architecture.md`: components, data flow, interfaces, open decisions
- `docs/database.md`: ERD and integrity rules
- `docs/decisions/`: Architecture Decision Records
- `docs/data/`: data dictionary, search log, obtaining data, sufficiency report, synthetic data
- `docs/ml/model_report.md`: model comparison, selection, explainability, limitations
