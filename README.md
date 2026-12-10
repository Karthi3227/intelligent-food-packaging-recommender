# AI-Based Intelligent Food Packaging Material Recommendation System

A decision-support system that recommends food packaging materials and structures. It combines a
food-science rule engine, two ML models (suitability classification and shelf-life regression)
and a transparent multi-criteria optimizer. Outputs are decision support, **not** regulatory or
food-safety certification.

**Status:** Phase 2 (data) of 8, in progress. See `CLAUDE.md` for the phase plan and project rules.
Runs fully locally: SQLite database file, local datasets, no server needed.

## Repository layout

```
backend/            Python package `packrec` (src layout), Alembic migrations, tests
config/             Rule and weight-profile YAML (Phase 5)
data/               raw / interim / processed / demo (synthetic, NOT for training)
docs/               architecture, database design, ADRs, model cards
notebooks/          EDA and model comparison (Phases 3–4)
artifacts/models/   Trained model files (gitignored)
scripts/            CLI entry points
frontend/           React + TypeScript (Phase 7)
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
.venv/Scripts/python.exe scripts/ingest.py --reset           # rebuild data/packrec.db
.venv/Scripts/python.exe scripts/data_report.py              # sufficiency report
```

See `docs/data/obtaining_data.md` to re-download the raw sources.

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
- `docs/data/`: data dictionary, search log, obtaining data, sufficiency report
