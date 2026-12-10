# AI-Based Intelligent Food Packaging Material Recommendation System

A decision-support system that recommends food packaging materials and structures. It combines a
food-science rule engine, two ML models (suitability classification and shelf-life regression)
and a transparent multi-criteria optimizer. Outputs are decision support, **not** regulatory or
food-safety certification.

**Status:** Phase 1 (foundation) of 8. See `CLAUDE.md` for the phase plan and project rules.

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
.venv/Scripts/python.exe -m pip install -e backend
cp .env.example .env          # then edit DATABASE_URL
```

## Run tests

```bash
cd backend
../.venv/Scripts/python.exe -m unittest discover -s tests -t . -v
```

## Database migrations

```bash
cd backend
../.venv/Scripts/alembic.exe upgrade head --sql   # print PostgreSQL DDL (no DB needed)
../.venv/Scripts/alembic.exe upgrade head         # apply (needs PostgreSQL + a driver)
```

## Documentation

- `docs/architecture.md`: components, data flow, interfaces, open decisions
- `docs/database.md`: ERD and integrity rules
- `docs/decisions/`: Architecture Decision Records
