# ADR 004: SQLite for the local MVP, PostgreSQL-compatible schema

**Status:** Accepted (Phase 2, 2026-12-10; approval P1). Amends ADR 002.

## Context
The project is a locally demonstrated portfolio application (user scope decision). PostgreSQL
and Docker are not installed. The Phase 1 schema uses only portable types and constraints,
and its migration was already tested on SQLite.

## Decision
- The default `DATABASE_URL` is `sqlite:///data/packrec.db`. A relative path resolves against the
  repo root. The DB file is gitignored and rebuilt from `data/curated/` by `scripts/ingest.py --reset`.
- SQLite foreign keys are enabled on every connection (`packrec.db.session.make_engine`).
- No existing migration was rewritten. The Phase 2 migration is additive and uses
  `batch_alter_table`, so it runs on SQLite and PostgreSQL.
- PostgreSQL compatibility is kept by the offline PG DDL test. A PG URL in `.env` still works
  once a server and driver are installed.

## Consequences
- No database server or driver to install. The demo DB is a single resettable file.
- SQLite is loosely typed, so type safety relies on the validation layer (`packrec.data.validation`)
  plus CHECK constraints.
- Single writer. That is fine for one local user. It is not suitable for concurrent multi-user deployment
  (out of scope).
