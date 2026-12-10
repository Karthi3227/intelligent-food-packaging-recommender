"""Persistence layer: ORM models, engine/session factory, and (Phase 6) repositories.

Only the orchestrator and API layers may import from here. The rule engine, ML models
and optimizer must stay DB-free (see CLAUDE.md section 4).
"""
