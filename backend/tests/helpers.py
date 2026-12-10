"""Shared test helpers. Every value created here is a TEST FIXTURE, not scientific data."""

from __future__ import annotations

from sqlalchemy import Engine, create_engine, event


def sqlite_engine(url: str = "sqlite+pysqlite:///:memory:") -> Engine:
    """SQLite engine with foreign-key enforcement on (SQLite disables it by default)."""
    engine = create_engine(url)

    @event.listens_for(engine, "connect")
    def _enable_fks(dbapi_conn, _record):  # pragma: no cover - trivial
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return engine
