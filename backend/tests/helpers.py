"""Shared test helpers. Every value created here is a TEST FIXTURE, not scientific data."""

from __future__ import annotations

from sqlalchemy import Engine

from packrec.db.session import make_engine


def sqlite_engine(url: str = "sqlite+pysqlite:///:memory:") -> Engine:
    """SQLite engine with foreign-key enforcement on (same hook the app uses)."""
    return make_engine(url=url)
