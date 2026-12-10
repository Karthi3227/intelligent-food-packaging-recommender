"""Engine and session factory.

No connection is opened at import time. SQLite is the local-MVP database (ADR 004).
The schema stays PostgreSQL-compatible.
"""

from __future__ import annotations

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import sessionmaker

from packrec.core.settings import Settings, load_settings


def enable_sqlite_foreign_keys(engine: Engine) -> None:
    """SQLite ignores foreign keys unless enabled on every new connection."""
    if engine.dialect.name != "sqlite":
        return

    @event.listens_for(engine, "connect")
    def _fk_pragma(dbapi_conn, _record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def make_engine(settings: Settings | None = None, url: str | None = None, **kwargs) -> Engine:
    database_url = url or (settings or load_settings()).database_url
    engine = create_engine(database_url, **kwargs)
    enable_sqlite_foreign_keys(engine)
    return engine


def make_session_factory(engine: Engine) -> sessionmaker:
    return sessionmaker(bind=engine, expire_on_commit=False)
