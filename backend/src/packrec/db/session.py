"""Engine and session factory.

No connection is opened at import time. Connecting to PostgreSQL also needs a DB driver
(psycopg), which is not installed yet; see docs/decisions/002.
"""

from __future__ import annotations

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import sessionmaker

from packrec.core.settings import Settings, load_settings


def make_engine(settings: Settings | None = None, **kwargs) -> Engine:
    settings = settings or load_settings()
    return create_engine(settings.database_url, **kwargs)


def make_session_factory(engine: Engine) -> sessionmaker:
    return sessionmaker(bind=engine, expire_on_commit=False)
