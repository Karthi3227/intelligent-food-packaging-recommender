"""Migration tests.

* The Alembic migration produces exactly the schema the ORM models describe (no drift).
* Downgrade fully reverses the upgrade.
* PostgreSQL DDL can be generated offline (no driver or server needed). A live PostgreSQL
  run is an integration test that needs an installed DB and driver.
"""

import io
import os
import tempfile
import unittest
from pathlib import Path

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from packrec.db.base import Base
from tests.helpers import sqlite_engine

BACKEND_DIR = Path(__file__).resolve().parents[2]
ALEMBIC_INI = BACKEND_DIR / "alembic.ini"


def alembic_config(url: str, buffer: io.StringIO | None = None) -> Config:
    cfg = Config(str(ALEMBIC_INI), output_buffer=buffer)
    cfg.attributes["database_url"] = url
    return cfg


class MigrationTests(unittest.TestCase):
    def setUp(self):
        fd, path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        self.url = f"sqlite+pysqlite:///{Path(path).as_posix()}"
        self.addCleanup(os.unlink, path)

    def test_upgrade_matches_models_and_downgrade_reverses(self):
        cfg = alembic_config(self.url)
        command.upgrade(cfg, "head")

        engine = sqlite_engine(self.url)
        try:
            with engine.connect() as conn:
                diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
                self.assertEqual(diff, [], f"models and migration differ: {diff}")
        finally:
            engine.dispose()

        # Constraints added by the hand-written Phase 2 migration are enforced.
        engine = sqlite_engine(self.url)
        try:
            with engine.begin() as conn:
                conn.exec_driver_sql(
                    "INSERT INTO source (source_key, source_type, citation) "
                    "VALUES ('k', 'other', 'TEST FIXTURE')")
                conn.exec_driver_sql(
                    "INSERT INTO food_commodity (name, category) VALUES ('f', 'c')")
                conn.exec_driver_sql(
                    "INSERT INTO food_property (commodity_id, property_name, value, unit, "
                    "source_id) VALUES (1, 'ph', 6.0, 'pH', 1)")
                status = conn.exec_driver_sql(
                    "SELECT verification_status FROM food_property").scalar_one()
                self.assertEqual(status, "extracted")
            with self.assertRaises(IntegrityError):
                with engine.begin() as conn:
                    conn.exec_driver_sql(
                        "INSERT INTO food_property (commodity_id, property_name, value, unit, "
                        "source_id, verification_status) VALUES (1, 'ph', 6.0, 'pH', 1, 'bad')")
        finally:
            engine.dispose()

        command.downgrade(cfg, "base")
        engine = sqlite_engine(self.url)
        try:
            self.assertEqual(set(inspect(engine).get_table_names()), {"alembic_version"})
        finally:
            engine.dispose()

    def test_postgresql_offline_sql_generation(self):
        buf = io.StringIO()
        cfg = alembic_config("postgresql+psycopg://user:pass@localhost/db", buf)
        command.upgrade(cfg, "head", sql=True)
        sql = buf.getvalue()
        self.assertIn("CREATE TABLE source", sql)
        self.assertIn("CREATE TABLE shelf_life_experiment", sql)
        # Boolean defaults must be PG-valid booleans, not integers.
        self.assertIn("is_synthetic BOOLEAN DEFAULT false NOT NULL", sql)
        self.assertIn("ck_suitability_label_expert_needs_reviewer", sql)


if __name__ == "__main__":
    unittest.main()
