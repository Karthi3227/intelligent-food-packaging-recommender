import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from packrec.core.settings import (
    REPO_ROOT,
    SettingsError,
    load_settings,
    parse_env_file,
    resolve_sqlite_url,
)


class ParseEnvFileTests(unittest.TestCase):
    def _write(self, text: str) -> Path:
        tmp = tempfile.NamedTemporaryFile("w", suffix=".env", delete=False, encoding="utf-8")
        tmp.write(text)
        tmp.close()
        self.addCleanup(os.unlink, tmp.name)
        return Path(tmp.name)

    def test_parses_keys_ignores_comments_and_strips_quotes(self):
        path = self._write('# comment\n\nA=1\nB = "two words"\nC=\'x=y\'\n')
        self.assertEqual(parse_env_file(path), {"A": "1", "B": "two words", "C": "x=y"})

    def test_missing_file_returns_empty(self):
        self.assertEqual(parse_env_file(Path("does/not/exist.env")), {})

    def test_malformed_line_raises(self):
        path = self._write("NOT_A_PAIR\n")
        with self.assertRaises(SettingsError):
            parse_env_file(path)

    def test_env_var_overrides_file(self):
        path = self._write("DATABASE_URL=postgresql://h/from_file\n")
        with mock.patch.dict(os.environ, {"DATABASE_URL": "postgresql://h/from_env"}):
            self.assertEqual(load_settings(path).database_url, "postgresql://h/from_env")

    def test_file_used_when_env_absent(self):
        path = self._write("DATABASE_URL=postgresql://h/from_file\n")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(load_settings(path).database_url, "postgresql://h/from_file")

    def test_missing_database_url_defaults_to_repo_sqlite(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            url = load_settings(None).database_url
        self.assertTrue(url.startswith("sqlite:///"))
        self.assertEqual(url, "sqlite:///" + (REPO_ROOT / "data" / "packrec.db").as_posix())


class ResolveSqliteUrlTests(unittest.TestCase):
    def test_relative_path_resolved_against_base(self):
        base = Path(tempfile.gettempdir())
        self.assertEqual(resolve_sqlite_url("sqlite:///x/y.db", base),
                         "sqlite:///" + (base / "x" / "y.db").resolve().as_posix())

    def test_memory_absolute_and_non_sqlite_unchanged(self):
        for url in ("sqlite:///:memory:", "sqlite+pysqlite:///:memory:",
                    "postgresql+psycopg://u:p@h/db",
                    "sqlite:///" + Path(tempfile.gettempdir()).resolve().as_posix() + "/a.db"):
            self.assertEqual(resolve_sqlite_url(url), url)


if __name__ == "__main__":
    unittest.main()
