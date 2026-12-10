import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from packrec.core.settings import SettingsError, load_settings, parse_env_file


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
        path = self._write("DATABASE_URL=sqlite:///from_file.db\n")
        with mock.patch.dict(os.environ, {"DATABASE_URL": "sqlite:///from_env.db"}):
            self.assertEqual(load_settings(path).database_url, "sqlite:///from_env.db")

    def test_file_used_when_env_absent(self):
        path = self._write("DATABASE_URL=sqlite:///from_file.db\n")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(load_settings(path).database_url, "sqlite:///from_file.db")

    def test_missing_database_url_raises_clear_error(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(SettingsError, "DATABASE_URL"):
                load_settings(None)


if __name__ == "__main__":
    unittest.main()
