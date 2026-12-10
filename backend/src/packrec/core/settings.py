"""Application settings loaded from environment variables and an optional ``.env`` file.

The stdlib is used on purpose; no extra dependency is needed for a handful of keys.
Precedence: real environment variables > ``.env`` file. Secrets are never hard-coded.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Repository root: backend/src/packrec/core/settings.py -> parents[4]
REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ENV_FILE = REPO_ROOT / ".env"


class SettingsError(RuntimeError):
    """Raised when required configuration is missing or malformed."""


@dataclass(frozen=True)
class Settings:
    database_url: str


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse simple ``KEY=VALUE`` lines. Blank lines and ``#`` comments are ignored.

    Surrounding single or double quotes on a value are stripped.
    """
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise SettingsError(f"{path}:{lineno}: expected KEY=VALUE, got {raw!r}")
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key.strip()] = value
    return values


def load_settings(env_file: Path | None = DEFAULT_ENV_FILE) -> Settings:
    """Build Settings. Raises SettingsError if a required key is missing."""
    file_values = parse_env_file(env_file) if env_file is not None else {}
    database_url = os.environ.get("DATABASE_URL") or file_values.get("DATABASE_URL")
    if not database_url:
        raise SettingsError(
            "DATABASE_URL is not set. Copy .env.example to .env and fill it in, "
            "or export DATABASE_URL."
        )
    return Settings(database_url=database_url)
