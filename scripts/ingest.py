"""Validate curated CSVs and (re)build the local database.

Usage (from repo root):
    .venv/Scripts/python.exe scripts/ingest.py --validate-only
    .venv/Scripts/python.exe scripts/ingest.py --reset          # rebuild data/packrec.db (real + SYNTHETIC library)
    .venv/Scripts/python.exe scripts/ingest.py --reset --real-only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from alembic import command
from alembic.config import Config

from packrec.core.settings import REPO_ROOT, load_settings
from packrec.data.loaders import LoadError, load_dataset
from packrec.data.validation import has_errors, read_dataset, validate_dataset
from packrec.db.session import make_engine, make_session_factory

CURATED = REPO_ROOT / "data" / "curated"
SYNTHETIC_LIBRARY = REPO_ROOT / "data" / "synthetic" / "library"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--curated", type=Path, default=CURATED)
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--real-only", action="store_true",
                    help="do not load the SYNTHETIC packaging library")
    ap.add_argument("--reset", action="store_true",
                    help="delete the SQLite file and re-run migrations first")
    args = ap.parse_args()

    synthetic = None if args.real_only else SYNTHETIC_LIBRARY
    frames, origin_issues = read_dataset(args.curated, synthetic)
    issues, _ = validate_dataset(frames)
    issues = origin_issues + issues
    print(f"file sets: real={args.curated}" + (f", synthetic={synthetic}" if synthetic else ""))
    for issue in issues:
        print(issue)
    print(f"validation: {sum(i.severity == 'error' for i in issues)} error(s), "
          f"{sum(i.severity == 'warning' for i in issues)} warning(s)")
    if args.validate_only or has_errors(issues):
        return 1 if has_errors(issues) else 0

    url = load_settings().database_url
    if args.reset:
        if not url.startswith("sqlite"):
            print("--reset only supports SQLite", file=sys.stderr)
            return 2
        db_file = Path(url.split("///", 1)[1])
        db_file.unlink(missing_ok=True)
    cfg = Config(str(REPO_ROOT / "backend" / "alembic.ini"))
    cfg.attributes["database_url"] = url
    command.upgrade(cfg, "head")

    engine = make_engine(url=url)
    try:
        with make_session_factory(engine)() as session:
            counts, _warnings = load_dataset(session, args.curated, synthetic)
    except LoadError as exc:
        print(f"load failed: {exc}", file=sys.stderr)
        return 1
    finally:
        engine.dispose()
    for table, n in counts.items():
        print(f"  {table:24} {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
