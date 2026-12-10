"""Write docs/data/data_sufficiency_report.md from data/curated/.

Usage (from repo root): .venv/Scripts/python.exe scripts/data_report.py
"""

from __future__ import annotations

from packrec.core.settings import REPO_ROOT
from packrec.data.report import build_report
from packrec.data.validation import read_curated, validate_dataset


def main() -> int:
    issues, parsed = validate_dataset(read_curated(REPO_ROOT / "data" / "curated"))
    out = REPO_ROOT / "docs" / "data" / "data_sufficiency_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_report(parsed, issues), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
