"""Write docs/data/data_sufficiency_report.md (real sufficiency + separate SYNTHETIC summary).

Usage (repo root): .venv/Scripts/python.exe scripts/data_report.py
"""

from __future__ import annotations

import json

import pandas as pd

from packrec.core.settings import REPO_ROOT
from packrec.data.report import build_report, synthetic_section
from packrec.data.validation import read_dataset, validate_dataset

SYN = REPO_ROOT / "data" / "synthetic"


def main() -> int:
    frames, origin_issues = read_dataset(REPO_ROOT / "data" / "curated", SYN / "library")
    issues, parsed = validate_dataset(frames)
    ml = {p.stem: pd.read_csv(p) for p in sorted((SYN / "ml").glob("SYNTHETIC_*.csv"))}
    manifest_path = SYN / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    out = REPO_ROOT / "docs" / "data" / "data_sufficiency_report.md"
    out.write_text(build_report(parsed, origin_issues + issues,
                                extra_sections=synthetic_section(parsed, ml, manifest)),
                   encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
