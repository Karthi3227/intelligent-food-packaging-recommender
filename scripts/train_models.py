"""Train, compare and save the Phase 3 models.

Usage (repo root):
    .venv/Scripts/python.exe scripts/train_models.py --mode demo-synthetic   # DEMO models + report
    .venv/Scripts/python.exe scripts/train_models.py --mode real             # real path (refuses
                                                                             # while data is insufficient)
There is intentionally no mode that mixes real and synthetic data (ADR 005).
"""

from __future__ import annotations

import argparse
import sys

from packrec.core.settings import REPO_ROOT
from packrec.data.validation import SyntheticDataError
from packrec.ml.datasets import InsufficientRealDataError, load_demo_table
from packrec.ml.inference import Model
from packrec.ml.report import build_model_report, real_plausibility_check
from packrec.ml.train import train_demo_task, train_real_task

REPORT_DIR = REPO_ROOT / "docs" / "ml"


def real_status() -> dict[str, str]:
    out = {}
    for task in ("suitability", "shelf_life"):
        try:
            train_real_task(task)
            out[task] = "trained"
        except (InsufficientRealDataError, SyntheticDataError, NotImplementedError) as exc:
            out[task] = f"refused: {exc}"
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["demo-synthetic", "real"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    status = real_status()
    if args.mode == "real":
        for task, msg in status.items():
            print(f"{task}: {msg}")
        return 0 if all(m == "trained" for m in status.values()) else 2

    print("DEMO mode: training on SYNTHETIC data only. Metrics are NOT real-world accuracy.")
    trained = {}
    for task in ("suitability", "shelf_life"):
        tt = train_demo_task(task, seed=args.seed, figures_dir=REPORT_DIR / "figures")
        trained[task] = tt
        ev = tt.evaluation
        sel = ev.result(ev.selected)
        print(f"  {task}: selected {ev.selected}; CV {ev.selection_metric} = "
              f"{sel.cv[ev.selection_metric][0]:.4f} +/- {sel.cv[ev.selection_metric][1]:.4f}; "
              f"beats baseline: {ev.beats_baseline}; saved {tt.model_dir}")
    shelf = trained["shelf_life"]
    from packrec.ml.registry import load_model
    check = real_plausibility_check(Model(*load_model(shelf.metadata["name"])),
                                    load_demo_table("shelf_life").frame)
    print(check.to_string(index=False))
    report = REPORT_DIR / "model_report.md"
    report.write_text(build_model_report(trained, check, status, REPORT_DIR), encoding="utf-8")
    print(f"wrote {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
