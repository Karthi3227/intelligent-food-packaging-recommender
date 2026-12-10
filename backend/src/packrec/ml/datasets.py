"""Load training tables. One function per origin; there is deliberately no mixed loader."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from packrec.core.settings import REPO_ROOT
from packrec.data.report import MIN_ROWS, MIN_STUDIES
from packrec.data.validation import read_curated, require_origin, training_eligible
from packrec.features.build import SPECS

SYNTHETIC_ML_DIR = REPO_ROOT / "data" / "synthetic" / "ml"
CURATED_DIR = REPO_ROOT / "data" / "curated"
DEMO_TABLES = {
    "shelf_life": "SYNTHETIC_shelf_life_scenarios.csv",
    "suitability": "SYNTHETIC_suitability_scenarios.csv",
}


class InsufficientRealDataError(RuntimeError):
    """Raised by the real training path when the verified real data cannot support a model."""


@dataclass(frozen=True)
class TrainingTable:
    task: str
    data_origin: str
    frame: pd.DataFrame
    path: Path
    sha256: str
    generator_version: str | None = None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_demo_table(task: str, directory: Path = SYNTHETIC_ML_DIR) -> TrainingTable:
    """SYNTHETIC scenario table for the demo path. Raises unless every row is synthetic."""
    path = directory / DEMO_TABLES[task]
    df = require_origin(pd.read_csv(path), "synthetic")
    spec = SPECS[task]
    missing = [c for c in [*spec.columns, spec.target, "group_id", "commodity"] if c not in df]
    if missing:
        raise KeyError(f"{path.name} lacks columns {missing}")
    versions = sorted(set(df["generator_version"].astype(str)))
    return TrainingTable(task, "synthetic", df, path, _sha256(path), ",".join(versions))


def load_real_table(task: str, curated_dir: Path = CURATED_DIR) -> TrainingTable:
    """Verified real rows for ``task``. Raises ``InsufficientRealDataError`` below the minimum.

    The eligibility guard raises ``SyntheticDataError`` if any row cites a synthetic source.
    """
    frames = read_curated(curated_dir)
    synthetic = set(frames["sources"].loc[
        frames["sources"]["is_synthetic"].str.lower() == "true", "source_key"])
    if task == "shelf_life":
        rows = frames["shelf_life_experiments"].merge(
            frames["studies"][["study_key", "source_key"]], on="study_key", how="left")
        name = "shelf_life_experiments.csv"
    elif task == "suitability":
        rows = frames["suitability_labels"]
        name = "suitability_labels.csv"
    else:
        raise ValueError(task)
    eligible = training_eligible(rows, synthetic)
    n_studies = eligible["study_key"].nunique() if "study_key" in eligible else len(
        set(eligible.get("source_key", [])))
    if len(eligible) < MIN_ROWS or n_studies < MIN_STUDIES:
        raise InsufficientRealDataError(
            f"real {task} data is insufficient: {len(eligible)} verified row(s) from "
            f"{n_studies} study/studies (of {len(rows)} curated rows); the minimum is "
            f"{MIN_ROWS} rows from {MIN_STUDIES} studies. No real model was trained.")
    # Reached only once enough verified real data exists. The packaging features must then be
    # joined from the barrier/mechanical tables, which is future work, so fail loudly here.
    raise NotImplementedError("real feature assembly is implemented once real data suffices")
