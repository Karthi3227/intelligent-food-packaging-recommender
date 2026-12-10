"""Inference with out-of-domain flags. Pure: takes DataFrames, returns plain results."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from packrec.features.build import SPECS, to_model_frame
from packrec.ml.evaluate import tree_spread
from packrec.ml.registry import MODELS_DIR, load_model

DOMAIN_TOLERANCE = 0.01  # relative; absorbs rounding between the library and training tables
DEMO_MODEL_NAMES = {"suitability": "DEMO-suitability-v1", "shelf_life": "DEMO-shelf-life-v1"}


def domain_of(frame: pd.DataFrame, task: str) -> dict:
    """Training domain stored in model metadata: numeric ranges and seen combinations."""
    spec = SPECS[task]
    X = to_model_frame(frame, spec)
    ranges = {c: [float(X[c].min()), float(X[c].max())] for c in spec.numeric
              if X[c].notna().any()}
    combos = sorted({(r.category, r.structure, r.atmosphere) for r in
                     frame[["category", "structure", "atmosphere"]].itertuples()})
    return {"numeric_ranges": ranges, "combinations": [list(c) for c in combos],
            "commodities": sorted(frame["commodity"].unique().tolist())}


@dataclass
class Model:
    pipeline: object
    metadata: dict
    _combos: set = field(init=False, repr=False)

    def __post_init__(self):
        self._combos = {tuple(c) for c in self.metadata["domain"]["combinations"]}

    @property
    def task(self) -> str:
        return self.metadata["task"]

    @property
    def label(self) -> str:
        m = self.metadata
        return (f"{m['name']} ({m['algorithm']}, trained on {m['data_origin']} data, "
                f"{'validated' if m['is_validated'] else 'NOT validated'})")

    def in_domain_combination(self, category: str, structure: str, atmosphere: str) -> bool:
        return (category, structure, atmosphere) in self._combos

    def domain_warnings(self, row: dict) -> list[str]:
        out = []
        if row.get("commodity") not in self.metadata["domain"]["commodities"]:
            out.append(f"commodity {row.get('commodity')!r} was not in the training data")
        for col, (lo, hi) in self.metadata["domain"]["numeric_ranges"].items():
            v = row.get(col)
            if v is None or isinstance(v, bool) or (isinstance(v, float) and np.isnan(v)):
                continue
            if not lo - DOMAIN_TOLERANCE * abs(lo) <= float(v) <= hi + DOMAIN_TOLERANCE * abs(hi):
                out.append(f"{col}={float(v):g} outside training range [{lo:g}, {hi:g}]")
        return out

    def _X(self, frame: pd.DataFrame) -> pd.DataFrame:
        return to_model_frame(frame, SPECS[self.task])

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        if self.task != "suitability":
            raise TypeError("predict_proba is for the suitability model")
        return self.pipeline.predict_proba(self._X(frame))[:, 1]

    def predict_days(self, frame: pd.DataFrame
                     ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Shelf life in days, plus the 10th-90th percentile tree spread (RF only)."""
        if self.task != "shelf_life":
            raise TypeError("predict_days is for the shelf-life model")
        X = self._X(frame)
        days = np.exp(self.pipeline.predict(X))
        spread = tree_spread(self.pipeline, X)
        if spread is None:
            return days, None, None
        return days, np.exp(spread[0]), np.exp(spread[1])


def load_demo_models(models_dir: Path = MODELS_DIR) -> dict[str, Model]:
    return {task: Model(*load_model(name, models_dir)) for task, name in DEMO_MODEL_NAMES.items()}
