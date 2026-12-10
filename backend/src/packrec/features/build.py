"""Feature specification and preprocessing, shared by training and inference.

* ``FeatureSpec`` lists the model input columns of each task.
* ``make_preprocessor`` builds the sklearn ColumnTransformer. It is always fitted *inside* a
  Pipeline, so cross-validation never leaks test-fold statistics.
* ``derive_light_barrier`` turns layer material classes into the ``light_barrier`` feature at
  inference time. A test checks that it agrees with the training tables.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Simulator outputs stored alongside the targets. Using them as inputs would be leakage.
FORBIDDEN_INPUTS = frozenset({
    "limiting_mechanism", "simulated_shelf_life_days", "failure_reason", "label_flipped",
    "shelf_life_days", "is_suitable", "scenario_id", "group_id", "data_origin",
    "generator_version", "commodity", "structure", "ph_origin",
})

# Transmission rates span ~6 orders of magnitude; respiration ~2. Log makes them usable.
LOG_COLUMNS = ("otr_cm3_m2_day_atm", "wvtr_g_m2_day", "respiration_rate_mg_kg_h")
BOOL_COLUMNS = ("is_multilayer", "light_barrier", "is_heat_sealable")

_BASE_NUMERIC = [
    "moisture_g100g", "fat_g100g", "protein_g100g", "ph", "water_activity",
    "respiration_rate_mg_kg_h", "otr_cm3_m2_day_atm", "wvtr_g_m2_day", "total_thickness_um",
    "n_layers", "is_multilayer", "light_barrier", "gas_o2_percent", "gas_co2_percent",
    "storage_temp_c", "storage_rh_percent",
]
_BASE_CATEGORICAL = ["category", "package_format", "atmosphere"]


@dataclass(frozen=True)
class FeatureSpec:
    task: str
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    target: str

    @property
    def columns(self) -> list[str]:
        return [*self.numeric, *self.categorical]


SHELF_LIFE_SPEC = FeatureSpec(
    task="shelf_life", numeric=tuple(_BASE_NUMERIC), categorical=tuple(_BASE_CATEGORICAL),
    target="shelf_life_days")
SUITABILITY_SPEC = FeatureSpec(
    task="suitability",
    numeric=tuple(_BASE_NUMERIC + ["tensile_strength_mpa", "seal_strength_n15mm",
                                   "is_heat_sealable", "target_shelf_life_days"]),
    categorical=tuple(_BASE_CATEGORICAL + ["transport_mode"]),
    target="is_suitable")
SPECS = {s.task: s for s in (SHELF_LIFE_SPEC, SUITABILITY_SPEC)}

for _spec in SPECS.values():  # import-time guard: a forbidden column can never become a feature
    assert not set(_spec.columns) & FORBIDDEN_INPUTS, _spec.task


def _log10_clipped(x: np.ndarray) -> np.ndarray:
    return np.log10(np.clip(np.asarray(x, dtype=float), 1e-3, None))


def to_model_frame(df: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    """Select the feature columns in a fixed order, with booleans as 0/1 floats."""
    missing = [c for c in spec.columns if c not in df.columns]
    if missing:
        raise KeyError(f"missing feature columns for {spec.task}: {missing}")
    out = df[spec.columns].copy()
    for col in spec.numeric:
        if col in BOOL_COLUMNS:
            out[col] = out[col].map(
                lambda v: np.nan if v is None or (isinstance(v, float) and np.isnan(v))
                else float(str(v).lower() in ("true", "1", "1.0"))).astype(float)
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    for col in spec.categorical:
        out[col] = out[col].astype(str)
    return out


def make_preprocessor(spec: FeatureSpec, scale: bool = False) -> ColumnTransformer:
    """Log-transform wide-range columns, impute medians, one-hot the categoricals."""
    log_cols = [c for c in spec.numeric if c in LOG_COLUMNS]
    lin_cols = [c for c in spec.numeric if c not in LOG_COLUMNS]
    tail = [("scale", StandardScaler())] if scale else []
    return ColumnTransformer(
        [
            ("log", Pipeline([("log10", FunctionTransformer(_log10_clipped,
                                                            feature_names_out="one-to-one")),
                              ("impute", SimpleImputer(strategy="median")), *tail]), log_cols),
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), *tail]), lin_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             list(spec.categorical)),
        ],
        verbose_feature_names_out=False,
    )


# Material classes that block light (foil, metallised film, paper). Matches the synthetic
# library's per-material assumption. Real structures with unknown layers stay None.
LIGHT_BLOCKING_CLASSES = frozenset({"metal", "composite", "paper_board"})


def derive_light_barrier(layer_material_classes: Iterable[str | None]) -> bool | None:
    classes = list(layer_material_classes)
    if not classes or any(c is None for c in classes):
        return None
    return any(c in LIGHT_BLOCKING_CLASSES for c in classes)


def interpolate_respiration(points: list[tuple[float, float]], temp_c: float) -> float:
    """Log-linear interpolation of respiration rate vs temperature (exact for Q10 kinetics).

    Outside the measured range the nearest segment is extrapolated. Callers flag that as
    out-of-domain.
    """
    if not points:
        return 0.0
    pts = sorted(points)
    if len(pts) == 1:
        return pts[0][1]
    temps = np.array([t for t, _ in pts])
    logs = np.log(np.array([max(r, 1e-6) for _, r in pts]))
    i = int(np.clip(np.searchsorted(temps, temp_c) - 1, 0, len(pts) - 2))
    t0, t1 = temps[i], temps[i + 1]
    y = logs[i] + (logs[i + 1] - logs[i]) * (temp_c - t0) / (t1 - t0)
    return float(np.exp(y))
