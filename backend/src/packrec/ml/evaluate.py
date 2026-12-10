"""Group-aware model comparison, selection and held-out evaluation.

Protocol (ADR 006):
1. Hold out 20 % of the *groups* (simulated studies) once, as the final test set.
2. On the remaining groups, tune each candidate's small grid with GroupKFold(5). Preprocessing
   lives inside the pipeline, so it is refitted per fold.
3. Select on the mean CV score, never on the test set. Rule: take the best model, but keep
   Random Forest (the specified, simpler-to-explain model) if it is within one CV standard
   deviation of the best.
4. Report every candidate on the held-out test set, plus a leave-one-commodity-out check of the
   selected configuration (can it generalise to an unseen food?).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone, is_regressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    GroupShuffleSplit,
    LeaveOneGroupOut,
    cross_val_score,
)

from packrec.features.build import SPECS, FeatureSpec, to_model_frame
from packrec.ml.candidates import Candidate, classification_candidates, regression_candidates
from packrec.ml.datasets import TrainingTable

TEST_FRACTION = 0.2
N_SPLITS = 5
PREFERRED = "random_forest"
INTERVAL_PERCENTILES = (10, 90)

SCORING = {
    "suitability": {"roc_auc": "roc_auc", "balanced_accuracy": "balanced_accuracy", "f1": "f1",
                    "accuracy": "accuracy", "neg_brier": "neg_brier_score"},
    # Shelf life is modelled as ln(days): errors are relative, so a 2-day error matters more
    # for 5-day meat than for 300-day crackers.
    "shelf_life": {"neg_mae_ln": "neg_mean_absolute_error", "r2_ln": "r2"},
}
SELECTION_METRIC = {"suitability": "roc_auc", "shelf_life": "neg_mae_ln"}


def target_of(df: pd.DataFrame, spec: FeatureSpec) -> np.ndarray:
    y = df[spec.target].astype(float).to_numpy()
    return np.log(y) if spec.task == "shelf_life" else y.astype(int)


@dataclass
class CandidateResult:
    name: str
    description: str
    is_baseline: bool
    best_params: dict
    cv: dict[str, tuple[float, float]]
    test: dict[str, float]
    estimator: object = field(repr=False, default=None)  # fitted on the dev groups

    def to_dict(self) -> dict:
        return {"name": self.name, "description": self.description,
                "is_baseline": self.is_baseline,
                "best_params": {k.removeprefix("model__"): v for k, v in self.best_params.items()},
                "cv": {k: {"mean": m, "std": s} for k, (m, s) in self.cv.items()},
                "test": self.test}


@dataclass
class TaskEvaluation:
    task: str
    n_rows: int
    n_groups: int
    n_dev_groups: int
    n_test_groups: int
    selection_metric: str
    results: list[CandidateResult]
    selected: str
    selection_reason: str
    beats_baseline: bool
    loco: dict
    interval_coverage: float | None
    dev_groups: frozenset = field(repr=False, default=frozenset())
    test_groups: frozenset = field(repr=False, default=frozenset())
    test_frame: pd.DataFrame = field(repr=False, default=None)
    test_y: np.ndarray = field(repr=False, default=None)

    def result(self, name: str) -> CandidateResult:
        return next(r for r in self.results if r.name == name)

    def to_dict(self) -> dict:
        return {
            "task": self.task, "n_rows": self.n_rows, "n_groups": self.n_groups,
            "cv_scheme": f"GroupKFold({N_SPLITS}) by group_id on {self.n_dev_groups} groups; "
                         f"held-out test = {self.n_test_groups} groups "
                         f"({TEST_FRACTION:.0%}, GroupShuffleSplit)",
            "selection_metric": self.selection_metric, "selected": self.selected,
            "selection_reason": self.selection_reason, "beats_baseline": self.beats_baseline,
            "leave_one_commodity_out": self.loco,
            "interval_coverage_10_90": self.interval_coverage,
            "candidates": [r.to_dict() for r in self.results],
        }


def _r(x: float) -> float:
    return float(round(float(x), 4))


def classification_metrics(y: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    auc = roc_auc_score(y, proba) if len(set(y)) > 1 else float("nan")
    return {"roc_auc": _r(auc), "balanced_accuracy": _r(balanced_accuracy_score(y, pred)),
            "f1": _r(f1_score(y, pred, zero_division=0)), "accuracy": _r(accuracy_score(y, pred)),
            "brier": _r(brier_score_loss(y, proba)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def regression_metrics(y_ln: np.ndarray, pred_ln: np.ndarray) -> dict[str, float]:
    days, pred_days = np.exp(y_ln), np.exp(pred_ln)
    return {"mae_ln": _r(mean_absolute_error(y_ln, pred_ln)), "r2_ln": _r(r2_score(y_ln, pred_ln)),
            "mae_days": _r(mean_absolute_error(days, pred_days)),
            "rmse_days": _r(math.sqrt(mean_squared_error(days, pred_days))),
            # typical multiplicative error: 1.25 means "usually within x/÷ 1.25"
            "median_fold_error": _r(math.exp(float(np.median(np.abs(y_ln - pred_ln)))))}


def test_metrics(task: str, estimator, X: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    if task == "suitability":
        return classification_metrics(y, estimator.predict_proba(X)[:, 1])
    return regression_metrics(y, estimator.predict(X))


def tree_spread(pipeline, X: pd.DataFrame, percentiles=INTERVAL_PERCENTILES
                ) -> tuple[np.ndarray, np.ndarray] | None:
    """Percentiles of the individual RF trees' predictions (a spread, not a calibrated interval)."""
    model = pipeline.named_steps.get("model") if hasattr(pipeline, "named_steps") else None
    if model is None or not is_regressor(model) or not hasattr(model, "estimators_"):
        return None
    Xt = pipeline.named_steps["pre"].transform(X)
    per_tree = np.stack([t.predict(Xt) for t in model.estimators_])
    lo, hi = np.percentile(per_tree, percentiles, axis=0)
    return lo, hi


def _select(task: str, results: list[CandidateResult]) -> tuple[str, str]:
    metric = SELECTION_METRIC[task]
    models = [r for r in results if not r.is_baseline]
    best = max(models, key=lambda r: r.cv[metric][0])
    pref = next((r for r in models if r.name == PREFERRED), None)
    if best.name == PREFERRED:
        return best.name, f"{PREFERRED} has the best mean CV {metric}."
    if pref is not None and pref.cv[metric][0] >= best.cv[metric][0] - best.cv[metric][1]:
        return PREFERRED, (f"{best.name} has the best mean CV {metric} "
                           f"({best.cv[metric][0]:.4f}), but {PREFERRED} "
                           f"({pref.cv[metric][0]:.4f}) is within one CV standard deviation "
                           f"({best.cv[metric][1]:.4f}), so the specified model is kept.")
    return best.name, (f"{best.name} has the best mean CV {metric} and {PREFERRED} is not "
                       f"within one CV standard deviation of it, so {best.name} is selected.")


def evaluate_task(table: TrainingTable, seed: int = 42) -> TaskEvaluation:
    task = table.task
    spec = SPECS[task]
    df = table.frame.reset_index(drop=True)
    X, y = to_model_frame(df, spec), target_of(df, spec)
    groups = df["group_id"].to_numpy()
    dev, test = next(GroupShuffleSplit(n_splits=1, test_size=TEST_FRACTION,
                                       random_state=seed).split(X, y, groups))
    candidates: list[Candidate] = (classification_candidates(spec, seed) if task == "suitability"
                                   else regression_candidates(spec, seed))
    metric = SELECTION_METRIC[task]
    results: list[CandidateResult] = []
    for cand in candidates:
        search = GridSearchCV(cand.estimator, cand.grid or {}, cv=GroupKFold(N_SPLITS),
                              scoring=SCORING[task], refit=metric, n_jobs=1)
        search.fit(X.iloc[dev], y[dev], groups=groups[dev])
        i = search.best_index_
        cv = {m: (_r(search.cv_results_[f"mean_test_{m}"][i]),
                  _r(search.cv_results_[f"std_test_{m}"][i])) for m in SCORING[task]}
        results.append(CandidateResult(
            cand.name, cand.description, cand.is_baseline, search.best_params_, cv,
            test_metrics(task, search.best_estimator_, X.iloc[test], y[test]),
            search.best_estimator_))

    selected, reason = _select(task, results)
    sel = next(r for r in results if r.name == selected)
    best_baseline = max(r.cv[metric][0] for r in results if r.is_baseline)

    # Leave-one-commodity-out: the selected configuration predicting a food it never saw.
    commodities = df["commodity"].to_numpy()
    scores = cross_val_score(clone(sel.estimator), X, y, groups=commodities,
                             cv=LeaveOneGroupOut(),
                             scoring=SCORING[task][metric], error_score=np.nan)
    order = [str(commodities[idx[0]]) for _, idx in LeaveOneGroupOut().split(X, y, commodities)]
    per = {c: (None if np.isnan(s) else _r(s)) for c, s in zip(order, scores)}
    loco = {"metric": metric, "mean": _r(np.nanmean(scores)),
            "worst": min((v, k) for k, v in per.items() if v is not None)[1],
            "per_commodity": per}

    coverage = None
    if task == "shelf_life":
        spread = tree_spread(sel.estimator, X.iloc[test])
        if spread is not None:
            lo, hi = spread
            coverage = _r(np.mean((y[test] >= lo) & (y[test] <= hi)))

    return TaskEvaluation(task, len(df), len(set(groups)), len(set(groups[dev])),
                          len(set(groups[test])), metric, results, selected, reason,
                          bool(sel.cv[metric][0] > best_baseline), loco, coverage,
                          frozenset(groups[dev]), frozenset(groups[test]), X.iloc[test], y[test])
