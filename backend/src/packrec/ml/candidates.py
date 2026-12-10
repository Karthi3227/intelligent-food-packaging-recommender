"""Candidate models, naive baselines and small hyperparameter grids.

Every estimator is a Pipeline (preprocessor + model), so preprocessing is refitted inside every
CV fold. The shelf-life regressors predict ln(days); see ``evaluate.LOG_TARGET``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier, XGBRegressor

from packrec.features.build import FeatureSpec, make_preprocessor

N_TREES = 300


@dataclass
class Candidate:
    name: str
    estimator: BaseEstimator
    grid: dict = field(default_factory=dict)
    is_baseline: bool = False
    description: str = ""


class CategoryMedianRegressor(RegressorMixin, BaseEstimator):
    """Naive baseline: predict the training median of the target per food category."""

    def __init__(self, column: str = "category"):
        self.column = column

    def fit(self, X: pd.DataFrame, y):
        y = pd.Series(np.asarray(y, dtype=float), index=X.index)
        self.medians_ = y.groupby(X[self.column].astype(str)).median().to_dict()
        self.global_ = float(y.median())
        return self

    def predict(self, X: pd.DataFrame):
        return np.array([self.medians_.get(str(c), self.global_) for c in X[self.column]])


def _pipe(spec: FeatureSpec, model: BaseEstimator, scale: bool = False) -> Pipeline:
    return Pipeline([("pre", make_preprocessor(spec, scale=scale)), ("model", model)])


def classification_candidates(spec: FeatureSpec, seed: int) -> list[Candidate]:
    return [
        Candidate("baseline_majority", _pipe(spec, DummyClassifier(strategy="most_frequent")),
                  is_baseline=True, description="always predicts the most frequent class"),
        Candidate("decision_tree", _pipe(spec, DecisionTreeClassifier(random_state=seed)),
                  {"model__max_depth": [4, 8, 12, None], "model__min_samples_leaf": [1, 5, 20]},
                  description="single interpretable tree"),
        Candidate("random_forest",
                  _pipe(spec, RandomForestClassifier(n_estimators=N_TREES, random_state=seed,
                                                     n_jobs=-1)),
                  {"model__max_features": ["sqrt", 0.5, 1.0], "model__min_samples_leaf": [1, 3]},
                  description="bagged trees (project's specified model)"),
        Candidate("xgboost",
                  _pipe(spec, XGBClassifier(n_estimators=N_TREES, tree_method="hist",
                                            random_state=seed, n_jobs=4, eval_metric="logloss")),
                  {"model__max_depth": [3, 6], "model__learning_rate": [0.05, 0.1]},
                  description="gradient-boosted trees"),
    ]


def regression_candidates(spec: FeatureSpec, seed: int) -> list[Candidate]:
    return [
        Candidate("baseline_mean", _pipe(spec, DummyRegressor(strategy="mean")),
                  is_baseline=True, description="predicts the training mean"),
        Candidate("baseline_category_median", CategoryMedianRegressor(), is_baseline=True,
                  description="predicts the training median of the food category"),
        Candidate("linear_regression", _pipe(spec, LinearRegression(), scale=True),
                  description="ordinary least squares on ln(days)"),
        Candidate("random_forest",
                  _pipe(spec, RandomForestRegressor(n_estimators=N_TREES, random_state=seed,
                                                    n_jobs=-1)),
                  {"model__max_features": [0.33, 0.66], "model__min_samples_leaf": [1, 3]},
                  description="bagged trees (project's specified model)"),
        Candidate("xgboost",
                  _pipe(spec, XGBRegressor(n_estimators=N_TREES, tree_method="hist",
                                           random_state=seed, n_jobs=4)),
                  {"model__max_depth": [3, 6], "model__learning_rate": [0.05, 0.1]},
                  description="gradient-boosted trees"),
    ]
