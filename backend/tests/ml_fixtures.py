"""Fast stand-in models for tests (small forests, no CV). Real training is tested separately."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline

from packrec.features.build import SPECS, make_preprocessor, to_model_frame
from packrec.ml.datasets import load_demo_table
from packrec.ml.inference import DEMO_MODEL_NAMES, Model, domain_of


def quick_models(n_trees: int = 40, seed: int = 0) -> dict[str, Model]:
    out = {}
    for task, est in (("suitability", RandomForestClassifier(n_trees, random_state=seed,
                                                              min_samples_leaf=3)),
                      ("shelf_life", RandomForestRegressor(n_trees, random_state=seed))):
        spec = SPECS[task]
        df = load_demo_table(task).frame
        y = df[spec.target].astype(float).to_numpy()
        y = np.log(y) if task == "shelf_life" else y.astype(int)
        pipe = Pipeline([("pre", make_preprocessor(spec)), ("model", est)])
        pipe.fit(to_model_frame(df, spec), y)
        out[task] = Model(pipe, {
            "name": DEMO_MODEL_NAMES[task], "task": task, "algorithm": "random_forest (test)",
            "data_origin": "synthetic", "is_validated": False,
            "domain": domain_of(df, task)})
    return out
