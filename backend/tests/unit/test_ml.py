import numpy as np
import pandas as pd
import pytest

from packrec.data.validation import SyntheticDataError
from packrec.ml import candidates as cand_mod
from packrec.ml.datasets import InsufficientRealDataError, load_demo_table, load_real_table
from packrec.ml.evaluate import CandidateResult, _select, evaluate_task, tree_spread
from packrec.ml.inference import Model
from packrec.ml.registry import load_model, save_model
from packrec.ml.train import train_demo_task
from tests.ml_fixtures import quick_models


@pytest.fixture(scope="module")
def small_shelf_eval():
    """A fast evaluation: small forests on 40 groups (keeps the protocol, cuts the cost)."""
    mp = pytest.MonkeyPatch()
    mp.setattr(cand_mod, "N_TREES", 25)
    table = load_demo_table("shelf_life")
    keep = sorted(table.frame["group_id"].unique())[::2][:40]
    small = table.__class__(table.task, table.data_origin,
                            table.frame[table.frame["group_id"].isin(keep)], table.path,
                            table.sha256, table.generator_version)
    ev = evaluate_task(small, seed=1)
    mp.undo()
    return ev


def test_demo_loader_refuses_mixed_origin(tmp_path):
    df = load_demo_table("shelf_life").frame.head(5).copy()
    df.loc[0, "data_origin"] = "real"
    df.to_csv(tmp_path / "SYNTHETIC_shelf_life_scenarios.csv", index=False)
    with pytest.raises(SyntheticDataError):
        load_demo_table("shelf_life", tmp_path)


@pytest.mark.parametrize("task", ["shelf_life", "suitability"])
def test_real_path_refuses_insufficient_data(task):
    with pytest.raises(InsufficientRealDataError, match="No real model was trained"):
        load_real_table(task)


def test_holdout_groups_never_overlap_dev_groups(small_shelf_eval):
    ev = small_shelf_eval
    assert ev.dev_groups and ev.test_groups
    assert not ev.dev_groups & ev.test_groups


def test_models_beat_naive_baselines(small_shelf_eval):
    ev = small_shelf_eval
    assert ev.beats_baseline
    best_baseline = min(r.test["mae_ln"] for r in ev.results if r.is_baseline)
    assert ev.result(ev.selected).test["mae_ln"] < best_baseline


def test_loco_reports_every_commodity(small_shelf_eval):
    loco = small_shelf_eval.loco
    assert loco["worst"] in loco["per_commodity"]
    assert len(loco["per_commodity"]) >= 10


def _res(name, mean, std, baseline=False):
    return CandidateResult(name, "", baseline, {}, {"roc_auc": (mean, std)}, {})


def test_selection_rule_keeps_rf_within_one_sd_and_never_picks_baselines():
    within = [_res("baseline_majority", 0.99, 0.0, True), _res("random_forest", 0.85, 0.01),
              _res("xgboost", 0.855, 0.01)]
    assert _select("suitability", within)[0] == "random_forest"
    outside = [_res("random_forest", 0.80, 0.01), _res("xgboost", 0.87, 0.01)]
    assert _select("suitability", outside)[0] == "xgboost"


def test_registry_round_trip_and_guards(tmp_path):
    m = quick_models(n_trees=5)["shelf_life"]
    frame = load_demo_table("shelf_life").frame.head(20)
    meta = {**m.metadata, "features": {}, "training_data": {}, "evaluation": {},
            "library_versions": {}}
    save_model(m.pipeline, meta, tmp_path)
    pipe, md = load_model(meta["name"], tmp_path)
    again = Model(pipe, md)
    np.testing.assert_allclose(again.predict_days(frame)[0], m.predict_days(frame)[0])
    with pytest.raises(ValueError, match="never be marked validated"):
        save_model(m.pipeline, {**meta, "is_validated": True}, tmp_path)
    with pytest.raises(ValueError, match="DEMO-"):
        save_model(m.pipeline, {**meta, "name": "shelf-life-v1"}, tmp_path)


def test_tree_spread_brackets_and_domain_flags():
    m = quick_models(n_trees=10)["shelf_life"]
    frame = load_demo_table("shelf_life").frame.head(30)
    days, lo, hi = m.predict_days(frame)
    assert (lo <= hi).all() and (days > 0).all()
    row = frame.iloc[0].to_dict()
    assert m.domain_warnings(row) == []
    lo_t, hi_t = m.metadata["domain"]["numeric_ranges"]["storage_temp_c"]
    assert any("storage_temp_c" in w for w in m.domain_warnings({**row, "storage_temp_c": hi_t + 20}))
    assert m.domain_warnings({**row, "storage_temp_c": hi_t * 1.005}) == []  # rounding slack
    assert any("not in the training data" in w for w in m.domain_warnings({**row, "commodity": "Kiwi"}))
    assert tree_spread(quick_models(5)["suitability"].pipeline, frame.head(2)) is None


def test_train_demo_task_writes_unvalidated_demo_model(tmp_path, monkeypatch):
    monkeypatch.setattr(cand_mod, "N_TREES", 15)
    table = load_demo_table("suitability")
    keep = sorted(table.frame["group_id"].unique())[::3]
    small = table.__class__(table.task, table.data_origin,
                            table.frame[table.frame["group_id"].isin(keep)], table.path,
                            table.sha256, table.generator_version)
    tt = train_demo_task("suitability", models_dir=tmp_path, table=small)
    md = tt.metadata
    assert md["name"].startswith("DEMO-") and md["is_validated"] is False
    assert md["data_origin"] == "synthetic" and "NOT real-world accuracy" in md["warning"]
    assert md["training_data"]["sha256"] == table.sha256
    assert md["algorithm"] in {"decision_tree", "random_forest", "xgboost"}
    assert (tmp_path / md["name"] / "model.joblib").exists()
    proba = Model(*load_model(md["name"], tmp_path)).predict_proba(small.frame.head(10))
    assert ((proba >= 0) & (proba <= 1)).all()
