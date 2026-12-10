"""End-to-end recommendation on an in-memory DB (real curated + synthetic library) with fast models."""

import pytest
from sqlalchemy.orm import Session

from packrec.core.settings import REPO_ROOT
from packrec.data.loaders import load_dataset
from packrec.db.base import Base
from packrec.optimization import load_profiles
from packrec.recommendation import RecommendationRequest, RecommendationService, Repository
from packrec.recommendation.schemas import RequestError
from packrec.rules import load_rules
from tests.helpers import sqlite_engine
from tests.ml_fixtures import quick_models


@pytest.fixture(scope="module")
def repo():
    engine = sqlite_engine()
    Base.metadata.create_all(engine)
    session = Session(engine)
    load_dataset(session, REPO_ROOT / "data" / "curated",
                 REPO_ROOT / "data" / "synthetic" / "library")
    yield Repository(session)
    session.close()
    engine.dispose()


@pytest.fixture(scope="module")
def service():
    return RecommendationService(quick_models(), load_rules(), load_profiles())


def run(repo, service, **kw):
    req = RecommendationRequest(**kw)
    return service.recommend(req, repo.food(req.commodity), repo.structures())


CHICKEN = dict(commodity="Chicken breast (skinless)", storage_temp_c=4, storage_rh_percent=85,
               transport_mode="regional", target_shelf_life_days=10)


def test_repository_prefers_real_values_and_derives_features(repo):
    thigh = repo.food("Chicken thigh (with skin)")
    assert thigh.ph == pytest.approx(6.02)  # the real study value, not the synthetic default
    origins = {e.field: e.origin for e in thigh.evidence}
    assert origins["ph_min"] == "real" and origins["moisture"] == "real"
    assert origins["water_activity"] == "synthetic"
    s = {x.name: x for x in repo.structures()}
    assert s["SYN PET/ALU/LDPE laminate pouch"].light_barrier is True
    assert s["SYN LDPE bag 50um"].light_barrier is False
    assert s["SYN LDPE bag 50um"].otr_cm3_m2_day_atm == pytest.approx(3500)
    real = s["HDPE pouch, Boss NT42N (Ntzimani 2023)"]
    assert real.otr_cm3_m2_day_atm is None and not real.is_synthetic


def test_chicken_recommendation_is_consistent_and_explained(repo, service):
    r = run(repo, service, **CHICKEN)
    assert r.top is not None and r.top.status == "recommended"
    for c in r.ranked:  # hybrid rule: both models must agree
        assert c.suitability_probability >= 0.5
        assert c.predicted_shelf_life_days >= 10
    structures = [r.top.structure] + [a.structure for a in r.alternatives]
    assert len(structures) == len(set(structures))
    reasons = {c.structure: " ".join(c.exclusion_reasons) for c in r.excluded}
    assert "R-H03" in reasons["SYN PVC overwrap on EPS tray"]
    assert "insufficient packaging data" in reasons["HDPE pouch, Boss NT42N (Ntzimani 2023)"]
    assert r.explanation and "Recommended" in r.explanation[1]
    assert "NOT validated" in r.versions["suitability_model"]
    assert r.versions["weights_illustrative"] is True
    assert "not food-safety or regulatory certification" in r.disclaimer
    assert {e.origin for e in r.evidence} == {"real", "synthetic"}
    assert sum(r.top.contributions.values()) == pytest.approx(r.top.total_score, abs=1e-3)


def test_produce_is_never_vacuum_packed(repo, service):
    r = run(repo, service, commodity="Strawberry", storage_temp_c=2, storage_rh_percent=92,
            transport_mode="local", target_shelf_life_days=3)
    assert all(c.atmosphere != "vacuum" for c in r.ranked)


def test_impossible_target_gives_no_top_pick_and_says_so(repo, service):
    r = run(repo, service, **{**CHICKEN, "target_shelf_life_days": 400})
    assert r.top is None and r.alternatives == []
    assert "No option passed" in " ".join(r.explanation)


def test_weight_profile_is_applied(repo, service):
    a = run(repo, service, **CHICKEN, weight_profile="cost_first")
    assert a.versions["weight_profile"] == "cost_first"
    with pytest.raises(RequestError, match="unknown weight profile"):
        run(repo, service, **CHICKEN, weight_profile="nope")


@pytest.mark.parametrize("bad", [dict(transport_mode="air_freight"), dict(storage_rh_percent=120),
                                 dict(target_shelf_life_days=0), dict(storage_temp_c=90)])
def test_invalid_requests_are_rejected(bad):
    with pytest.raises(RequestError):
        RecommendationRequest(**{**CHICKEN, **bad})
