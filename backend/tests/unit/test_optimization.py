import pytest

from packrec.optimization import (
    CandidateScores,
    WeightedSumStrategy,
    WeightProfile,
    load_profiles,
    pareto_front,
)
from packrec.optimization.base import ProfileError, normalize

CHEAP = CandidateScores("cheap", {"suitability": 0.7, "shelf_life_margin": 1.1, "cost": 0.03,
                                  "recyclability": 1.0, "carbon": 2.0})
LONG = CandidateScores("long-life", {"suitability": 0.9, "shelf_life_margin": 2.0, "cost": 0.20,
                                     "recyclability": 0.0, "carbon": 3.8})
WORSE = CandidateScores("dominated", {"suitability": 0.6, "shelf_life_margin": 1.0, "cost": 0.25,
                                      "recyclability": 0.0, "carbon": 4.0})


def test_normalize_directions_ties_and_unknowns():
    assert normalize([1.0, 3.0, 2.0], "max") == [0.0, 1.0, 0.5]
    assert normalize([1.0, 3.0], "min") == [1.0, 0.0]
    assert normalize([5.0, 5.0], "min") == [1.0, 1.0]
    assert normalize([None, 2.0, 4.0], "max") == [0.0, 0.0, 1.0]


def test_weights_change_the_ranking():
    s = WeightedSumStrategy()
    cost_first = WeightProfile("c", "", {"cost": 1.0})
    life_first = WeightProfile("l", "", {"shelf_life_margin": 1.0, "suitability": 1.0})
    assert s.rank([CHEAP, LONG], cost_first)[0].candidate_id == "cheap"
    assert s.rank([CHEAP, LONG], life_first)[0].candidate_id == "long-life"


def test_contributions_sum_to_total_and_ranks_are_dense():
    ranked = WeightedSumStrategy().rank([CHEAP, LONG, WORSE], load_profiles()["balanced"])
    assert [r.rank for r in ranked] == [1, 2, 3]
    for r in ranked:
        assert sum(r.contributions.values()) == pytest.approx(r.total_score, abs=1e-3)
        assert 0.0 <= r.total_score <= 1.0


def test_pareto_front_excludes_dominated():
    assert pareto_front([CHEAP, LONG, WORSE]) == {"cheap", "long-life"}
    ranked = WeightedSumStrategy().rank([CHEAP, LONG, WORSE], load_profiles()["balanced"])
    assert {r.candidate_id: r.pareto_optimal for r in ranked}["dominated"] is False


def test_profiles_are_illustrative_and_validated():
    profiles = load_profiles()
    assert {"balanced", "cost_first", "shelf_life_first", "sustainability_first"} <= set(profiles)
    assert all(p.illustrative for p in profiles.values())
    for p in profiles.values():
        assert sum(p.normalized.values()) == pytest.approx(1.0)
    with pytest.raises(ProfileError, match="unknown"):
        WeightProfile("x", "", {"taste": 1.0})
    with pytest.raises(ProfileError, match="non-negative"):
        WeightProfile("x", "", {"cost": -1.0})
    with pytest.raises(ProfileError, match="zero"):
        WeightProfile("x", "", {"cost": 0.0})


def test_empty_candidate_list():
    assert WeightedSumStrategy().rank([], load_profiles()["balanced"]) == []
