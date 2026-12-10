import inspect

import pytest
import yaml

from packrec.rules import engine
from packrec.rules.engine import FIRED, NOT_EVALUABLE, PASSED, RuleConfigError, evaluate, load_rules


@pytest.fixture(scope="module")
def rules():
    return load_rules()


def _by_id(outcomes):
    return {o.rule_id: o for o in outcomes}


BASE = {"commodity": "Mushroom (white button)", "category": "fresh_fruits_vegetables",
        "respiration_rate_mg_kg_h": 30.0, "otr_cm3_m2_day_atm": 2.4, "wvtr_g_m2_day": 7.0,
        "is_heat_sealable": True, "atmosphere": "map", "transport_mode": "local",
        "storage_temp_c": 4.0, "tensile_strength_mpa": 50.0, "light_barrier": False,
        "fat_g100g": 0.3, "moisture_g100g": 92.0, "recyclability_class": "widely_recyclable"}


def test_default_rules_load_with_unique_ids_and_both_severities(rules):
    ids = [r.id for r in rules.rules]
    assert len(ids) == len(set(ids)) and rules.version
    assert {r.severity for r in rules.rules} == {"hard", "soft"}
    assert all(r.rationale and r.source for r in rules.rules)


def test_fast_respiring_produce_in_barrier_pack_is_excluded(rules):
    o = _by_id(evaluate(rules, BASE))["R-H01"]
    assert o.status == FIRED and o.excludes and "anaerobic" in o.message
    open_film = _by_id(evaluate(rules, {**BASE, "otr_cm3_m2_day_atm": 21670.0}))["R-H01"]
    assert open_film.status == PASSED


def test_vacuum_produce_and_unsealed_transport_rules(rules):
    assert _by_id(evaluate(rules, {**BASE, "atmosphere": "vacuum"}))["R-H02"].excludes
    unsealed = {**BASE, "is_heat_sealable": False, "transport_mode": "long_distance"}
    assert _by_id(evaluate(rules, unsealed))["R-H03"].excludes
    assert _by_id(evaluate(rules, {**unsealed, "transport_mode": "local"}))["R-H03"].status == PASSED


def test_snack_rules(rules):
    snack = {**BASE, "category": "dry_snacks", "wvtr_g_m2_day": 208.0, "fat_g100g": 34.0,
             "respiration_rate_mg_kg_h": 0.0}
    out = _by_id(evaluate(rules, snack))
    assert out["R-H05"].excludes
    assert out["R-S04"].status == FIRED and not out["R-S04"].excludes  # soft = warning only


def test_missing_value_is_not_evaluable_never_silently_passed(rules):
    o = _by_id(evaluate(rules, {**BASE, "otr_cm3_m2_day_atm": None}))["R-H01"]
    assert o.status == NOT_EVALUABLE and not o.excludes and "unknown" in o.message


def test_request_scope_rules_are_separate(rules):
    out = _by_id(evaluate(rules, {"commodity": "Tomato", "category": "fresh_fruits_vegetables",
                                  "storage_temp_c": 5.0}, "request"))
    assert out["R-S03"].status == FIRED
    assert "R-H01" not in out


@pytest.mark.parametrize("bad, match", [
    ({"id": "X", "title": "t", "severity": "fatal", "when": [{"field": "a", "op": "eq", "value": 1}],
      "message": "m", "rationale": "r", "source": "s"}, "severity"),
    ({"id": "X", "title": "t", "severity": "hard", "when": [{"field": "a", "op": "exec", "value": 1}],
      "message": "m", "rationale": "r", "source": "s"}, "bad condition"),
    ({"id": "X", "title": "t", "severity": "hard", "when": [{"field": "a", "op": "in", "value": 1}],
      "message": "m", "rationale": "r", "source": "s"}, "list"),
    ({"id": "X", "title": "t", "severity": "hard", "when": [{"field": "a", "op": "eq", "value": 1}],
      "message": "uses {secret}", "rationale": "r", "source": "s"}, "not in its conditions"),
    ({"id": "X", "severity": "hard", "when": [], "message": "m", "rationale": "r", "source": "s"},
     "missing"),
])
def test_malformed_rule_config_is_rejected(tmp_path, bad, match):
    p = tmp_path / "rules.yaml"
    p.write_text(yaml.safe_dump({"version": "t", "rules": [bad]}), encoding="utf-8")
    with pytest.raises(RuleConfigError, match=match):
        load_rules(p)


def test_engine_is_independent_of_simulator_and_never_evals():
    src = inspect.getsource(engine)
    assert "packrec.synthetic" not in src and "eval(" not in src.replace("_evaluate", "")
