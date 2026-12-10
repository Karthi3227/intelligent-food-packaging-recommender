"""Evaluate declarative rules against a plain context mapping.

Conditions use a fixed operator whitelist; nothing from the config is ever executed (no eval).
"""

from __future__ import annotations

import math
import string
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from packrec.core.settings import REPO_ROOT

DEFAULT_RULES = REPO_ROOT / "config" / "rules" / "rules.yaml"
SEVERITIES = ("hard", "soft")
SCOPES = ("candidate", "request")
UNARY = {"is_true", "is_false"}
OPS = {
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "in": lambda a, b: a in b,
    "not_in": lambda a, b: a not in b,
    "lt": lambda a, b: float(a) < float(b),
    "le": lambda a, b: float(a) <= float(b),
    "gt": lambda a, b: float(a) > float(b),
    "ge": lambda a, b: float(a) >= float(b),
    "is_true": lambda a, _: bool(a) is True,
    "is_false": lambda a, _: bool(a) is False,
}

FIRED, PASSED, NOT_EVALUABLE = "fired", "passed", "not_evaluable"


class RuleConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Condition:
    field: str
    op: str
    value: object = None


@dataclass(frozen=True)
class Rule:
    id: str
    title: str
    severity: str
    scope: str
    conditions: tuple[Condition, ...]
    message: str
    rationale: str
    source: str


@dataclass(frozen=True)
class RuleSet:
    version: str
    rules: tuple[Rule, ...]

    def by_scope(self, scope: str) -> tuple[Rule, ...]:
        return tuple(r for r in self.rules if r.scope == scope)


@dataclass(frozen=True)
class RuleOutcome:
    rule_id: str
    title: str
    severity: str
    status: str  # fired | passed | not_evaluable
    message: str
    rationale: str
    source: str

    @property
    def excludes(self) -> bool:
        return self.status == FIRED and self.severity == "hard"


def _parse_rule(raw: dict, i: int) -> Rule:
    where = f"rule #{i + 1} ({raw.get('id', '?')})"
    for key in ("id", "title", "severity", "when", "message", "rationale", "source"):
        if not raw.get(key):
            raise RuleConfigError(f"{where}: missing {key!r}")
    if raw["severity"] not in SEVERITIES:
        raise RuleConfigError(f"{where}: severity must be one of {SEVERITIES}")
    scope = raw.get("scope", "candidate")
    if scope not in SCOPES:
        raise RuleConfigError(f"{where}: scope must be one of {SCOPES}")
    conds = []
    for c in raw["when"]:
        if not isinstance(c, dict) or "field" not in c or c.get("op") not in OPS:
            raise RuleConfigError(f"{where}: bad condition {c!r}; ops are {sorted(OPS)}")
        if c["op"] not in UNARY and "value" not in c:
            raise RuleConfigError(f"{where}: condition {c!r} needs a value")
        if c["op"] in ("in", "not_in") and not isinstance(c["value"], list):
            raise RuleConfigError(f"{where}: {c['op']} needs a list value")
        conds.append(Condition(c["field"], c["op"], c.get("value")))
    fields = {f for _, f, _, _ in string.Formatter().parse(raw["message"]) if f}
    unknown = {f.split(".")[0].split("[")[0] for f in fields} - {c.field for c in conds} - {
        "commodity", "storage_temp_c", "transport_mode", "atmosphere", "structure"}
    if unknown:
        raise RuleConfigError(f"{where}: message uses fields not in its conditions: {unknown}")
    return Rule(raw["id"], raw["title"], raw["severity"], scope, tuple(conds),
                raw["message"], raw["rationale"], raw["source"])


def load_rules(path: Path = DEFAULT_RULES) -> RuleSet:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "version" not in data or not data.get("rules"):
        raise RuleConfigError("rules file needs 'version' and a non-empty 'rules' list")
    rules = tuple(_parse_rule(r, i) for i, r in enumerate(data["rules"]))
    ids = [r.id for r in rules]
    if len(ids) != len(set(ids)):
        raise RuleConfigError("duplicate rule ids")
    return RuleSet(str(data["version"]), rules)


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _evaluate_rule(rule: Rule, ctx: Mapping) -> RuleOutcome:
    def outcome(status: str, msg: str) -> RuleOutcome:
        return RuleOutcome(rule.id, rule.title, rule.severity, status, msg, rule.rationale,
                           rule.source)

    for c in rule.conditions:
        v = ctx.get(c.field)
        if _missing(v):
            return outcome(NOT_EVALUABLE, f"cannot evaluate: {c.field} is unknown")
        if not OPS[c.op](v, c.value):
            return outcome(PASSED, "")
    try:
        msg = rule.message.format_map({k: ctx.get(k) for k in ctx})
    except (KeyError, ValueError, TypeError):
        msg = rule.title
    return outcome(FIRED, msg)


def evaluate(ruleset: RuleSet, context: Mapping, scope: str = "candidate") -> list[RuleOutcome]:
    """Evaluate every rule of ``scope``. Returns all outcomes (fired, passed, not evaluable)."""
    return [_evaluate_rule(r, context) for r in ruleset.by_scope(scope)]
