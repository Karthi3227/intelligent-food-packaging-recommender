"""Optimizer interface: criteria, weight profiles, and the RankingStrategy protocol.

The optimizer is an algorithm, not an ML model. It is pure (plain values in, ranking out) and
strategy-based, so a Pareto/NSGA-II strategy can replace the weighted sum without changing callers.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from packrec.core.settings import REPO_ROOT

DEFAULT_PROFILES_DIR = REPO_ROOT / "config" / "weights"


@dataclass(frozen=True)
class Criterion:
    name: str
    label: str
    direction: str  # "max" or "min"
    unit: str = ""


CRITERIA: tuple[Criterion, ...] = (
    Criterion("suitability", "Predicted suitability", "max", "probability"),
    Criterion("shelf_life_margin", "Shelf-life margin vs target", "max", "predicted / target, capped at 2"),
    Criterion("cost", "Packaging cost", "min", "cost index per m2"),
    Criterion("recyclability", "Recyclability", "max", "0 = not recyclable … 1 = widely"),
    Criterion("carbon", "Material carbon intensity", "min", "kg CO2e per kg packaging"),
)
CRITERIA_BY_NAME = {c.name: c for c in CRITERIA}


class ProfileError(ValueError):
    pass


@dataclass(frozen=True)
class WeightProfile:
    name: str
    description: str
    weights: dict[str, float]
    illustrative: bool = True

    def __post_init__(self):
        unknown = set(self.weights) - set(CRITERIA_BY_NAME)
        if unknown:
            raise ProfileError(f"profile {self.name!r}: unknown criteria {sorted(unknown)}")
        if any((not isinstance(w, (int, float))) or w < 0 or math.isnan(w)
               for w in self.weights.values()):
            raise ProfileError(f"profile {self.name!r}: weights must be non-negative numbers")
        if sum(self.weights.values()) <= 0:
            raise ProfileError(f"profile {self.name!r}: weights sum to zero")

    @property
    def normalized(self) -> dict[str, float]:
        total = sum(self.weights.values())
        return {c.name: self.weights.get(c.name, 0.0) / total for c in CRITERIA}


def load_profiles(directory: Path = DEFAULT_PROFILES_DIR) -> dict[str, WeightProfile]:
    profiles = {}
    for path in sorted(Path(directory).glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        p = WeightProfile(d["name"], d.get("description", ""), dict(d["weights"]),
                          bool(d.get("illustrative", True)))
        profiles[p.name] = p
    if not profiles:
        raise ProfileError(f"no weight profiles in {directory}")
    return profiles


@dataclass(frozen=True)
class CandidateScores:
    """Raw criterion values for one feasible candidate. ``None`` = unknown."""
    candidate_id: str
    values: dict[str, float | None]


@dataclass(frozen=True)
class RankedCandidate:
    candidate_id: str
    rank: int
    total_score: float  # 0..1
    normalized: dict[str, float]  # per criterion, 0 (worst in set) .. 1 (best in set)
    contributions: dict[str, float]  # weight * normalized; sums to total_score
    pareto_optimal: bool
    missing: tuple[str, ...] = field(default=())


class RankingStrategy(Protocol):
    name: str

    def rank(self, candidates: list[CandidateScores], profile: WeightProfile
             ) -> list[RankedCandidate]: ...


def normalize(values: list[float | None], direction: str) -> list[float]:
    """Min-max within the candidate set; 1 = best. Unknown values score 0 (worst)."""
    known = [v for v in values if v is not None and not math.isnan(v)]
    if not known:
        return [0.0] * len(values)
    lo, hi = min(known), max(known)
    out = []
    for v in values:
        if v is None or math.isnan(v):
            out.append(0.0)
        elif hi == lo:
            out.append(1.0)
        else:
            x = (v - lo) / (hi - lo)
            out.append(x if direction == "max" else 1.0 - x)
    return out
