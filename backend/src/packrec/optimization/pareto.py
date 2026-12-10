"""Pareto (non-dominated) front: the first building block for a future NSGA-II strategy."""

from __future__ import annotations

from packrec.optimization.base import CRITERIA, CandidateScores


def _oriented(c: CandidateScores) -> list[float]:
    """Values turned so that larger is always better; unknown is worst (-inf)."""
    out = []
    for crit in CRITERIA:
        v = c.values.get(crit.name)
        if v is None:
            out.append(float("-inf"))
        else:
            out.append(v if crit.direction == "max" else -v)
    return out


def dominates(a: list[float], b: list[float]) -> bool:
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def pareto_front(candidates: list[CandidateScores]) -> set[str]:
    """IDs of candidates that no other candidate beats on every criterion at once."""
    pts = {c.candidate_id: _oriented(c) for c in candidates}
    return {cid for cid, p in pts.items()
            if not any(dominates(q, p) for oid, q in pts.items() if oid != cid)}
