"""Transparent weighted-sum ranking over min-max normalised criteria."""

from __future__ import annotations

from packrec.optimization.base import (
    CRITERIA,
    CandidateScores,
    RankedCandidate,
    WeightProfile,
    normalize,
)
from packrec.optimization.pareto import pareto_front


class WeightedSumStrategy:
    """score = Σ weight_c × normalised_c. Ties break by candidate id (deterministic)."""

    name = "weighted_sum"

    def rank(self, candidates: list[CandidateScores], profile: WeightProfile
             ) -> list[RankedCandidate]:
        if not candidates:
            return []
        weights = profile.normalized
        norm = {c.name: normalize([x.values.get(c.name) for x in candidates], c.direction)
                for c in CRITERIA}
        front = pareto_front(candidates)
        scored = []
        for i, cand in enumerate(candidates):
            n = {c.name: round(norm[c.name][i], 4) for c in CRITERIA}
            contrib = {k: round(weights[k] * v, 4) for k, v in n.items()}
            missing = tuple(c.name for c in CRITERIA if cand.values.get(c.name) is None)
            scored.append((round(sum(contrib.values()), 4), cand.candidate_id, n, contrib,
                           missing))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [RankedCandidate(cid, r, total, n, contrib, cid in front, missing)
                for r, (total, cid, n, contrib, missing) in enumerate(scored, start=1)]
