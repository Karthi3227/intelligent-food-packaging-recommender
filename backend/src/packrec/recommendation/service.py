"""Hybrid recommendation orchestrator (pure: no DB access; the repository supplies records).

Flow: request rules → candidate generation → hard rules (exclude) → ML suitability + shelf life
→ out-of-domain flags → optimizer ranking of predicted-suitable candidates → explanation.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from packrec.features.build import interpolate_respiration
from packrec.ml.inference import Model
from packrec.optimization import CRITERIA, CandidateScores, WeightedSumStrategy, WeightProfile
from packrec.optimization.base import CRITERIA_BY_NAME, RankingStrategy
from packrec.recommendation.repository import RECYCLABILITY_SCORE
from packrec.recommendation.schemas import (
    CandidateOutcome,
    Evidence,
    FoodRecord,
    RecommendationRequest,
    RecommendationResult,
    RequestError,
    StructureRecord,
)
from packrec.rules.engine import FIRED, NOT_EVALUABLE, RuleSet, evaluate

# Common commercial atmosphere options per category: (atmosphere, O2 %, CO2 %).
ATMOSPHERE_OPTIONS: dict[str, list[tuple[str, float, float]]] = {
    "chilled_meat_poultry": [("air", 21, 0), ("vacuum", 0, 0), ("map", 0, 30), ("map", 0, 60),
                             ("map", 70, 30)],
    "dairy_cheese": [("air", 21, 0), ("vacuum", 0, 0), ("map", 0, 30), ("map", 0, 50)],
    "fresh_fruits_vegetables": [("air", 21, 0), ("vacuum", 0, 0), ("map", 5, 10),
                                ("map", 3, 15)],
    "dry_snacks": [("air", 21, 0), ("map", 1, 0)],  # MAP for snacks = nitrogen flush
}
RED_MEAT_ONLY_HIGH_O2 = ("Beef", "Pork")  # high-O2 MAP is a red-meat colour practice
REQUIRED_PACKAGING = ("otr_cm3_m2_day_atm", "wvtr_g_m2_day", "total_thickness_um",
                      "is_heat_sealable", "tensile_strength_mpa")
SHELF_LIFE_MARGIN_CAP = 2.0
SUITABILITY_THRESHOLD = 0.5
MAX_ALTERNATIVES = 4

DISCLAIMER = ("Decision support only, not food-safety or regulatory certification. The models "
              "are DEMONSTRATION models trained on SYNTHETIC data and are not validated; "
              "verify any choice with shelf-life testing.")
LIMITATIONS = [
    "Suitability and shelf-life predictions come from DEMO models trained on synthetic "
    "scenarios; their scores measure agreement with a simulator, not real-world accuracy.",
    "The packaging library (barrier, strength, cost, recyclability, carbon) is synthetic "
    "unless an evidence entry says 'real'.",
    "Optimization weights are illustrative, not scientifically validated.",
    "Cost is compared per m² of material; pack size, format and processing costs are ignored.",
    "Carbon intensity is per kg of packaging material, not per pack.",
]


def _isnan(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


class RecommendationService:
    def __init__(self, models: dict[str, Model], rules: RuleSet,
                 profiles: dict[str, WeightProfile], strategy: RankingStrategy | None = None,
                 suitability_threshold: float = SUITABILITY_THRESHOLD):
        self.suit = models["suitability"]
        self.shelf = models["shelf_life"]
        self.rules = rules
        self.profiles = profiles
        self.strategy = strategy or WeightedSumStrategy()
        self.threshold = suitability_threshold

    # --- helpers -----------------------------------------------------------------------
    def _atmospheres(self, food: FoodRecord) -> list[tuple[str, float, float]]:
        opts = ATMOSPHERE_OPTIONS.get(food.category, [("air", 21, 0)])
        return [o for o in opts
                if not (o[1] > 21 and not food.name.startswith(RED_MEAT_ONLY_HIGH_O2))]

    @staticmethod
    def _row(req: RecommendationRequest, food: FoodRecord, s: StructureRecord,
             atm: tuple[str, float, float], respiration: float) -> dict:
        return {
            "commodity": food.name, "category": food.category,
            "moisture_g100g": food.moisture_g100g, "fat_g100g": food.fat_g100g,
            "protein_g100g": food.protein_g100g, "ph": food.ph,
            "water_activity": food.water_activity, "respiration_rate_mg_kg_h": respiration,
            "structure": s.name, "package_format": s.package_format,
            "otr_cm3_m2_day_atm": s.otr_cm3_m2_day_atm, "wvtr_g_m2_day": s.wvtr_g_m2_day,
            "total_thickness_um": s.total_thickness_um, "n_layers": s.n_layers,
            "is_multilayer": s.is_multilayer, "light_barrier": s.light_barrier,
            "atmosphere": atm[0], "gas_o2_percent": float(atm[1]),
            "gas_co2_percent": float(atm[2]),
            "storage_temp_c": req.storage_temp_c, "storage_rh_percent": req.storage_rh_percent,
            "tensile_strength_mpa": s.tensile_strength_mpa,
            "seal_strength_n15mm": s.seal_strength_n15mm,
            "is_heat_sealable": s.is_heat_sealable, "transport_mode": req.transport_mode,
            "target_shelf_life_days": req.target_shelf_life_days,
            "recyclability_class": s.recyclability_class,
        }

    # --- main entry ----------------------------------------------------------------------
    def recommend(self, req: RecommendationRequest, food: FoodRecord,
                  structures: list[StructureRecord]) -> RecommendationResult:
        if req.weight_profile not in self.profiles:
            raise RequestError(f"unknown weight profile {req.weight_profile!r}; "
                               f"available: {sorted(self.profiles)}")
        profile = self.profiles[req.weight_profile]
        request_ctx = {"commodity": food.name, "category": food.category,
                       "storage_temp_c": req.storage_temp_c,
                       "storage_rh_percent": req.storage_rh_percent,
                       "transport_mode": req.transport_mode}
        request_warnings = [f"{o.rule_id}: {o.message}" for o in
                            evaluate(self.rules, request_ctx, "request") if o.status == FIRED]
        respiration = (interpolate_respiration(food.respiration_points, req.storage_temp_c)
                       if food.respiration_points else 0.0)
        if food.respiration_points:
            t = [p[0] for p in food.respiration_points]
            if not min(t) <= req.storage_temp_c <= max(t):
                request_warnings.append(
                    f"respiration rate extrapolated outside measured {min(t):g}-{max(t):g} °C")

        excluded: list[CandidateOutcome] = []
        not_assessed: list[str] = []
        feasible: list[tuple[CandidateOutcome, dict]] = []
        for s in structures:
            missing = [f for f in REQUIRED_PACKAGING if _isnan(getattr(s, f))]
            origin = "synthetic" if s.is_synthetic else ("real" if s.evidence else "unknown")
            if missing:
                excluded.append(CandidateOutcome(
                    f"{s.name}|any", s.name, "any", float("nan"), float("nan"), "excluded",
                    exclusion_reasons=[f"insufficient packaging data: {', '.join(missing)} "
                                       "not available, so it cannot be assessed"],
                    data_origin=origin))
                continue
            for atm in self._atmospheres(food):
                cid = f"{s.name}|{atm[0]} O2 {atm[1]:g}% CO2 {atm[2]:g}%"
                if not self.suit.in_domain_combination(food.category, s.name, atm[0]):
                    not_assessed.append(f"{s.name} with {atm[0]}")
                    continue
                row = self._row(req, food, s, atm, respiration)
                outcomes = evaluate(self.rules, row, "candidate")
                cand = CandidateOutcome(
                    cid, s.name, atm[0], float(atm[1]), float(atm[2]), "ranked",
                    exclusion_reasons=[f"{o.rule_id}: {o.message}" for o in outcomes
                                       if o.excludes],
                    warnings=[f"{o.rule_id}: {o.message}" for o in outcomes
                              if o.status == FIRED and o.severity == "soft"],
                    rules_not_evaluable=[f"{o.rule_id}: {o.message}" for o in outcomes
                                         if o.status == NOT_EVALUABLE],
                    data_origin=origin)
                if cand.exclusion_reasons:
                    cand.status = "excluded"
                    excluded.append(cand)
                else:
                    feasible.append((cand, row))
        not_assessed = sorted(set(not_assessed))

        suitable: list[tuple[CandidateOutcome, dict]] = []
        unsuitable: list[CandidateOutcome] = []
        disagree: list[CandidateOutcome] = []
        if feasible:
            frame = pd.DataFrame([r for _, r in feasible])
            proba = self.suit.predict_proba(frame)
            days, lo, hi = self.shelf.predict_days(frame)
            for i, (cand, row) in enumerate(feasible):
                cand.suitability_probability = round(float(proba[i]), 3)
                cand.predicted_shelf_life_days = round(float(days[i]), 1)
                if lo is not None:
                    cand.shelf_life_spread_days = (round(float(lo[i]), 1), round(float(hi[i]), 1))
                ood = self.suit.domain_warnings(row) + self.shelf.domain_warnings(row)
                cand.out_of_domain = list(dict.fromkeys(ood))
                cand.criteria = {
                    "suitability": cand.suitability_probability,
                    "shelf_life_margin": round(min(days[i] / req.target_shelf_life_days,
                                                   SHELF_LIFE_MARGIN_CAP), 3),
                    "cost": row_cost(row, structures),
                    "recyclability": RECYCLABILITY_SCORE.get(row["recyclability_class"]),
                    "carbon": next(s.carbon_kgco2e_per_kg for s in structures
                                   if s.name == row["structure"]),
                }
                if proba[i] >= self.threshold and days[i] >= req.target_shelf_life_days:
                    suitable.append((cand, row))
                elif proba[i] >= self.threshold:
                    # Hybrid safety rule: recommend only when BOTH models agree.
                    cand.status = "models_disagree"
                    cand.warnings.append(
                        f"MODEL-CONFLICT: the classifier rates it suitable "
                        f"({proba[i]:.0%}) but predicted shelf life {days[i]:.1f} days is below "
                        f"the {req.target_shelf_life_days:g}-day target")
                    disagree.append(cand)
                else:
                    cand.status = "predicted_unsuitable"
                    unsuitable.append(cand)

        ranked = self.strategy.rank(
            [CandidateScores(c.candidate_id, c.criteria) for c, _ in suitable], profile)
        by_id = {c.candidate_id: c for c, _ in suitable}
        ordered: list[CandidateOutcome] = []
        for r in ranked:
            c = by_id[r.candidate_id]
            c.rank, c.total_score, c.pareto_optimal = r.rank, r.total_score, r.pareto_optimal
            c.normalized, c.contributions = r.normalized, r.contributions
            ordered.append(c)

        # Top pick + alternatives: the best variant of each distinct structure.
        seen: set[str] = set()
        shortlist: list[CandidateOutcome] = []
        for c in ordered:
            if c.structure not in seen:
                seen.add(c.structure)
                shortlist.append(c)
        top = shortlist[0] if shortlist else None
        alternatives = shortlist[1:1 + MAX_ALTERNATIVES]
        if top:
            top.status = "recommended"
        for a in alternatives:
            a.status = "alternative"
        unsuitable.sort(key=lambda c: -(c.suitability_probability or 0))
        disagree.sort(key=lambda c: -(c.predicted_shelf_life_days or 0))

        evidence = list(food.evidence)
        if top:
            evidence += next(s.evidence for s in structures if s.name == top.structure)
        limitations = list(LIMITATIONS)
        if top and top.out_of_domain:
            limitations.append("The top option has inputs outside the models' training domain; "
                               "treat its predictions with extra caution.")

        return RecommendationResult(
            request=req, top=top, alternatives=alternatives, ranked=ordered,
            models_disagree=disagree, predicted_unsuitable=unsuitable, excluded=excluded, not_assessed=not_assessed,
            request_warnings=request_warnings,
            explanation=self._explain(req, food, top, alternatives, ordered, excluded,
                                      unsuitable, disagree, profile),
            evidence=evidence, limitations=limitations,
            versions={"suitability_model": self.suit.label, "shelf_life_model": self.shelf.label,
                      "rules_version": self.rules.version, "weight_profile": profile.name,
                      "weights_illustrative": profile.illustrative,
                      "ranking_strategy": self.strategy.name},
            disclaimer=DISCLAIMER)

    def _explain(self, req, food, top, alternatives, ordered, excluded, unsuitable, disagree,
                 profile) -> list[str]:
        n_total = len(ordered) + len(excluded) + len(unsuitable) + len(disagree)
        lines = [f"{n_total} packaging options were assessed for {food.name} at "
                 f"{req.storage_temp_c:g} °C / {req.storage_rh_percent:g} % RH, "
                 f"{req.transport_mode.replace('_', '-')} transport, target "
                 f"{req.target_shelf_life_days:g} days: {len(excluded)} excluded by food-science "
                 f"rules or missing data, {len(unsuitable)} predicted unsuitable, "
                 f"{len(disagree)} where the two models disagree, {len(ordered)} ranked "
                 "(both models agree it meets the target)."]
        if top is None:
            lines.append("No option passed the rules with both models agreeing that it meets "
                         "the target. Consider a shorter target, colder storage, or a different "
                         "transport mode.")
            if disagree:
                best = disagree[0]
                lines.append(f"Closest option: {best.structure} with {best.atmosphere} "
                             f"(suitability {best.suitability_probability:.0%}, predicted "
                             f"{best.predicted_shelf_life_days:g} days). Shelf-life testing "
                             "would be needed before relying on it.")
            return lines
        lines.append(
            f"Recommended: {top.structure} with {top.atmosphere}"
            + (f" (O2 {top.gas_o2_percent:g} %, CO2 {top.gas_co2_percent:g} %)"
               if top.atmosphere == "map" else "")
            + f". Suitability probability {top.suitability_probability:.0%}; predicted shelf "
            f"life {top.predicted_shelf_life_days:g} days"
            + (f" (tree spread {top.shelf_life_spread_days[0]:g}–"
               f"{top.shelf_life_spread_days[1]:g})" if top.shelf_life_spread_days else "")
            + f" vs target {req.target_shelf_life_days:g}.")
        contrib = sorted(top.contributions.items(), key=lambda kv: -kv[1])
        lines.append(f"Score {top.total_score:.2f} with the '{profile.name}' weights "
                     "(illustrative): " + ", ".join(
                         f"{CRITERIA_BY_NAME[k].label.lower()} {v:.2f}" for k, v in contrib) + ".")
        if alternatives:
            nxt = alternatives[0]
            diffs = {k: top.normalized[k] - nxt.normalized[k] for k in top.normalized}
            win = max(diffs, key=diffs.get)
            lose = min(diffs, key=diffs.get)
            msg = (f"It ranks above {nxt.structure} (score {nxt.total_score:.2f}) mainly on "
                   f"{CRITERIA_BY_NAME[win].label.lower()}")
            if diffs[lose] < 0:
                msg += f", although {nxt.structure} is better on {CRITERIA_BY_NAME[lose].label.lower()}"
            lines.append(msg + ".")
        if not alternatives:
            lines.append("Only one packaging structure qualified, so the weight profile cannot "
                         "change the choice.")
        if top.pareto_optimal:
            lines.append("It is Pareto-optimal: no other option is at least as good on every "
                         "criterion and better on one.")
        if top.warnings:
            lines.append("Warnings: " + " ".join(top.warnings))
        if top.out_of_domain:
            lines.append("Out of training domain: " + "; ".join(top.out_of_domain) + ".")
        return lines


def row_cost(row: dict, structures: list[StructureRecord]) -> float | None:
    return next(s.cost_index_per_m2 for s in structures if s.name == row["structure"])
