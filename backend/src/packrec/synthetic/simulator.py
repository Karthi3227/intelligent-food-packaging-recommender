"""SYNTHETIC shelf-life and suitability simulator.

A transparent, rule-based model built on documented food-packaging principles. Its constants
are **assumptions chosen for plausible orders of magnitude**, not fitted to data. It exists to
produce logically consistent demonstration data. It is not a validated predictive model.

shelf_life = base_life(commodity, air, T_ref) / Q10^((T - T_ref)/10) * packaging_factor

Packaging factor by mechanism:
* microbial (meat, cheese): vacuum / CO2-rich MAP extend life, scaled by how well the film
  holds the atmosphere: eff = 1 / (1 + OTR / OTR_half).
* respiration (produce): passive modified atmosphere works when film OTR matches the respiration
  rate. ratio = OTR / (K_EMA * R(T)). Too tight -> anaerobic penalty; too open -> no benefit.
* moisture_oxidation (snacks): life = min(moisture-gain time, oxidation time). Oxidation
  acceleration saturates with OTR, because once the pack is effectively open, more ingress no longer matters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from packrec.synthetic.packaging import StructureProps
from packrec.synthetic.params import CommodityParams

# --- assumed constants (documented in docs/data/synthetic_data.md) -------------------
OTR_HALF_VACUUM = 50.0
OTR_HALF_MAP = 100.0
VACUUM_GAIN_MEAT = 2.0  # extra multiple at perfect barrier
VACUUM_GAIN_CHEESE = 0.8
CO2_GAIN_PER_PCT_MEAT = 0.025
CO2_GAIN_PER_PCT_CHEESE = 0.02
HIGH_O2_PENALTY = 0.9  # lipid oxidation under high-O2 MAP
K_EMA = 150.0
EMA_LOW, EMA_HIGH = 0.3, 3.0
EMA_MAX_GAIN = 0.6
ANAEROBIC_FACTOR = 0.5
PRODUCE_MAP_BONUS = 1.1
PRODUCE_WATER_LOSS_WVTR = 100.0
PRODUCE_WATER_LOSS_FACTOR = 0.85
CHILLING_FACTOR = 0.6
SOFT_CHEESE_WVTR = 20.0
SOFT_CHEESE_DRYING_FACTOR = 0.8
SNACK_OX_OTR_REF = 500.0  # OTR at which oxidation reaches half its maximum acceleration
SNACK_OX_MAX_ACCEL = 3.0  # fully air-exposed oxidation is at most (1 + 3) = 4x faster
SNACK_N2_GAIN = 1.8
SNACK_LIGHT_GAIN = 1.3
SNACK_TEST_RH = 90.0
TRANSPORT_SEAL_MIN = {"local": 2.0, "regional": 4.0, "long_distance": 6.0}
UNSEALED_WRAP_ALLOWED = ("local",)  # cling overwrap trays: retail/local distribution only
LONG_DISTANCE_TENSILE_MIN = 20.0


@dataclass(frozen=True)
class Storage:
    temp_c: float
    rh_percent: float
    atmosphere: str  # air | vacuum | map
    o2_percent: float
    co2_percent: float


@dataclass
class Outcome:
    shelf_life_days: float
    limiting_mechanism: str
    failures: list[str] = field(default_factory=list)


def respiration_rate(c: CommodityParams, temp_c: float) -> float:
    """Synthetic respiration rate (mg CO2/(kg*h)) via Q10 from the 5 C reference."""
    if c.respiration_ref_mg_kg_h is None:
        return 0.0
    return c.respiration_ref_mg_kg_h * c.resp_q10 ** ((temp_c - 5.0) / 10.0)


def _barrier_eff(otr: float, half: float) -> float:
    return 1.0 / (1.0 + otr / half)


def simulate_shelf_life(c: CommodityParams, p: StructureProps, s: Storage) -> Outcome:
    """Deterministic (noise-free) shelf life in days."""
    tf = c.q10 ** ((s.temp_c - c.t_ref_c) / 10.0)
    failures: list[str] = []

    if c.mechanism == "moisture_oxidation":
        rh = max(s.rh_percent, 1.0)
        t_moist = c.moisture_capacity / (p.wvtr * rh / SNACK_TEST_RH)
        n2 = SNACK_N2_GAIN if s.atmosphere == "map" and s.o2_percent <= 2 else 1.0
        light = SNACK_LIGHT_GAIN if p.light_barrier else 1.0
        exposure = p.otr / (p.otr + SNACK_OX_OTR_REF)  # saturates: 0 (no ingress) .. 1 (open)
        t_ox = c.ox_base_days * n2 * light / (1.0 + SNACK_OX_MAX_ACCEL * exposure) / tf
        if t_moist <= t_ox:
            return Outcome(t_moist, "moisture_gain", failures)
        return Outcome(t_ox, "oxidation", failures)

    life = c.base_life_days / tf

    if c.mechanism == "microbial":
        meat = c.category == "chilled_meat_poultry"
        if s.atmosphere == "vacuum":
            gain_max = VACUUM_GAIN_MEAT if meat else VACUUM_GAIN_CHEESE
            life *= 1.0 + gain_max * _barrier_eff(p.otr, OTR_HALF_VACUUM)
        elif s.atmosphere == "map":
            per_pct = CO2_GAIN_PER_PCT_MEAT if meat else CO2_GAIN_PER_PCT_CHEESE
            life *= 1.0 + per_pct * s.co2_percent * _barrier_eff(p.otr, OTR_HALF_MAP)
            if meat and s.o2_percent >= 60:
                life *= HIGH_O2_PENALTY
        if c.soft_cheese and p.wvtr > SOFT_CHEESE_WVTR:
            life *= SOFT_CHEESE_DRYING_FACTOR
        return Outcome(life, "microbial", failures)

    # respiration (produce)
    ratio = p.otr / (K_EMA * respiration_rate(c, s.temp_c))
    mechanism = "respiration"
    if ratio < EMA_LOW:
        life *= ANAEROBIC_FACTOR
        failures.append("anaerobic_risk")
        mechanism = "anaerobic_fermentation"
    elif ratio <= EMA_HIGH:
        closeness = 1.0 - abs(math.log10(ratio)) / math.log10(EMA_HIGH)
        life *= 1.0 + EMA_MAX_GAIN * max(closeness, 0.0)
        if s.atmosphere == "map":
            life *= PRODUCE_MAP_BONUS
    if p.wvtr > PRODUCE_WATER_LOSS_WVTR:
        life *= PRODUCE_WATER_LOSS_FACTOR
    if c.chilling_threshold_c is not None and s.temp_c < c.chilling_threshold_c:
        life *= CHILLING_FACTOR
        failures.append("chilling_injury")
        mechanism = "chilling_injury"
    return Outcome(life, mechanism, failures)


def suitability(outcome: Outcome, p: StructureProps, transport_mode: str,
                target_days: float, simulated_days: float) -> tuple[bool, str]:
    """Suitable = meets target AND no failure mode. Returns (is_suitable, reason)."""
    if outcome.failures:
        return False, outcome.failures[0]
    if not p.is_heat_sealable:
        if transport_mode not in UNSEALED_WRAP_ALLOWED:
            return False, "unsealed_pack_not_suitable_for_transport"
    elif (p.seal_strength_n15mm or 0.0) < TRANSPORT_SEAL_MIN[transport_mode]:
        return False, "seal_insufficient_for_transport"
    if transport_mode == "long_distance" and p.tensile_mpa < LONG_DISTANCE_TENSILE_MIN:
        return False, "strength_insufficient_for_transport"
    if simulated_days < target_days:
        return False, "shelf_life_below_target"
    return True, "meets_requirements"
