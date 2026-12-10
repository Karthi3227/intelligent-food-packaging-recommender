"""The only part of the recommendation flow that reads the database.

It converts ORM rows into plain ``FoodRecord`` / ``StructureRecord`` objects, using the same
conventions as the training tables:
* pH = midpoint of ph_min/ph_max, real sources preferred over synthetic ones;
* OTR at 23 °C and WVTR at 38 °C / 90 % RH, converted to canonical units. Values measured at
  other conditions are not comparable with the training data and are left unknown.
"""

from __future__ import annotations

from collections import defaultdict

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from packrec.data import units
from packrec.db import models as m
from packrec.features.build import derive_light_barrier
from packrec.recommendation.schemas import Evidence, FoodRecord, StructureRecord

OTR_CONDITIONS = {"test_temp_c": 23.0}
WVTR_CONDITIONS = {"test_temp_c": 38.0, "test_rh_percent": 90.0}
RECYCLABILITY_SCORE = {"widely_recyclable": 1.0, "limited_recyclability": 0.5,
                       "compostable_industrial": 0.5, "compostable_home": 0.6,
                       "not_recyclable": 0.0}


class NotFoundError(LookupError):
    pass


def _origin(source: m.Source) -> str:
    return "synthetic" if source.is_synthetic else "real"


class Repository:
    def __init__(self, session: Session):
        self.session = session
        self._sources = {s.id: s for s in session.scalars(select(m.Source))}

    def commodities(self) -> list[tuple[str, str]]:
        return [(c.name, c.category) for c in
                self.session.scalars(select(m.FoodCommodity).order_by(m.FoodCommodity.name))]

    def food(self, name: str) -> FoodRecord:
        c = self.session.scalar(select(m.FoodCommodity).where(m.FoodCommodity.name == name)
                                .options(selectinload(m.FoodCommodity.properties)))
        if c is None:
            raise NotFoundError(f"unknown commodity {name!r}")
        by_name: dict[str, list[m.FoodProperty]] = defaultdict(list)
        for p in c.properties:
            if p.verification_status != "rejected":
                by_name[p.property_name].append(p)
        evidence: list[Evidence] = []

        def pick(prop: str) -> float | None:
            rows = by_name.get(prop, [])
            if not rows:
                return None
            # real before synthetic; among equals, the most recently loaded row
            best = sorted(rows, key=lambda p: (not self._sources[p.source_id].is_synthetic, p.id))[-1]
            src = self._sources[best.source_id]
            evidence.append(Evidence(prop, best.value, src.source_key, _origin(src),
                                     best.source_locator))
            return best.value

        ph = None
        lo, hi = pick("ph_min"), pick("ph_max")
        if lo is not None and hi is not None:
            ph = (lo + hi) / 2.0
        resp = sorted((p.measurement_temp_c, p.value) for p in by_name.get("respiration_rate", [])
                      if p.measurement_temp_c is not None)
        for p in by_name.get("respiration_rate", [])[:1]:
            src = self._sources[p.source_id]
            evidence.append(Evidence("respiration_rate (curve)", f"{len(resp)} temperatures",
                                     src.source_key, _origin(src), p.source_locator))
        return FoodRecord(
            c.name, c.category, pick("moisture"), pick("fat"), pick("protein"), ph,
            pick("water_activity"), resp, evidence)

    def structures(self) -> list[StructureRecord]:
        structs = self.session.scalars(
            select(m.PackagingStructure).order_by(m.PackagingStructure.name)
            .options(selectinload(m.PackagingStructure.layers)
                     .selectinload(m.StructureLayer.material))).all()
        barrier = self._group(m.BarrierProperty)
        mech = self._group(m.MechanicalProperty)
        cost = self._group(m.CostRecord)
        sust = self._group(m.SustainabilityRecord)
        out = []
        for s in structs:
            ev: list[Evidence] = []

            def note(fieldname: str, row, value) -> None:
                src = self._sources[row.source_id]
                ev.append(Evidence(fieldname, value, src.source_key, _origin(src),
                                   row.source_locator))

            otr = wvtr = tensile = seal = None
            for b in barrier.get(s.id, []):
                q = units.BARRIER_QUANTITY.get(b.property_type)
                if b.property_type == "OTR" and b.test_temp_c == OTR_CONDITIONS["test_temp_c"]:
                    otr = units.convert(b.value, b.unit, q)[0]
                    note("otr_cm3_m2_day_atm", b, round(otr, 4))
                elif (b.property_type == "WVTR"
                      and b.test_temp_c == WVTR_CONDITIONS["test_temp_c"]
                      and b.test_rh_percent == WVTR_CONDITIONS["test_rh_percent"]):
                    wvtr = units.convert(b.value, b.unit, q)[0]
                    note("wvtr_g_m2_day", b, round(wvtr, 4))
            for p in mech.get(s.id, []):
                if p.property_type == "tensile_strength":
                    tensile = units.convert(p.value, p.unit, "stress")[0]
                    note("tensile_strength_mpa", p, tensile)
                elif p.property_type == "seal_strength":
                    seal = units.convert(p.value, p.unit, "seal_strength")[0]
                    note("seal_strength_n15mm", p, seal)
            cost_value = currency = None
            per_m2 = [c for c in cost.get(s.id, []) if c.cost_basis == "per_m2"]
            if per_m2:
                cost_value, currency = per_m2[0].value, per_m2[0].currency
                note("cost_index_per_m2", per_m2[0], cost_value)
            recyc = carbon = None
            if sust.get(s.id):
                r = sust[s.id][0]
                recyc, carbon = r.recyclability_class, r.carbon_footprint_kgco2e_per_kg
                note("recyclability / carbon", r, f"{recyc}, {carbon}")
            layers = list(s.layers)
            light = derive_light_barrier([layer.material.material_class for layer in layers])
            if s.is_heat_sealable is not None and seal is None and s.is_heat_sealable is False:
                seal = 0.0  # not sealed: zero seal strength, as in the training tables
            out.append(StructureRecord(
                s.name, s.package_format, s.total_thickness_um, len(layers), s.is_multilayer,
                s.is_heat_sealable, light, otr, wvtr, tensile, seal, cost_value, currency,
                recyc, carbon, ev))
        return out

    def _group(self, model) -> dict[int, list]:
        rows: dict[int, list] = defaultdict(list)
        for r in self.session.scalars(select(model).order_by(model.id)):
            if getattr(r, "verification_status", None) != "rejected":
                rows[r.structure_id].append(r)
        return rows
