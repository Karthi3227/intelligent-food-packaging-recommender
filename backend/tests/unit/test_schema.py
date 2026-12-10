"""Schema behaviour tests on in-memory SQLite.

They check that relationships and CHECK/UNIQUE/FK constraints enforce the data-integrity
rules from CLAUDE.md. All rows are TEST FIXTURES with placeholder values, not scientific data.
"""

import unittest

from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from packrec.db import models as m
from packrec.db.base import Base
from tests.helpers import sqlite_engine

EXPECTED_TABLES = {
    "source", "food_commodity", "food_property", "packaging_material", "packaging_structure",
    "structure_layer", "barrier_property", "mechanical_property", "cost_record",
    "sustainability_record", "study", "shelf_life_experiment", "suitability_label",
    "model_version", "weight_profile", "recommendation_request", "recommendation_result",
}


class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.engine = sqlite_engine()
        Base.metadata.create_all(self.engine)
        self.session = Session(self.engine)
        self.addCleanup(self.engine.dispose)
        self.addCleanup(self.session.close)

        # Minimal fixture graph (placeholder values, not real data).
        self.src = m.Source(source_key="test-fixture", source_type="other",
                            citation="TEST FIXTURE", is_synthetic=True)
        self.food = m.FoodCommodity(name="fixture-food", category="fixture")
        self.mat = m.PackagingMaterial(name="fixture-material", material_class="polymer")
        self.struct = m.PackagingStructure(name="fixture-structure", package_format="pouch")
        self.session.add_all([self.src, self.food, self.mat, self.struct])
        # Commit (not flush) so _assert_rejected's rollback keeps the fixtures.
        self.session.commit()

    def _assert_rejected(self, obj):
        self.session.add(obj)
        with self.assertRaises(IntegrityError):
            self.session.flush()
        self.session.rollback()

    # --- structure ----------------------------------------------------------------
    def test_all_expected_tables_exist(self):
        self.assertEqual(set(inspect(self.engine).get_table_names()), EXPECTED_TABLES)

    def test_server_defaults_applied(self):
        self.session.commit()
        src = self.session.scalar(select(m.Source).where(m.Source.source_key == "test-fixture"))
        self.assertTrue(src.is_synthetic)
        self.assertIsNotNone(src.created_at)
        wp = m.WeightProfile(name="w", weights={"cost": 0.5}, justification="test")
        self.session.add(wp)
        self.session.flush()
        self.assertTrue(wp.is_illustrative, "weights must default to illustrative")

    def test_layers_ordered_and_cascade_deleted(self):
        self.struct.layers = [
            m.StructureLayer(material_id=self.mat.id, layer_order=2, thickness_um=50),
            m.StructureLayer(material_id=self.mat.id, layer_order=1, thickness_um=12),
        ]
        self.session.commit()
        self.session.expire_all()
        self.assertEqual([lay.layer_order for lay in self.struct.layers], [1, 2])
        self.session.delete(self.struct)
        self.session.commit()
        self.assertEqual(self.session.scalars(select(m.StructureLayer)).all(), [])

    def test_multilayer_unknown_stays_null(self):
        s = m.PackagingStructure(name="unreported", package_format="pouch")
        self.session.add(s)
        self.session.commit()
        self.assertIsNone(s.is_multilayer, "unknown must not silently become False")

    def test_duplicate_layer_order_rejected(self):
        self.session.add(m.StructureLayer(structure_id=self.struct.id, material_id=self.mat.id,
                                          layer_order=1))
        self.session.flush()
        self._assert_rejected(m.StructureLayer(structure_id=self.struct.id,
                                               material_id=self.mat.id, layer_order=1))

    # --- provenance / FK ----------------------------------------------------------
    def test_food_property_requires_existing_source(self):
        self._assert_rejected(m.FoodProperty(commodity_id=self.food.id, property_name="ph",
                                             value=1.0, unit="pH", source_id=9999))

    # --- CHECK constraints ----------------------------------------------------------
    def test_invalid_vocabulary_rejected(self):
        self._assert_rejected(m.Source(source_key="x", source_type="blog", citation="c"))

    def test_barrier_rh_out_of_range_rejected(self):
        self._assert_rejected(m.BarrierProperty(
            structure_id=self.struct.id, property_type="WVTR", value=1.0, unit="u",
            test_rh_percent=150, source_id=self.src.id))

    def test_negative_shelf_life_rejected(self):
        study = m.Study(study_key="s", source_id=self.src.id,
                        shelf_life_definition="fixture", endpoint_type="sensory")
        self.session.add(study)
        self.session.flush()
        self._assert_rejected(m.ShelfLifeExperiment(
            study_id=study.id, commodity_id=self.food.id, structure_id=self.struct.id,
            atmosphere="air", storage_temp_c=4, shelf_life_days=-1, extraction_method="table"))

    def _label(self, **overrides):
        values = dict(commodity_id=self.food.id, structure_id=self.struct.id,
                      storage_type="chilled", is_suitable=True, criteria="fixture",
                      source_id=self.src.id, label_basis="published_statement",
                      evidence_quote="fixture quote")
        values.update(overrides)
        return m.SuitabilityLabel(**values)

    def test_expert_label_requires_reviewer(self):
        self._assert_rejected(self._label(label_basis="expert_review"))
        self.session.add(self._label(label_basis="expert_review", reviewer="Named Reviewer"))
        self.session.flush()  # accepted

    def test_experimental_label_requires_linked_experiment(self):
        self._assert_rejected(self._label(label_basis="experimental"))

    def test_published_label_requires_quote(self):
        self._assert_rejected(self._label(evidence_quote=None))

    def test_specification_derived_basis_allowed(self):
        self.session.add(self._label(label_basis="specification_derived"))
        self.session.flush()

    def _experiment(self, **overrides):
        study = m.Study(study_key=f"s{len(overrides)}", source_id=self.src.id,
                        shelf_life_definition="fixture", endpoint_type="microbial")
        self.session.add(study)
        self.session.commit()
        values = dict(study_id=study.id, commodity_id=self.food.id,
                      structure_id=self.struct.id, atmosphere="vacuum", storage_temp_c=4,
                      shelf_life_days=10, extraction_method="table")
        values.update(overrides)
        return m.ShelfLifeExperiment(**values)

    def test_evidence_defaults_to_extracted_and_reported(self):
        exp = self._experiment()
        self.session.add(exp)
        self.session.flush()
        self.assertEqual(exp.verification_status, "extracted")
        self.assertEqual(exp.shelf_life_derivation, "reported")

    def test_invalid_verification_status_rejected(self):
        self._assert_rejected(self._experiment(verification_status="maybe"))

    def test_derived_shelf_life_requires_note(self):
        self._assert_rejected(self._experiment(shelf_life_derivation="derived_threshold"))

    def test_duplicate_experiment_key_rejected(self):
        self.session.add(self._experiment(experiment_key="k1"))
        self.session.flush()
        self._assert_rejected(self._experiment(experiment_key="k1", batch_id="b"))

    def test_carbon_footprint_requires_lca_boundary(self):
        self._assert_rejected(m.SustainabilityRecord(
            structure_id=self.struct.id, recyclability_class="unknown",
            carbon_footprint_kgco2e_per_kg=1.0, source_id=self.src.id))

    def test_infeasible_result_cannot_be_ranked(self):
        req = m.RecommendationRequest(input_payload={}, rule_set_version="test")
        self.session.add(req)
        self.session.flush()
        self._assert_rejected(m.RecommendationResult(
            request_id=req.id, structure_id=self.struct.id, is_feasible=False, rank=1))


if __name__ == "__main__":
    unittest.main()
