from datetime import date

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from packrec.data.loaders import LoadError, load_dataset
from packrec.data.report import build_report
from packrec.data.validation import read_curated, validate_dataset
from packrec.db import models as m
from packrec.db.base import Base
from tests.curated_fixture import base_rows, write_curated
from tests.helpers import sqlite_engine


def _empty(tmp_path):
    """An empty *real* file set (headers only)."""
    return write_curated(tmp_path / "real", {})


@pytest.fixture()
def session():
    engine = sqlite_engine()
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        yield s
    engine.dispose()


def test_load_resolves_natural_keys(tmp_path, session):
    counts, _ = load_dataset(session, _empty(tmp_path), write_curated(tmp_path / 'syn'))
    assert counts["shelf_life_experiments"] == 1
    exp = session.scalar(select(m.ShelfLifeExperiment))
    assert exp.experiment_key == "fixture-study-T1"
    assert exp.study.study_key == "fixture-study"
    assert session.get(m.FoodCommodity, exp.commodity_id).name == "fixture-meat"
    layer = session.scalar(select(m.StructureLayer))
    assert layer.material.name == "fixture-PE"
    assert session.scalar(select(m.Source)).is_synthetic is True


def test_blank_verification_status_defaults_to_extracted(tmp_path, session):
    rows = base_rows()
    rows["food_properties"][0]["verification_status"] = ""
    load_dataset(session, _empty(tmp_path), write_curated(tmp_path / 'syn', rows))
    assert session.scalar(select(m.FoodProperty)).verification_status == "extracted"


def test_refuses_on_validation_errors_and_writes_nothing(tmp_path, session):
    rows = base_rows()
    rows["commodities"][0]["category"] = "invalid"
    with pytest.raises(LoadError, match="validation error"):
        load_dataset(session, _empty(tmp_path), write_curated(tmp_path / 'syn', rows))
    assert session.scalar(select(func.count()).select_from(m.Source)) == 0


def test_refuses_non_empty_database(tmp_path, session):
    load_dataset(session, _empty(tmp_path), write_curated(tmp_path / 'syn'))
    with pytest.raises(LoadError, match="not empty"):
        load_dataset(session, tmp_path / 'real', tmp_path / 'syn')


def test_report_excludes_synthetic_rows_from_sufficiency(tmp_path):
    issues, parsed = validate_dataset(read_curated(write_curated(tmp_path)))
    text = build_report(parsed, issues, today=date(2026, 1, 1))
    # The fixture experiment is verified but synthetic, so it must not count.
    assert "0 verified studies, 0 verified rows" in text
    assert "NOT yet supported" in text


def test_synthetic_fixture_refused_as_real_file_set(tmp_path, session):
    with pytest.raises(LoadError, match="real file set may not contain synthetic source"):
        load_dataset(session, write_curated(tmp_path / "real"))


def test_loaded_synthetic_rows_remain_identifiable(tmp_path, session):
    load_dataset(session, _empty(tmp_path), write_curated(tmp_path / "syn"))
    exp = session.scalar(select(m.ShelfLifeExperiment))
    assert session.get(m.Source, exp.study.source_id).is_synthetic is True
