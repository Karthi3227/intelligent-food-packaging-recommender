"""Load validated curated CSVs into the database.

The loader refuses to run if validation reports any error, and it expects an **empty**
database. ``scripts/ingest.py --reset`` rebuilds the SQLite file from scratch. Rebuilding
keeps the curated CSVs as the single source of truth and the DB as a reproducible artefact.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from packrec.data.validation import Issue, has_errors, read_dataset, validate_dataset
from packrec.db import models as m


class LoadError(RuntimeError):
    pass


def _clean(row: dict[str, Any], drop: tuple[str, ...] = ()) -> dict[str, Any]:
    out = {k: v for k, v in row.items() if not k.startswith("_") and k not in drop}
    if "verification_status" in out and out["verification_status"] is None:
        out["verification_status"] = "extracted"
    return out


def load_dataset(session: Session, curated_dir: Path, synthetic_dir: Path | None = None
                 ) -> tuple[dict[str, int], list[Issue]]:
    """Validate then insert everything in one transaction. Returns (row counts, warnings).

    With ``synthetic_dir``, the synthetic library is loaded too. Origins are checked first, and
    each row keeps its source, so synthetic rows stay identifiable (``source.is_synthetic``).
    """
    frames, origin_issues = read_dataset(curated_dir, synthetic_dir)
    issues, parsed = validate_dataset(frames)
    issues = origin_issues + issues
    if has_errors(issues):
        errors = [str(i) for i in issues if i.severity == "error"]
        raise LoadError(f"{len(errors)} validation error(s):\n" + "\n".join(errors[:50]))
    if session.scalar(select(func.count()).select_from(m.Source)):
        raise LoadError("database is not empty; rebuild it (scripts/ingest.py --reset)")

    ids: dict[str, dict[Any, int]] = {}

    def add_all(table: str, model: type, key_col: str | None, build) -> None:
        objs = []
        for row in parsed[table]:
            obj = model(**build(row))
            session.add(obj)
            objs.append((row, obj))
        session.flush()
        if key_col:
            ids[table] = {row[key_col]: obj.id for row, obj in objs}

    src = lambda row: ids["sources"][row["source_key"]]  # noqa: E731
    opt_src = lambda row: ids["sources"].get(row.get("source_key"))  # noqa: E731
    commodity = lambda row: ids["commodities"][row["commodity"]]  # noqa: E731
    structure = lambda row: ids["structures"][row["structure"]]  # noqa: E731

    add_all("sources", m.Source, "source_key",
            lambda r: _clean(r, ("redistributable",)))
    add_all("commodities", m.FoodCommodity, "name", _clean)
    add_all("food_properties", m.FoodProperty, None, lambda r: {
        **_clean(r, ("commodity", "source_key")), "commodity_id": commodity(r),
        "source_id": src(r)})
    add_all("materials", m.PackagingMaterial, "name", lambda r: {
        **_clean(r, ("source_key",)), "source_id": opt_src(r)})
    add_all("structures", m.PackagingStructure, "name", _clean)
    add_all("structure_layers", m.StructureLayer, None, lambda r: {
        **_clean(r, ("structure", "material")), "structure_id": structure(r),
        "material_id": ids["materials"][r["material"]]})
    for table, model in (("barrier_properties", m.BarrierProperty),
                         ("mechanical_properties", m.MechanicalProperty),
                         ("cost_records", m.CostRecord),
                         ("sustainability_records", m.SustainabilityRecord)):
        add_all(table, model, None, lambda r: {
            **_clean(r, ("structure", "source_key", "notes")), "structure_id": structure(r),
            "source_id": src(r)})
    add_all("studies", m.Study, "study_key", lambda r: {
        **_clean(r, ("source_key",)), "source_id": src(r)})
    add_all("shelf_life_experiments", m.ShelfLifeExperiment, "experiment_key", lambda r: {
        **_clean(r, ("study_key", "commodity", "structure")),
        "study_id": ids["studies"][r["study_key"]], "commodity_id": commodity(r),
        "structure_id": structure(r)})
    add_all("suitability_labels", m.SuitabilityLabel, None, lambda r: {
        **_clean(r, ("commodity", "structure", "source_key", "experiment_key", "notes")),
        "commodity_id": commodity(r), "structure_id": structure(r), "source_id": src(r),
        "derived_from_experiment_id": ids["shelf_life_experiments"].get(r["experiment_key"])})

    session.commit()
    counts = {t: len(rows) for t, rows in parsed.items()}
    return counts, [i for i in issues if i.severity == "warning"]
