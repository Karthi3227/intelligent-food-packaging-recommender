"""Builds a tiny curated dataset for tests.

SYNTHETIC — NOT FOR TRAINING. Every value is a placeholder chosen only to exercise the code.
The source is flagged ``is_synthetic=true``.
"""

from __future__ import annotations

import csv
from pathlib import Path

from packrec.data.specs import SPECS

SYN = "SYNTHETIC-test-fixture"


def base_rows() -> dict[str, list[dict[str, str]]]:
    common = {"source_key": SYN, "source_locator": "n/a", "verification_status": "verified"}
    return {
        "sources": [dict(source_key=SYN, source_type="other",
                         citation="SYNTHETIC — NOT FOR TRAINING (unit-test fixture)",
                         is_synthetic="true", redistributable="yes")],
        "commodities": [dict(name="fixture-meat", category="chilled_meat_poultry")],
        "food_properties": [dict(commodity="fixture-meat", property_name="ph_min", value="5.5",
                                 unit="pH", **common)],
        "materials": [dict(name="fixture-PE", material_class="polymer")],
        "structures": [dict(name="SYN fixture-pouch", package_format="pouch", is_multilayer="false")],
        "structure_layers": [dict(structure="SYN fixture-pouch", layer_order="1",
                                  material="fixture-PE", thickness_um="50")],
        "barrier_properties": [dict(structure="SYN fixture-pouch", property_type="OTR", value="10",
                                    unit="cm3/(m2*day*atm)", test_temp_c="23",
                                    test_rh_percent="0", **common)],
        "mechanical_properties": [],
        "cost_records": [],
        "sustainability_records": [dict(structure="SYN fixture-pouch",
                                        recyclability_class="unknown", **common)],
        "studies": [dict(study_key="fixture-study", source_key=SYN,
                         shelf_life_definition="fixture", endpoint_type="microbial")],
        "shelf_life_experiments": [dict(
            experiment_key="fixture-study-T1", study_key="fixture-study",
            commodity="fixture-meat", structure="SYN fixture-pouch", atmosphere="vacuum",
            storage_temp_c="4", shelf_life_days="10", is_censored="false",
            extraction_method="table", shelf_life_derivation="reported",
            verification_status="verified")],
        "suitability_labels": [dict(
            commodity="fixture-meat", structure="SYN fixture-pouch", storage_type="chilled",
            is_suitable="true", label_basis="published_statement", criteria="fixture",
            evidence_quote="fixture quote", **common)],
    }


def write_curated(directory: Path, rows: dict[str, list[dict[str, str]]] | None = None) -> Path:
    rows = rows if rows is not None else base_rows()
    directory.mkdir(parents=True, exist_ok=True)
    for name, spec in SPECS.items():
        with open(directory / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=spec.column_names)
            writer.writeheader()
            for row in rows.get(name, []):
                writer.writerow({c: row.get(c, "") for c in spec.column_names})
    return directory
