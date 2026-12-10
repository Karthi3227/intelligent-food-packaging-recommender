"""Validation of curated CSV tables.

``validate_dataset`` returns a list of ``Issue`` objects. Nothing is raised, so one run
reports every problem. Errors block loading. Warnings are reported for a human to review.

Checks:
1. Per table: exact columns, required values, types, vocabularies, ranges, unique keys.
2. Across tables: every reference (source_key, commodity, structure, ...) exists.
3. Scientific rules (ADR 003): units convertible, barrier test conditions present,
   temperature-dependent food properties carry a temperature, MAP gas mix sane, derived
   shelf life cites its threshold, label-basis evidence present, LCA boundary present.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from packrec.data import units, vocab
from packrec.data.specs import LOAD_ORDER, SPECS, Col, TableSpec

ERROR, WARNING = "error", "warning"
_TRUE = {"true", "yes", "1", "y", "t"}
_FALSE = {"false", "no", "0", "n", "f"}


@dataclass(frozen=True)
class Issue:
    table: str
    row: int | None  # CSV line number (header = line 1), None for table-level issues
    column: str | None
    severity: str
    message: str

    def __str__(self) -> str:
        where = self.table + (f":{self.row}" if self.row else "") + (
            f" [{self.column}]" if self.column else "")
        return f"{self.severity.upper():7} {where}: {self.message}"


# --- parsing --------------------------------------------------------------------------
def is_blank(raw: Any) -> bool:
    return raw is None or (isinstance(raw, float) and math.isnan(raw)) or str(raw).strip() == ""


def parse_value(kind: str, raw: Any) -> Any:
    """Parse a CSV cell. Blank -> None. Raises ValueError on a bad value."""
    if is_blank(raw):
        return None
    text = str(raw).strip()
    if kind == "str":
        return text
    if kind == "float":
        value = float(text)
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"not a finite number: {text!r}")
        return value
    if kind == "int":
        value = float(text)
        if not value.is_integer():
            raise ValueError(f"not an integer: {text!r}")
        return int(value)
    if kind == "bool":
        low = text.lower()
        if low in _TRUE:
            return True
        if low in _FALSE:
            return False
        raise ValueError(f"not a boolean: {text!r}")
    if kind == "date":
        return date.fromisoformat(text)
    raise ValueError(f"unknown kind {kind!r}")


def read_curated(directory: Path) -> dict[str, pd.DataFrame]:
    """Read every known curated CSV as strings. A missing file becomes an empty table."""
    frames: dict[str, pd.DataFrame] = {}
    for name, spec in SPECS.items():
        path = directory / f"{name}.csv"
        if path.is_file():
            frames[name] = pd.read_csv(path, dtype=str, keep_default_na=False,
                                       encoding="utf-8")
        else:
            frames[name] = pd.DataFrame(columns=spec.column_names, dtype=str)
    return frames


def typed_records(df: pd.DataFrame, spec: TableSpec) -> list[dict[str, Any]]:
    """Rows as dicts with parsed values. Call only after validation passes."""
    kinds = {c.name: c.kind for c in spec.columns}
    return [{k: parse_value(kinds[k], v) for k, v in row.items() if k in kinds}
            for row in df.to_dict(orient="records")]


# --- per-table checks -----------------------------------------------------------------
def _check_cell(col: Col, raw: Any) -> tuple[Any, str | None]:
    if is_blank(raw):
        return None, ("required value missing" if col.required else None)
    try:
        value = parse_value(col.kind, raw)
    except ValueError as exc:
        return None, str(exc)
    if col.allowed is not None and value not in col.allowed:
        return value, f"{value!r} not in allowed values {list(col.allowed)}"
    if col.min is not None and value < col.min:
        return value, f"{value} below minimum {col.min}"
    if col.max is not None and value > col.max:
        return value, f"{value} above maximum {col.max}"
    return value, None


def validate_table(df: pd.DataFrame, spec: TableSpec) -> tuple[list[Issue], list[dict]]:
    """Return (issues, parsed rows). Parsed rows keep None for unparseable cells."""
    issues: list[Issue] = []
    expected, actual = spec.column_names, list(df.columns)
    missing = [c for c in expected if c not in actual]
    extra = [c for c in actual if c not in expected]
    if missing:
        issues.append(Issue(spec.name, None, None, ERROR, f"missing columns: {missing}"))
    if extra:
        issues.append(Issue(spec.name, None, None, ERROR, f"unexpected columns: {extra}"))
    if missing:
        return issues, []

    parsed_rows: list[dict] = []
    seen_keys: dict[tuple, int] = {}
    for i, raw_row in enumerate(df.to_dict(orient="records")):
        line = i + 2
        parsed: dict[str, Any] = {}
        for col in spec.columns:
            value, problem = _check_cell(col, raw_row.get(col.name))
            parsed[col.name] = value
            if problem:
                issues.append(Issue(spec.name, line, col.name, ERROR, problem))
        if spec.key:
            key = tuple(parsed[k] for k in spec.key)
            if all(k is not None for k in key):
                if key in seen_keys:
                    issues.append(Issue(spec.name, line, ",".join(spec.key), ERROR,
                                        f"duplicate key {key} (first at line {seen_keys[key]})"))
                else:
                    seen_keys[key] = line
        parsed["_line"] = line
        parsed_rows.append(parsed)
    return issues, parsed_rows


# --- domain rules ---------------------------------------------------------------------
def _rule_issues(name: str, rows: list[dict]) -> list[Issue]:
    out: list[Issue] = []

    def add(row: dict, column: str | None, severity: str, msg: str) -> None:
        out.append(Issue(name, row["_line"], column, severity, msg))

    for r in rows:
        if name == "food_properties" and r["property_name"] in vocab.FOOD_PROPERTIES:
            canonical = vocab.FOOD_PROPERTIES[r["property_name"]]
            if r["unit"] is not None and r["unit"] != canonical:
                add(r, "unit", ERROR,
                    f"curate {r['property_name']} in canonical unit {canonical!r}")
            if (r["property_name"] in vocab.TEMPERATURE_DEPENDENT_PROPERTIES
                    and r["measurement_temp_c"] is None):
                add(r, "measurement_temp_c", ERROR, "temperature-dependent property needs a temperature")
            if r["property_name"] == "water_activity" and r["value"] is not None \
                    and not 0 <= r["value"] <= 1:
                add(r, "value", ERROR, "water activity must be within 0-1")
            if r["property_name"].startswith("ph_") and r["value"] is not None \
                    and not 0 <= r["value"] <= 14:
                add(r, "value", ERROR, "pH must be within 0-14")

        elif (name == "barrier_properties" and r["property_type"] in units.BARRIER_QUANTITY
              and r["unit"]):
            quantity = units.BARRIER_QUANTITY[r["property_type"]]
            if not units.is_known_unit(quantity, r["unit"]):
                add(r, "unit", ERROR, f"unit {r['unit']!r} not convertible for {r['property_type']}")
            elif units.normalize_unit(r["unit"]) in units.OTR_PRESSURE_ASSUMED:
                add(r, "unit", WARNING, "no pressure term: assumes 1 atm partial-pressure "
                    "difference. Confirm against the test standard.")
            if r["test_temp_c"] is None:
                add(r, "test_temp_c", ERROR, "barrier value without test temperature")
            if r["test_rh_percent"] is None:
                severity = ERROR if r["property_type"] == "WVTR" else WARNING
                add(r, "test_rh_percent", severity, "barrier value without test RH")

        elif name == "mechanical_properties" and r["property_type"] in vocab.MECHANICAL_PROPERTIES:
            canonical = vocab.MECHANICAL_PROPERTIES[r["property_type"]]
            quantity = {"MPa": "stress", "N/15mm": "seal_strength", "degC": "temperature"}.get(canonical)
            ok = (units.is_known_unit(quantity, r["unit"]) if quantity
                  else r["unit"] == canonical)
            if r["unit"] and not ok:
                add(r, "unit", ERROR, f"unit {r['unit']!r} not convertible to {canonical!r}")

        elif name == "cost_records" and r["currency"] is not None:
            if len(r["currency"]) != 3 or not r["currency"].isalpha() or not r["currency"].isupper():
                add(r, "currency", ERROR, "currency must be an ISO 4217 code, e.g. USD, INR")

        elif name == "sustainability_records":
            if r["carbon_footprint_kgco2e_per_kg"] is not None and not r["lca_boundary"]:
                add(r, "lca_boundary", ERROR, "carbon footprint requires an LCA boundary")

        elif name == "shelf_life_experiments":
            gases = [r[g] for g in ("gas_o2_percent", "gas_co2_percent", "gas_n2_percent")]
            if sum(g for g in gases if g is not None) > 100.5:
                add(r, None, ERROR, "gas composition sums to more than 100 %")
            if r["atmosphere"] == "map" and r["gas_o2_percent"] is None and r["gas_co2_percent"] is None:
                add(r, "gas_o2_percent", WARNING, "MAP without gas composition")
            if r["shelf_life_derivation"] == "derived_threshold" and not r["derivation_note"]:
                add(r, "derivation_note", ERROR,
                    "derived shelf life must state the threshold and cite its source")
            if r["extraction_method"] == "figure_digitized":
                add(r, "extraction_method", WARNING, "value digitized from a figure: extra error")

        elif name == "suitability_labels":
            basis = r["label_basis"]
            if basis == "published_statement" and not r["evidence_quote"]:
                add(r, "evidence_quote", ERROR, "published_statement label needs a verbatim quote")
            if basis == "experimental" and not r["experiment_key"]:
                add(r, "experiment_key", ERROR, "experimental label must link to an experiment")
            if basis == "expert_review" and not r["reviewer"]:
                add(r, "reviewer", ERROR, "expert_review label must name its reviewer")
    return out


# --- dataset --------------------------------------------------------------------------
def validate_dataset(frames: dict[str, pd.DataFrame]) -> tuple[list[Issue], dict[str, list[dict]]]:
    """Validate all tables. Returns (issues, parsed rows by table)."""
    issues: list[Issue] = []
    parsed: dict[str, list[dict]] = {}
    for name in LOAD_ORDER:
        table_issues, rows = validate_table(frames[name], SPECS[name])
        issues += table_issues
        parsed[name] = rows
        issues += _rule_issues(name, rows) if rows else []

    for name in LOAD_ORDER:
        for column, (ref_table, ref_col) in SPECS[name].refs.items():
            known = {r[ref_col] for r in parsed.get(ref_table, [])}
            for r in parsed[name]:
                if r.get(column) is not None and r[column] not in known:
                    issues.append(Issue(name, r["_line"], column, ERROR,
                                        f"unknown {ref_table}.{ref_col} {r[column]!r}"))
    return issues, parsed


def has_errors(issues: list[Issue]) -> bool:
    return any(i.severity == ERROR for i in issues)


# --- real / synthetic separation (ADR 005) -------------------------------------------
SYNTHETIC_NAME_PREFIX = "SYN "


def check_origin(frames: dict[str, pd.DataFrame], origin: str, label: str) -> list[Issue]:
    """Every file set holds only one origin.

    * ``real`` (data/curated): no synthetic sources, and no structure named with the SYN prefix.
    * ``synthetic`` (data/synthetic/library): only synthetic sources, and every structure has the prefix.
    * Rows may only cite sources defined in the same file set, so origins cannot cross.
    """
    if origin not in ("real", "synthetic"):
        raise ValueError(origin)
    issues: list[Issue] = []
    sources = frames["sources"]
    own = set(sources["source_key"]) if "source_key" in sources else set()
    for i, r in enumerate(sources.to_dict(orient="records")):
        try:
            synthetic = parse_value("bool", r.get("is_synthetic"))
        except ValueError:
            continue  # reported by the normal validation
        if synthetic is not None and synthetic != (origin == "synthetic"):
            issues.append(Issue(f"{label}/sources", i + 2, "is_synthetic", ERROR,
                                f"{origin} file set may not contain "
                                f"{'synthetic' if synthetic else 'real'} source {r['source_key']!r}"))
    for name, df in frames.items():
        if name == "sources" or "source_key" not in df.columns:
            continue
        for i, key in enumerate(df["source_key"]):
            if not is_blank(key) and key not in own:
                issues.append(Issue(f"{label}/{name}", i + 2, "source_key", ERROR,
                                    f"cites {key!r}, which is not defined in this {origin} file set"))
    for i, nm in enumerate(frames["structures"].get("name", [])):
        prefixed = str(nm).startswith(SYNTHETIC_NAME_PREFIX)
        if prefixed != (origin == "synthetic"):
            issues.append(Issue(f"{label}/structures", i + 2, "name", ERROR,
                                f"structure {nm!r}: synthetic structures must, and real ones must "
                                f"not, start with {SYNTHETIC_NAME_PREFIX!r}"))
    return issues


def read_dataset(curated_dir: Path, synthetic_dir: Path | None = None
                 ) -> tuple[dict[str, pd.DataFrame], list[Issue]]:
    """Read real (and optionally synthetic) file sets, check origins, return merged frames."""
    real = read_curated(curated_dir)
    issues = check_origin(real, "real", "curated")
    if synthetic_dir is None:
        return real, issues
    syn = read_curated(synthetic_dir)
    issues += check_origin(syn, "synthetic", "synthetic")
    merged = {name: pd.concat([real[name], syn[name]], ignore_index=True) for name in real}
    return merged, issues


def require_origin(rows: pd.DataFrame, origin: str) -> pd.DataFrame:
    """Assert that an ML table holds exactly one origin. Mixed or unlabelled tables raise."""
    if "data_origin" not in rows.columns:
        raise SyntheticDataError("table has no data_origin column; origin cannot be proven")
    found = set(rows["data_origin"].astype(str))
    if found != {origin}:
        raise SyntheticDataError(f"expected only {origin!r} rows, found {sorted(found)}")
    return rows


# --- training-eligibility guard (ADR 003) --------------------------------------------
class SyntheticDataError(RuntimeError):
    """Raised when synthetic data would reach a training pipeline."""


def training_eligible(rows: pd.DataFrame, synthetic_source_keys: set[str],
                      source_col: str = "source_key") -> pd.DataFrame:
    """Keep only verified, non-synthetic rows for training.

    Raises ``SyntheticDataError`` if any row cites a synthetic source. Synthetic data must
    never be *present* in training input, not just filtered out silently.
    """
    if source_col not in rows.columns:
        raise KeyError(f"rows need a {source_col!r} column to check provenance")
    bad = rows[rows[source_col].isin(synthetic_source_keys)]
    if not bad.empty:
        raise SyntheticDataError(
            f"{len(bad)} row(s) cite synthetic sources {sorted(set(bad[source_col]))}; "
            "synthetic data must never be used for training")
    return rows[rows["verification_status"] == "verified"].copy()
