"""Data-sufficiency report: an honest go/no-go input for Phase 4 modelling.

Counts **verified, non-synthetic** evidence only when judging sufficiency. The thresholds
are planning guidelines agreed in the Phase 2 plan, not scientific rules.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date

import pandas as pd

from packrec.data.validation import Issue

MIN_STUDIES = 15
MIN_ROWS = 100


def _eligible(rows: list[dict], synthetic: set[str], source_of) -> list[dict]:
    return [r for r in rows if r.get("verification_status") == "verified"
            and source_of(r) not in synthetic]


def synthetic_section(parsed: dict[str, list[dict]], ml_tables: dict[str, pd.DataFrame],
                      manifest: dict | None) -> list[str]:
    """Summary of SYNTHETIC data, reported separately from real-data sufficiency."""
    synthetic = {r["source_key"] for r in parsed["sources"] if r.get("is_synthetic")}
    lines = ["", "## SYNTHETIC data (demonstration only; never counted above)", "",
             "| Table | Synthetic rows | Real rows |", "|---|---|---|"]
    for table, rows in parsed.items():
        if rows and "source_key" in rows[0] and table != "sources":
            n_syn = sum(1 for r in rows if r.get("source_key") in synthetic)
            lines.append(f"| {table} | {n_syn} | {len(rows) - n_syn} |")
    if manifest:
        lines += ["", f"Generator v{manifest['generator_version']}, seed {manifest['seed']}."]
    for name, df in ml_tables.items():
        lines += ["", f"**{name}**: {len(df)} rows, {df['group_id'].nunique()} simulated groups, "
                  f"origin {sorted(set(df['data_origin']))}."]
        if "is_suitable" in df:
            lines.append(f"Positive (suitable) rate: {df['is_suitable'].mean():.1%}.")
        if "shelf_life_days" in df:
            lines.append("Shelf life (days) median by category: " + ", ".join(
                f"{k} {v:g}" for k, v in df.groupby("category")["shelf_life_days"].median().items()) + ".")
    lines += ["", "Synthetic-trained model metrics show only that a model can learn the simulator. "
              "They are **not** evidence of real-world accuracy."]
    return lines


def build_report(parsed: dict[str, list[dict]], issues: list[Issue],
                 today: date | None = None, extra_sections: list[str] | None = None) -> str:
    today = today or date.today()
    synthetic = {r["source_key"] for r in parsed["sources"] if r.get("is_synthetic")}
    category_of = {r["name"]: r["category"] for r in parsed["commodities"]}
    study_source = {r["study_key"]: r["source_key"] for r in parsed["studies"]}

    exps = parsed["shelf_life_experiments"]
    exp_ok = _eligible(exps, synthetic, lambda r: study_source.get(r["study_key"]))
    labels = parsed["suitability_labels"]
    lab_ok = _eligible(labels, synthetic, lambda r: r.get("source_key"))

    lines = [
        "# Data sufficiency report",
        "",
        f"Generated {today.isoformat()} by `scripts/data_report.py` from `data/curated/`.",
        "Only **verified, non-synthetic** rows count toward sufficiency. Thresholds "
        f"(at least {MIN_STUDIES} independent studies and at least {MIN_ROWS} rows) are "
        "planning guidelines, not scientific rules.",
        "",
        "## Table row counts (all rows)",
        "",
        "| Table | Rows | Verified |",
        "|---|---|---|",
    ]
    for table, rows in parsed.items():
        verified = sum(1 for r in rows if r.get("verification_status") == "verified")
        has_status = rows and "verification_status" in rows[0]
        lines.append(f"| {table} | {len(rows)} | {verified if has_status else '-'} |")

    lines += ["", "## Shelf-life experiments by category (ML-2 training data)", "",
              "| Category | Commodities | Studies (verified) | Rows (all) | Rows (verified) | "
              "Censored (verified) | Endpoint types | Verdict |",
              "|---|---|---|---|---|---|---|---|"]
    by_cat_all: dict[str, list] = defaultdict(list)
    by_cat_ok: dict[str, list] = defaultdict(list)
    for r in exps:
        by_cat_all[category_of.get(r["commodity"], "?")].append(r)
    for r in exp_ok:
        by_cat_ok[category_of.get(r["commodity"], "?")].append(r)
    endpoint_of = {r["study_key"]: r["endpoint_type"] for r in parsed["studies"]}
    cats = sorted(set(category_of.values()) | set(by_cat_all))
    for cat in cats:
        ok = by_cat_ok.get(cat, [])
        studies = {r["study_key"] for r in ok}
        verdict = ("sufficient (guideline)" if len(studies) >= MIN_STUDIES and len(ok) >= MIN_ROWS
                   else "INSUFFICIENT")
        lines.append(
            f"| {cat} | {len({r['commodity'] for r in ok})} | {len(studies)} | "
            f"{len(by_cat_all.get(cat, []))} | {len(ok)} | "
            f"{sum(1 for r in ok if r['is_censored'])} | "
            f"{', '.join(sorted({endpoint_of.get(r['study_key'], '?') for r in ok})) or '-'} | "
            f"{verdict} |")
    total_studies = {r["study_key"] for r in exp_ok}
    overall = len(total_studies) >= MIN_STUDIES and len(exp_ok) >= MIN_ROWS
    lines += ["", f"**Overall (pooled):** {len(total_studies)} verified studies, {len(exp_ok)} "
              f"verified rows, so pooled modelling is **{'feasible by guideline' if overall else 'NOT yet supported'}**."]

    lines += ["", "## Suitability labels (ML-1 training data)", "",
              "| Label basis | Rows (all) | Verified | Suitable / Not suitable (verified) | "
              "Used for training by default |",
              "|---|---|---|---|---|"]
    for basis in ("published_statement", "experimental", "specification_derived", "expert_review"):
        all_b = [r for r in labels if r["label_basis"] == basis]
        ok_b = [r for r in lab_ok if r["label_basis"] == basis]
        pos = sum(1 for r in ok_b if r["is_suitable"])
        default = "no (sensitivity analysis only)" if basis == "specification_derived" else "yes"
        lines.append(f"| {basis} | {len(all_b)} | {len(ok_b)} | {pos} / {len(ok_b) - pos} | {default} |")

    lines += extra_sections or []

    sev = Counter(i.severity for i in issues)
    lines += ["", "## Validation", "",
              f"Errors: {sev.get('error', 0)}, warnings: {sev.get('warning', 0)}."]
    if issues:
        lines += ["", "```"] + [str(i) for i in issues[:100]] + ["```"]
        if len(issues) > 100:
            lines.append(f"... {len(issues) - 100} more")
    return "\n".join(lines) + "\n"
