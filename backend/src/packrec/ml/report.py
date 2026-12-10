"""Markdown model report (docs/ml/model_report.md) + the qualitative real-data check."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import pandas as pd

from packrec.ml.datasets import CURATED_DIR, InsufficientRealDataError
from packrec.ml.inference import Model
from packrec.ml.train import DEMO_WARNING, TrainedTask

PROXY_STRUCTURE = "SYN HDPE pouch 60um"
ASSUMED_RH = 85.0


def real_plausibility_check(shelf_model: Model, synthetic_shelf: pd.DataFrame,
                            curated_dir: Path = CURATED_DIR) -> pd.DataFrame:
    """Compare the DEMO regressor with the 6 real Ntzimani observations. Qualitative only.

    The real packs have no measured OTR/WVTR, so a SYNTHETIC HDPE pouch is used as a stated
    proxy for both arms; the aerobic control is modelled as that pouch with air. RH was not
    reported (assumed 85 %). With n = 6 from one study, no metric is computed.
    """
    exp = pd.read_csv(curated_dir / "shelf_life_experiments.csv")
    food_cols = ["commodity", "category", "moisture_g100g", "fat_g100g", "protein_g100g", "ph",
                 "water_activity", "respiration_rate_mg_kg_h"]
    pack_cols = ["package_format", "otr_cm3_m2_day_atm", "wvtr_g_m2_day", "total_thickness_um",
                 "n_layers", "is_multilayer", "light_barrier"]
    food = synthetic_shelf.loc[synthetic_shelf["commodity"] == "Chicken thigh (with skin)",
                               food_cols].iloc[0]
    pack = synthetic_shelf.loc[synthetic_shelf["structure"] == PROXY_STRUCTURE, pack_cols].iloc[0]
    rows = []
    for _, e in exp.iterrows():
        rows.append({**food.to_dict(), **pack.to_dict(), "atmosphere": e["atmosphere"],
                     "gas_o2_percent": 21.0 if e["atmosphere"] == "air" else e["gas_o2_percent"],
                     "gas_co2_percent": 0.0 if e["atmosphere"] == "air" else e["gas_co2_percent"],
                     "storage_temp_c": float(e["storage_temp_c"]),
                     "storage_rh_percent": ASSUMED_RH, "structure": PROXY_STRUCTURE,
                     "experiment": e["experiment_key"],
                     "observed_days": float(e["shelf_life_days"])})
    frame = pd.DataFrame(rows)
    days, lo, hi = shelf_model.predict_days(frame)
    frame["demo_predicted_days"] = days.round(1)
    frame["tree_spread_10_90"] = ([f"{a:.1f}-{b:.1f}" for a, b in zip(lo, hi)]
                                  if lo is not None else "")
    return frame[["experiment", "atmosphere", "storage_temp_c", "observed_days",
                  "demo_predicted_days", "tree_spread_10_90"]]


def _table(rows: list[list], header: list[str]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def _fig(path: Path, report_dir: Path, alt: str) -> str:
    return f"![{alt}]({Path(os.path.relpath(path, report_dir)).as_posix()})"


def build_model_report(trained: dict[str, TrainedTask], check: pd.DataFrame | None,
                       real_status: dict[str, str], report_dir: Path) -> str:
    L = ["# Model report (Phase 3)", "",
         f"Generated {date.today().isoformat()} by `scripts/train_models.py`.", "",
         f"> **{DEMO_WARNING}**", "",
         "## Real-data training path", ""]
    for task, msg in real_status.items():
        L.append(f"- **{task}**: {msg}")
    L += ["", "The real path refuses synthetic rows and unverified rows. No real model exists yet; "
          "this is the expected, honest outcome with 6 extracted rows from 1 study.", ""]

    for task, tt in trained.items():
        ev, md = tt.evaluation, tt.metadata
        d = ev.to_dict()
        metric = ev.selection_metric
        L += [f"## {task.replace('_', '-')} model: `{md['name']}`", "",
              f"- Data: `{md['training_data']['file']}` ({d['n_rows']} rows, {d['n_groups']} "
              f"simulated study groups), SHA-256 `{md['training_data']['sha256'][:16]}…`",
              f"- Validation: {d['cv_scheme']}.",
              f"- Selection metric: CV `{metric}`. **Selected: {ev.selected}**. "
              f"{ev.selection_reason}",
              f"- Beats the best naive baseline in CV: **{'yes' if ev.beats_baseline else 'NO'}**.",
              ""]
        if task == "suitability":
            hdr = ["model", "CV ROC-AUC", "CV bal. acc.", "CV F1", "test ROC-AUC",
                   "test bal. acc.", "test F1", "test Brier", "params"]
            rows = [[r.name + (" **(selected)**" if r.name == ev.selected else ""),
                     f"{r.cv['roc_auc'][0]:.3f} ± {r.cv['roc_auc'][1]:.3f}",
                     f"{r.cv['balanced_accuracy'][0]:.3f}", f"{r.cv['f1'][0]:.3f}",
                     f"{r.test['roc_auc']:.3f}", f"{r.test['balanced_accuracy']:.3f}",
                     f"{r.test['f1']:.3f}", f"{r.test['brier']:.3f}",
                     r.to_dict()["best_params"] or "-"] for r in ev.results]
        else:
            hdr = ["model", "CV MAE ln(days)", "CV R² ln", "test MAE ln", "test MAE days",
                   "test RMSE days", "test median fold error", "params"]
            rows = [[r.name + (" **(selected)**" if r.name == ev.selected else ""),
                     f"{-r.cv['neg_mae_ln'][0]:.3f} ± {r.cv['neg_mae_ln'][1]:.3f}",
                     f"{r.cv['r2_ln'][0]:.3f}", f"{r.test['mae_ln']:.3f}",
                     f"{r.test['mae_days']:.1f}", f"{r.test['rmse_days']:.1f}",
                     f"×{r.test['median_fold_error']:.2f}",
                     r.to_dict()["best_params"] or "-"] for r in ev.results]
        L += _table(rows, hdr) + [""]
        loco = d["leave_one_commodity_out"]
        L += [f"**Unseen-food test (leave one commodity out, {loco['metric']})**: mean "
              f"{loco['mean']:.3f}; worst commodity: {loco['worst']}. "
              + ("Generalising to a food the model never saw is much harder than to a new "
                 "study of a known food. Recommendations for unseen commodities are flagged "
                 "out-of-domain." if task == "shelf_life" else
                 "Close to the in-domain CV score: suitability is driven mostly by packaging "
                 "and storage features, which transfer across foods."), ""]
        if ev.interval_coverage is not None:
            L += [f"**Tree-spread band (10th–90th percentile of RF trees)** covers "
                  f"{ev.interval_coverage:.0%} of held-out values (nominal 80 %). It is shown as "
                  "a model-spread indicator, **not** a calibrated prediction interval.", ""]
        if tt.importances:
            top = ", ".join(f"`{f}` ({m:.3f})" for f, m, _ in tt.importances[:6])
            L += [f"**Most influential inputs** (permutation importance, held-out): {top}.", "",
                  "Interpretation: in the synthetic data, `water_activity` and the composition "
                  "columns are fixed per food, so they partly act as *food identifiers*: the "
                  "model learns each food's simulated base life through them. Storage "
                  "temperature and the barrier properties are the genuinely causal inputs "
                  "(see the partial-dependence plots).", ""]
        for key, alt in (("comparison", "model comparison"), ("importance", "importance"),
                         ("pdp", "partial dependence"), ("confusion", "confusion matrix"),
                         ("pred_vs_obs", "predicted vs observed"), ("tree", "decision tree")):
            if key in tt.figures:
                L += [_fig(tt.figures[key], report_dir, alt), ""]

    if check is not None:
        L += ["## Qualitative check against the only real data (Ntzimani et al. 2023)", "",
              "Packaging properties of the real packs were not reported, so a SYNTHETIC HDPE "
              "pouch is used as a proxy for both arms (RH assumed 85 %). n = 6 from one study: "
              "**no accuracy metric is computed**; this only shows whether the direction and "
              "magnitude are plausible.", ""]
        L += _table(check.values.tolist(), list(check.columns)) + [""]
        L += ["Observed: MAP extends shelf life about 1.9× at 0 °C. The demo model, like the "
              "simulator it learned, gives a high-OTR HDPE pouch little MAP benefit. This is a "
              "known disagreement between the simulator's assumptions and this study, recorded "
              "rather than tuned away (docs/data/synthetic_data.md).", ""]

    L += ["## Limitations", "",
          "- Trained and evaluated on simulator output. Scores show that the pipeline works and "
          "the models can learn packaging and storage effects; they are not evidence of "
          "real-world accuracy.",
          "- The simulator's label noise (4 % flips, group and row noise) caps achievable "
          "scores, so very high scores would suggest leakage.",
          "- Hyperparameter grids are deliberately small; tuned CV scores are slightly "
          "optimistic, which is why the held-out groups are reported separately.",
          "- Cost and sustainability are not predicted; they come from the (synthetic) "
          "packaging library."]
    return "\n".join(L) + "\n"
