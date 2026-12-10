"""Global explainability and evaluation figures (static PNGs for the model report).

* Permutation importance on the held-out test groups: how much the score drops when one input
  column is shuffled. This is more reliable than impurity importance for mixed feature types.
* Partial dependence: the average model response to one feature.
* Confusion matrix, predicted-vs-observed, model comparison, and an interpretable tree.

Every figure carries the SYNTHETIC caveat on the image itself, so it travels with the picture.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.inspection import PartialDependenceDisplay, permutation_importance  # noqa: E402
from sklearn.tree import plot_tree  # noqa: E402

from packrec.ml.evaluate import SCORING, TaskEvaluation  # noqa: E402

BLUE, BLUE_LIGHT, GRAY, INK, INK2 = "#257de0", "#cce3fd", "#b4b4b4", "#191919", "#666666"
CAVEAT = "SYNTHETIC demonstration data: shows what the model learned from the simulator, not real-world accuracy"
PDP_FEATURES = {
    "shelf_life": ["storage_temp_c", "otr_cm3_m2_day_atm", "wvtr_g_m2_day"],
    "suitability": ["target_shelf_life_days", "storage_temp_c", "otr_cm3_m2_day_atm"],
}


def _style(ax, grid_axis: str = "x") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRAY)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis=grid_axis, color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def _finish(fig, title: str, path: Path) -> Path:
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.005, CAVEAT, fontsize=7, color=INK2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return path


def permutation_importances(ev: TaskEvaluation, seed: int = 42, n_repeats: int = 10
                            ) -> list[tuple[str, float, float]]:
    est = ev.result(ev.selected).estimator
    scoring = SCORING[ev.task][ev.selection_metric]
    r = permutation_importance(est, ev.test_frame, ev.test_y, scoring=scoring,
                               n_repeats=n_repeats, random_state=seed, n_jobs=1)
    rows = [(c, float(m), float(s)) for c, m, s in
            zip(ev.test_frame.columns, r.importances_mean, r.importances_std)]
    return sorted(rows, key=lambda t: -t[1])


def fig_comparison(ev: TaskEvaluation, path: Path) -> Path:
    metric = ev.selection_metric
    res = ev.results
    sign = -1 if metric.startswith("neg_") else 1
    label = {"roc_auc": "ROC-AUC (higher is better)",
             "neg_mae_ln": "MAE of ln(days) (lower is better)"}[metric]
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(res) + 1.2))
    y = np.arange(len(res))[::-1]
    means = [sign * r.cv[metric][0] for r in res]
    stds = [r.cv[metric][1] for r in res]
    colors = [GRAY if r.is_baseline else BLUE for r in res]
    ax.barh(y, means, xerr=stds, color=colors, height=0.55,
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    ax.set_yticks(y, [r.name + ("  (selected)" if r.name == ev.selected else "") for r in res],
                  fontsize=8, color=INK)
    for yi, m, s in zip(y, means, stds):
        ax.text(m + s + 0.01 * max(means), yi, f"{m:.3f}", fontsize=7, color=INK2, va="center")
    ax.set_xlim(0, max(m + s for m, s in zip(means, stds)) * 1.12)
    ax.set_xlabel(f"mean GroupKFold CV {label}; bar = ±1 SD; gray = naive baseline",
                  fontsize=8, color=INK2)
    _style(ax)
    return _finish(fig, f"{ev.task}: cross-validated score by model", path)


def fig_importance(ev: TaskEvaluation, imps: list[tuple[str, float, float]], path: Path,
                   top: int = 12) -> Path:
    imps = imps[:top]
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(imps) + 1.2))
    y = np.arange(len(imps))[::-1]
    ax.barh(y, [m for _, m, _ in imps], xerr=[s for *_, s in imps], color=BLUE, height=0.55,
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    ax.set_yticks(y, [n for n, *_ in imps], fontsize=8, color=INK)
    ax.set_xlabel(f"drop in {ev.selection_metric} when the column is shuffled (held-out groups)",
                  fontsize=8, color=INK2)
    _style(ax)
    return _finish(fig, f"{ev.task}: permutation importance ({ev.selected})", path)


def fig_pdp(ev: TaskEvaluation, path: Path) -> Path:
    est = ev.result(ev.selected).estimator
    feats = PDP_FEATURES[ev.task]
    fig, axes = plt.subplots(1, len(feats), figsize=(8.4, 2.9), sharey=True)
    PartialDependenceDisplay.from_estimator(
        est, ev.test_frame, feats, ax=axes, kind="average", grid_resolution=30,
        line_kw={"color": BLUE, "linewidth": 2})
    for ax in np.ravel(fig.axes):
        _style(ax, "y")
        ax.xaxis.label.set_fontsize(8)
        ax.yaxis.label.set_fontsize(8)
    for ax, f in zip(axes, feats):
        if f.startswith(("otr", "wvtr")):
            ax.set_xscale("log")
    ylabel = "P(suitable)" if ev.task == "suitability" else "predicted ln(days)"
    for i, ax in enumerate(fig.axes):
        ax.set_ylabel(ylabel if i == 0 else "")
    return _finish(fig, f"{ev.task}: partial dependence ({ev.selected})", path)


def fig_confusion(ev: TaskEvaluation, path: Path) -> Path:
    t = ev.result(ev.selected).test
    m = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(m, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", [BLUE_LIGHT, BLUE]))
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=11,
                color="white" if v > m.max() / 2 else INK)
    ax.set_xticks([0, 1], ["unsuitable", "suitable"], fontsize=8)
    ax.set_yticks([0, 1], ["unsuitable", "suitable"], fontsize=8)
    ax.set_xlabel("predicted", fontsize=8, color=INK2)
    ax.set_ylabel("simulated label", fontsize=8, color=INK2)
    return _finish(fig, f"Confusion matrix, held-out ({ev.selected})", path)


def fig_pred_vs_obs(ev: TaskEvaluation, path: Path) -> Path:
    est = ev.result(ev.selected).estimator
    obs, pred = np.exp(ev.test_y), np.exp(est.predict(ev.test_frame))
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    lim = (0.4, max(obs.max(), pred.max()) * 1.3)
    ax.plot(lim, lim, color=GRAY, linewidth=1, label="perfect prediction")
    ax.scatter(obs, pred, s=10, color=BLUE, alpha=0.5, linewidths=0, label="held-out scenario")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("simulated shelf life (days, log scale)", fontsize=8, color=INK2)
    ax.set_ylabel("predicted (days, log scale)", fontsize=8, color=INK2)
    ax.legend(fontsize=7, frameon=False)
    _style(ax, "both")
    return _finish(fig, f"Shelf life: predicted vs simulated ({ev.selected})", path)


def fig_tree(ev: TaskEvaluation, path: Path) -> Path:
    est = ev.result("decision_tree").estimator
    names = est.named_steps["pre"].get_feature_names_out()
    fig, ax = plt.subplots(figsize=(12, 5.2))
    plot_tree(est.named_steps["model"], max_depth=2, feature_names=list(names),
              class_names=["unsuitable", "suitable"], filled=False, impurity=False,
              proportion=True, fontsize=7, ax=ax)
    return _finish(fig, "Decision tree candidate, top 3 levels (an interpretable reference)",
                   path)


def make_figures(ev: TaskEvaluation, out_dir: Path) -> tuple[dict[str, Path], list]:
    out_dir.mkdir(parents=True, exist_ok=True)
    imps = permutation_importances(ev)
    figs = {
        "comparison": fig_comparison(ev, out_dir / f"{ev.task}_comparison.png"),
        "importance": fig_importance(ev, imps, out_dir / f"{ev.task}_importance.png"),
        "pdp": fig_pdp(ev, out_dir / f"{ev.task}_partial_dependence.png"),
    }
    if ev.task == "suitability":
        figs["confusion"] = fig_confusion(ev, out_dir / "suitability_confusion.png")
        figs["tree"] = fig_tree(ev, out_dir / "suitability_decision_tree.png")
    else:
        figs["pred_vs_obs"] = fig_pred_vs_obs(ev, out_dir / "shelf_life_pred_vs_obs.png")
    return figs, imps
