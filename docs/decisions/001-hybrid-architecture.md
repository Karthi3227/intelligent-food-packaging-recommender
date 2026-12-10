# ADR 001: Hybrid rules + ML + optimization architecture

**Status:** Accepted (Phase 1, 2026-12-10)

## Context
Packaging selection mixes hard physical and food-safety constraints (e.g. a high-respiration
product must not be sealed in a high-barrier film without MAP design), statistical patterns
(shelf life vs barrier and temperature), and business trade-offs (cost, sustainability).
No single technique covers all three, and the available labelled data is expected to be small.

## Decision
- **Rule engine** for hard constraints. It is deterministic, cited and version-controlled, and
  runs before any ML.
- **Two supervised models**: suitability classification and shelf-life regression. They estimate
  only what the rules cannot.
- **Optimizer** (an algorithm, not ML): weighted sum over normalized objectives, applied only to
  feasible candidates.
- Components are pure and talk through typed interfaces. Only the orchestrator touches the DB.

## Consequences
- Safety-critical exclusions never depend on a statistical model.
- If the models prove weak on available data, the system still produces rule-filtered
  rankings, with the ML outputs flagged low-confidence.
- Risk: **label circularity**. Suitability labels must not be generated from the filtering rules
  (enforced by policy and the `label_basis` column).
- The candidate set is discrete, so an exact Pareto non-dominated filter is cheap. NSGA-II is
  only warranted if we later search continuous design variables (layer thicknesses or
  combinations). The `Optimizer` interface allows either.
