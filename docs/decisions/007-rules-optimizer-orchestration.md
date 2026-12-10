# ADR 007: Rule engine, optimizer and recommendation orchestration

**Status:** Accepted (Phase 3, 2026-12-10).

## Decision
- **Rules** live in `config/rules/rules.yaml`, versioned. Each rule has:
  - an id, title, severity (hard/soft) and scope (candidate/request);
  - a message, rationale and source.

  Conditions use a whitelisted operator set and are never executed (no `eval`). A rule whose input
  is missing is reported as *not evaluable*, never silently passed. Hard rules exclude a candidate,
  and soft rules attach warnings. Thresholds are illustrative screening values. The engine does not
  import the synthetic simulator.
- **Optimizer** (`packrec.optimization`):
  - A `RankingStrategy` protocol, implemented by `WeightedSumStrategy`. Five criteria
    (suitability ↑, shelf-life margin ↑ capped at 2× target, cost ↓, recyclability ↑, carbon ↓)
    are min–max normalised within the candidate set; unknown values score worst.
  - Per-criterion contributions are returned, so every score can be explained.
  - Pareto optimality is flagged, as the first step toward an NSGA-II strategy.
  - Weight profiles live in `config/weights/*.json` and are marked `illustrative`.
- **Orchestration** (`packrec.recommendation`):
  - The `Repository` is the only DB reader. It converts rows into plain records, using the same
    conventions as the training tables: pH midpoint with real values preferred, OTR at 23 °C,
    WVTR at 38 °C/90 % RH, and light barrier derived from material classes.
  - `RecommendationService` is pure. Its steps:
    1. request rules;
    2. candidates (structure × atmosphere);
    3. a domain filter (combinations seen in training);
    4. hard rules;
    5. both models;
    6. the agreement rule (ADR 006);
    7. ranking;
    8. the explanation.
  - The shortlist shows the best variant of each distinct structure.
  - Structures without the required measured properties are excluded, with the reason stated.
- **Every result carries:**
  - the evidence for each value, tagged real or synthetic;
  - the limitations;
  - the model, rules and profile versions;
  - the decision-support disclaimer.

## Known overlap (stated, not hidden)
In a fully synthetic world, the rules and the simulator that generated the ML labels draw on the
same food-science principles. Some agreement between the rules and ML-1 is therefore expected and
is not independent confirmation. The rules use different thresholds and share no code with the
simulator.
