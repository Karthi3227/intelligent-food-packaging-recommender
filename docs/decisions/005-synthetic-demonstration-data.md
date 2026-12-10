# ADR 005: Synthetic demonstration data and a separate demo-training path

**Status:** Accepted (Phase 2, 2026-12-10, user decision). **Amends ADR 003**, which said
synthetic data never trains models.

## Context
This is a portfolio project. The pilot showed that a research-grade real dataset (at least 15
verified studies per category) is not achievable in the available time: 1 of 4 screened papers
gave usable rows. The user chose to keep the real data collected so far and to demonstrate the ML
pipeline on clearly labelled synthetic data.

## Decision
1. **Synthetic data is produced by a transparent rule-based simulator** (`packrec.synthetic`) from
   documented assumed parameters (`data/synthetic/params/*.csv`). It is deterministic per seed,
   and a manifest records SHA-256 hashes. It is never hand-edited.
2. **Physical separation:**
   - `data/curated/` holds real data only;
   - `data/synthetic/` holds synthetic data only;
   - `check_origin` rejects crossings;
   - synthetic structures carry the `SYN ` prefix;
   - every synthetic row cites a source with `is_synthetic = true`.
3. **Two training paths (implemented in Phase 3):**
   - *real*: `training_eligible()` raises on any synthetic row and uses only `verified` rows;
   - *demo-synthetic*: runs only when explicitly requested, and `require_origin(df, "synthetic")`
     raises unless **every** row is synthetic.

   There is **no mixed mode**.
4. Synthetic-trained models are named `DEMO-*`, with `data_origin = synthetic` and
   `is_validated = false`. Their cross-validation scores are reported as *in-simulation
   performance* only.
5. The 6 real Ntzimani rows serve only as a **qualitative** plausibility comparison, with no metrics
   (n = 6, one study, missing packaging specifications).
6. Real values (FDC composition, FDA/study pH) are reused as food features inside synthetic
   scenarios, with their origin recorded per feature (`ph_origin`).

## Consequences
- The full application can be demonstrated end to end on a laptop.
- No claim of real-world predictive accuracy is possible. The UI and docs must say so.
- Rules and the label simulator share the same food-science principles. In a fully synthetic
  world, some overlap between the rule engine and the ML-1 labels cannot be avoided. The rule engine
  is therefore limited to hard safety exclusions and does not reuse simulator code.
