# ADR 003: Data integrity, provenance and the synthetic-data boundary

**Status:** Accepted (Phase 1, 2026-12-10)

## Decision
1. Every measured value references a `source`. Measurement conditions (temperature, RH,
   thickness, test standard, units) are stored with the value.
2. Shelf-life records require a study with an explicit `shelf_life_definition` and
   `endpoint_type`. Censored observations are flagged (`is_censored`).
3. Suitability labels state a `label_basis` and the `criteria` used. Expert labels name a
   reviewer. Experimental labels link to the experiment they were derived from.
4. Synthetic data is allowed only for demos and tests. It must:
   - live in `data/demo/` or test fixtures
   - be labelled `SYNTHETIC — NOT FOR TRAINING`
   - come from a `source` with `is_synthetic = true`

   Training code (Phase 4) must refuse any row whose source is synthetic, and a test will
   enforce that.
5. Models default to `is_validated = false` and weight profiles to `is_illustrative = true`.
   Flipping either requires documented evidence.
6. If data is insufficient, the limitation is reported. Metrics are never invented.
