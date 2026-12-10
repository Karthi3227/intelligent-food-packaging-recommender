# Synthetic data: what it is and how it is generated

> **Everything described here is SYNTHETIC.** The values are produced by a simulator from
> assumed parameters. They are not measurements, they are not evidence, and models trained on
> them say nothing about real-world accuracy. See ADR 005.

Regenerate with `.venv/Scripts/python.exe scripts/generate_synthetic.py --seed 42`. The output is
identical for the same seed (checked by `manifest.json` and the test suite).

## Outputs

| File | Rows | Purpose |
|---|---|---|
| `data/synthetic/library/*.csv` | 14 structures, 11 materials, 28 barrier, 26 mechanical, 14 cost, 14 sustainability, 58 food-property rows | Packaging library + food-property gaps. Same format as `data/curated/`. |
| `data/synthetic/ml/SYNTHETIC_shelf_life_scenarios.csv` | 2,160 (108 groups) | ML-2 (RF regressor) demo data. Target `shelf_life_days`. |
| `data/synthetic/ml/SYNTHETIC_suitability_scenarios.csv` | 2,700 (108 groups) | ML-1 (RF classifier) demo data. Target `is_suitable` (about 44 % positive). |

Feature, target and diagnostic column lists are defined in `packrec.synthetic.generate`
(`SHELF_LIFE_FEATURES`, `SUITABILITY_FEATURES`, `DIAGNOSTIC_COLUMNS`). **Diagnostic columns**
(`limiting_mechanism`, `simulated_shelf_life_days`, `failure_reason`, `label_flipped`) are the
simulator's internal answers. They must never be used as model inputs, because that would be leakage.

## Real values reused

`moisture_g100g`, `fat_g100g` and `protein_g100g` come from USDA FDC (real). `ph` is the midpoint of
the FDA range, or the study value for chicken thigh (real, `ph_origin = real`). Otherwise it is an
assumed value (`ph_origin = synthetic`).

## Packaging physics (`packrec.synthetic.packaging`)

| Quantity | Model |
|---|---|
| Layer transmission | T = T₂₅ × 25 / thickness (µm) |
| Multilayer OTR, WVTR | layers in series: 1/T = Σ 1/Tᵢ |
| Micro-perforation | OTR += fixed perforation term (parallel gas path) |
| Mass (kg/m²) | Σ thickness × density / 1000 |
| Cost index (XXX / m²) | Σ mass × price index, + 0.01 per extra layer (lamination) |
| Carbon footprint | mass-weighted kg CO₂e/kg ("cradle-to-gate, synthetic assumption") |
| Tensile strength | thickness-weighted mean (simplification) |
| Seal strength (N/15 mm) | 0.15 × inner sealant thickness, max 20. None if the inner layer is not sealable. |
| Recyclability | mono PE/PP → widely; + EVOH → limited; paper → limited; PLA → industrial compost; foil or mixed polymers → not recyclable |

Per-material assumptions are in `params/materials.csv` (OTR at 25 µm, 23 °C, 0 % RH; WVTR at
25 µm, 38 °C, 90 % RH). These are **order-of-magnitude assumptions**, not cited measurements.

## Shelf-life simulator (`packrec.synthetic.simulator`)

shelf_life = base_life × Q10^-((T − T_ref)/10) × packaging factor × group effect × noise

| Mechanism | Packaging factor (assumed constants in the module header) |
|---|---|
| Microbial (meat) | vacuum: 1 + 2.0·eff₅₀ · MAP: 1 + 0.025·CO₂%·eff₁₀₀ · high-O₂ penalty 0.9 · where eff_h = 1/(1 + OTR/h) |
| Microbial (cheese) | vacuum: 1 + 0.8·eff₅₀ · MAP: 1 + 0.02·CO₂%·eff₁₀₀ · soft cheese ×0.8 if WVTR > 20 |
| Respiration (produce) | ratio = OTR / (150 · R(T)), with R(T) = R₅ · Q10^((T−5)/10). ratio < 0.3 → anaerobic ×0.5 (failure) · 0.3–3 → gain up to 1.6× (peak at ratio 1) · MAP ×1.1 · WVTR > 100 → ×0.85 · below chilling threshold → ×0.6 (failure) |
| Moisture / oxidation (snacks) | min(moisture time, oxidation time) · moisture = capacity / (WVTR · RH/90) · oxidation = base × N₂ 1.8 × light 1.3 / (1 + 3·OTR/(OTR + 500)) / Q10 term |

Noise:
- **Group effect:** log-normal with σ = 0.10 per simulated "study", so group cross-validation is meaningful.
- **Row noise:** σ = 0.12.
- Values are rounded to 0.5 days.

## Suitability labels

`is_suitable = 1` only if all of these hold:
1. no simulator failure (anaerobic, chilling);
2. the pack is heat-sealable with seal strength ≥ 2 / 4 / 6 N/15 mm for local / regional /
   long-distance transport (unsealed overwrap: local only);
3. tensile strength ≥ 20 MPa for long-distance transport;
4. simulated shelf life ≥ `target_shelf_life_days`.

The target is drawn as nominal life × exp(U(−0.9, 0.6)), and 4 % of labels are flipped to imitate
real-world disagreement.

## Plausibility adjustments made during development (recorded for transparency)

1. **Snack bag layer order.** The metallised layer was first placed inside, which made the bag unsealable.
   It was swapped to metallised outside, sealable BOPP inside.
2. **Seal thresholds.** The first thresholds (3/6/9 N/15 mm) failed about 34 % of labels on sealing alone.
   They were lowered to 2/4/6, and overwrap was allowed for local transport.
3. **Snack oxidation base lives.** Chips lasting about 260 days were judged implausible. The bases were
   reduced (chips 60, peanuts 90, crackers 180 days).
4. **Oxidation saturation.** The unbounded OTR term made crackers in paper bags go rancid in 9 days.
   It was replaced by the saturating exposure term.

These were made for **plausibility against general food-packaging knowledge**, not fitted to any
data.

## Known limitations

- All constants are assumptions. The rankings they produce reflect general principles, not
  measured performance.
- EVOH's sensitivity to humidity, tray-wall contribution, headspace volume, temperature dependence of
  OTR, and transport vibration are not modelled.
- The simulator does **not** reproduce the one real MAP observation well. With an HDPE pouch
  (high OTR), it predicts almost no MAP benefit, while Ntzimani et al. observed about 1.9× at 0 °C.
  This is reported as a known disagreement, not tuned away.
