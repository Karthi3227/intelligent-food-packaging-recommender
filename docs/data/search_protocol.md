# Search protocol and screening log

## Inclusion criteria (shelf-life experiments)
A study is **included** if it reports all of:
1. an identifiable packaging material (at minimum a named material or structure);
2. the atmosphere (air, vacuum, MAP with gas mix, active);
3. the storage temperature;
4. a defined shelf-life endpoint;
5. a shelf-life value per arm, **or** a tabulated time series from which one can be derived
   with a cited threshold (P5).

**Excluded:** edible-coating-only arms, studies with no packaging information, non-food
models, and arms whose results exist only in figures (until a digitizing workflow is agreed).

## Extraction rules
- Every value is copied with a locator (section, table, page). Judgement calls go in `notes`.
- Conflicts inside a paper are recorded, never silently resolved.
- Ranges are not collapsed to a midpoint. The conservative bound is recorded and the range noted.
- All AI-drafted rows start as `verification_status = extracted`. Only a human check against
  the source makes them `verified` (P6).

## Log

| Date | Query / source | Result | Decision |
|---|---|---|---|
| 2026-12-10 | USDA FoodData Central download page + API guide | SR Legacy CSV 2018-04 downloaded (CC0 confirmed in the API guide "Licensing" section). The Foundation Foods CSV 2026-10-29 zip was missing food.csv / food_nutrient.csv (about 7 MB unpacked vs the stated 35 MB). | SR Legacy used. Foundation not used. |
| 2026-12-10 | FDA "Approximate pH of Foods and Food Products" (2007) | fda.gov URL returns 404. UGA copy failed the TLS handshake. web.archive.org and webharvest.gov were unreachable. Mirror PDF from riverstonehealth.org (printout of the official CFSAN page, 13 pp.) read in full. | Values for 9 of 18 commodities. Not listed: raw beef, chicken, pork, mozzarella, ricotta, potato chips, peanuts. |
| 2026-12-10 | Web search: open-access beef vacuum/MAP shelf-life with OTR and TVC | Candidates: Limbo et al. 2010 (minced beef, high-O2 MAP) and others | Limbo: repository returned HTTP 403. Not accessible. |
| 2026-12-10 | Web search: open-access chicken MAP shelf-life (MDPI Foods) | Candidates below | Screened |
| 2026-12-10 | Söderqvist et al. 2024, Foods 13:2140, doi 10.3390/foods13132140 | Commercial MAP packs (30 % CO2 / 70 % N2). Packaging materials not reported. No shelf-life days. Counts in figures only. | **Excluded** (criteria 1, 5) |
| 2026-12-10 | Sarfraz et al. 2021, Foods 10:1126, doi 10.3390/foods10051126 | PLA-blend 300 um trays vs APET/PE. OTR given per package (mL/package/day at 4 C, ~40 % RH). Per-arm TVC in figures only. No per-arm shelf life. | **Not extracted** (criterion 5). Candidate if figure digitizing is approved. Package-level OTR is not convertible to per-m2 without the package area. |
| 2026-12-10 | Ntzimani et al. 2023, Appl. Sci. 13:4025, doi 10.3390/app13064025 | Explicit shelf life for uncoated control (air) and MAP arms at 0/5/10 C. Packaging named but no thickness or OTR. Internal 5 C inconsistency. | **Included (pilot)**: 6 rows, coated arms excluded |
