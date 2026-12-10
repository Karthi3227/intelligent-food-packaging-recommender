# Obtaining the raw data

Raw downloads live in `data/raw/` and are **not committed** (D9). Curated values extracted from them
are committed in `data/curated/`, with citations. Rebuild the local raw folder like this
(Git Bash, from the repo root).

## 1. USDA FoodData Central: SR Legacy (CC0 1.0, public domain)

```bash
mkdir -p data/raw/fdc_sr_legacy
curl -L -o data/raw/fdc_sr_legacy/sr_legacy_csv_2018-04.zip \
  https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_csv_2018-04.zip
sha256sum data/raw/fdc_sr_legacy/sr_legacy_csv_2018-04.zip
# expected: b80817294b8850530aaedf2e515c02593b1824f763a0ff356e5c2081643e6fd0
```

Extract `food.csv`, `nutrient.csv`, `food_nutrient.csv` and `food_category.csv` from the zip folder
`FoodData_Central_sr_legacy_food_csv_2018-04/` into `data/raw/fdc_sr_legacy/` with the prefix
`extracted_` (e.g. `extracted_food.csv`). Then run:

```bash
.venv/Scripts/python.exe scripts/extract_fdc.py
```

## 2. FDA "Approximate pH of Foods and Food Products" (US government work)

The original fda.gov page is offline (404). The copy used is a printout of the official page:

```bash
mkdir -p data/raw/fda_ph
curl -L -o data/raw/fda_ph/riverstone_fda_approx_ph_2007.pdf \
  https://riverstonehealth.org/wp-content/uploads/FDA-Approximate-pH-of-Foods.pdf
# expected SHA-256: 43697422659ccf2662dfdeff39911e4bee0f5f002a243f941914218fce67a9ab
```

These values were entered by hand. Locators (page and item) are in `data/curated/food_properties.csv`.

## 3. Journal articles

Open-access articles are cited in `data/curated/sources.csv` (DOI/URL). Read them at the
publisher site. PDFs are not stored in the repository.

## Rebuild the database

```bash
.venv/Scripts/python.exe scripts/ingest.py --reset     # data/packrec.db
.venv/Scripts/python.exe scripts/data_report.py        # docs/data/data_sufficiency_report.md
```
