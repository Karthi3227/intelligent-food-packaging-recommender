"""Data layer: vocabularies, unit conversion, validation and loading of curated CSVs.

Pipeline (Phase 2):
    data/raw/ (local downloads) --manual/scripted extraction--> data/curated/*.csv
    --validation.py--> issues report --loaders.py--> SQLite (data/packrec.db)
"""
