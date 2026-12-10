# data/synthetic: SYNTHETIC DATA (demonstration only)

Everything in this folder is **generated**, not measured. It must never be presented as real
experimental evidence. See `docs/data/synthetic_data.md` and ADR 005.

- `params/`: the assumed parameters (the only files to edit by hand)
- `library/`: synthetic packaging library + food-property gaps (curated-CSV format, `SYN ` prefix)
- `ml/`: `SYNTHETIC_*` scenario tables for the demo ML-training path
- `manifest.json`: seed, generator version, row counts, SHA-256 per file

Regenerate: `.venv/Scripts/python.exe scripts/generate_synthetic.py`. Do not edit `library/` or
`ml/` by hand. The test suite checks them against the generator.
