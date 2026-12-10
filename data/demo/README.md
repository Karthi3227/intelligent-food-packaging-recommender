# data/demo: SYNTHETIC, NOT FOR TRAINING

Anything in this folder is synthetic and exists only to demonstrate or test the software
(UI walkthroughs, API examples). It is **not** scientific data.

- File names must contain `SYNTHETIC`.
- When loaded into the DB, these rows must reference a `source` with `is_synthetic = true`.
- Training pipelines must refuse them (ADR 003).
