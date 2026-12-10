"""ML training, evaluation, persistence and inference (Phase 3).

Two strictly separate training paths (ADR 005):
* ``demo-synthetic``: only the SYNTHETIC scenario tables (``require_origin``). Models are named
  ``DEMO-*`` and are marked unvalidated.
* ``real``: only verified, non-synthetic curated rows (``training_eligible``). It refuses to train
  while the real data is insufficient.
"""
