"""Generate the SYNTHETIC demonstration datasets into data/synthetic/.

Usage (repo root): .venv/Scripts/python.exe scripts/generate_synthetic.py [--seed 42]
Deterministic: the same seed and parameters always give identical files (see manifest.json).
"""

from __future__ import annotations

import argparse
import json

from packrec.synthetic.generate import DEFAULT_OUT, generate_all


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    manifest = generate_all(DEFAULT_OUT, seed=args.seed)
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2))
    for name, info in manifest["files"].items():
        print(f"  {name:55} {info['rows']:>6} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
