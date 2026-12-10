"""Get a packaging recommendation from the command line (before the Phase 4 API exists).

Usage (repo root):
    .venv/Scripts/python.exe scripts/recommend.py --commodity "Chicken breast (skinless)" \
        --temp 4 --rh 85 --transport regional --target 10 [--profile balanced] [--json]
    .venv/Scripts/python.exe scripts/recommend.py --list
Needs: data/packrec.db (scripts/ingest.py --reset) and the DEMO models
(scripts/train_models.py --mode demo-synthetic).
"""

from __future__ import annotations

import argparse
import json
import sys

from packrec.core.settings import load_settings
from packrec.db.session import make_engine, make_session_factory
from packrec.recommendation import RecommendationRequest, Repository, recommend
from packrec.recommendation.repository import NotFoundError
from packrec.recommendation.schemas import RequestError


def show(result) -> None:
    print(f"\n*** {result.disclaimer} ***\n")
    for w in result.request_warnings:
        print(f"[request warning] {w}")
    print("\nWHY")
    for line in result.explanation:
        print(f"  - {line}")
    if result.top:
        print("\nTOP + ALTERNATIVES (best variant per structure)")
        print(f"  {'#':>2}  {'structure':36} {'atmosphere':22} {'P(suit)':>7} {'days':>6} "
              f"{'cost':>7} {'recyc':>5} {'score':>5}  pareto")
        for pos, c in enumerate([result.top, *result.alternatives], start=1):
            gas = c.atmosphere + (f" {c.gas_o2_percent:g}/{c.gas_co2_percent:g}"
                                  if c.atmosphere == "map" else "")
            print(f"  {pos:>2}  {c.structure:36} {gas:22} {c.suitability_probability:>7.2f} "
                  f"{c.predicted_shelf_life_days:>6.1f} {c.criteria['cost']:>7.3f} "
                  f"{c.criteria['recyclability'] if c.criteria['recyclability'] is not None else '?':>5} "
                  f"{c.total_score:>5.2f}  {'yes' if c.pareto_optimal else ''}")
    print(f"\nEXCLUDED ({len(result.excluded)})")
    for c in result.excluded[:12]:
        print(f"  - {c.structure} / {c.atmosphere}: {c.exclusion_reasons[0]}")
    if len(result.excluded) > 12:
        print(f"  ... and {len(result.excluded) - 12} more")
    if result.models_disagree:
        print(f"\nMODELS DISAGREE ({len(result.models_disagree)}): suitable per classifier, "
              "but predicted shelf life is below target")
        for c in result.models_disagree[:5]:
            print(f"  - {c.structure} / {c.atmosphere}"
                  f"{f' {c.gas_o2_percent:g}/{c.gas_co2_percent:g}' if c.atmosphere == 'map' else ''}: P(suit) {c.suitability_probability:.2f}, "
                  f"{c.predicted_shelf_life_days:g} days")
    print(f"\nPREDICTED UNSUITABLE ({len(result.predicted_unsuitable)})")
    for c in result.predicted_unsuitable[:5]:
        print(f"  - {c.structure} / {c.atmosphere}"
                  f"{f' {c.gas_o2_percent:g}/{c.gas_co2_percent:g}' if c.atmosphere == 'map' else ''}: P(suit) {c.suitability_probability:.2f}, "
              f"{c.predicted_shelf_life_days:g} days")
    print(f"\nNot assessed (outside model training domain): {len(result.not_assessed)}")
    print("\nEVIDENCE")
    for e in result.evidence:
        print(f"  [{e.origin.upper():9}] {e.field} = {e.value}  ({e.source_key})")
    print("\nLIMITATIONS")
    for line in result.limitations:
        print(f"  - {line}")
    print("\nVERSIONS")
    for k, v in result.versions.items():
        print(f"  {k}: {v}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--commodity")
    ap.add_argument("--temp", type=float)
    ap.add_argument("--rh", type=float)
    ap.add_argument("--transport", choices=["local", "regional", "long_distance"])
    ap.add_argument("--target", type=float, help="target shelf life (days)")
    ap.add_argument("--profile", default="balanced")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--list", action="store_true", help="list commodities")
    args = ap.parse_args()

    engine = make_engine(url=load_settings().database_url)
    try:
        with make_session_factory(engine)() as session:
            if args.list:
                for name, cat in Repository(session).commodities():
                    print(f"{cat:26} {name}")
                return 0
            if None in (args.commodity, args.temp, args.rh, args.transport, args.target):
                ap.error("--commodity, --temp, --rh, --transport and --target are required")
            try:
                req = RecommendationRequest(args.commodity, args.temp, args.rh, args.transport,
                                            args.target, args.profile)
                result = recommend(session, req)
            except (RequestError, NotFoundError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
    finally:
        engine.dispose()
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, default=str, ensure_ascii=False))
    else:
        show(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
