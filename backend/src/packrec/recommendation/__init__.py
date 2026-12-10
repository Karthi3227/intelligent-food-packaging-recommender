"""Recommendation orchestration: repository (DB) → pure engines → explained result."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy.orm import Session

from packrec.ml.inference import load_demo_models
from packrec.ml.registry import MODELS_DIR
from packrec.optimization import load_profiles
from packrec.recommendation.repository import Repository
from packrec.recommendation.schemas import RecommendationRequest, RecommendationResult
from packrec.recommendation.service import RecommendationService
from packrec.rules import load_rules


def build_service(models_dir: Path = MODELS_DIR) -> RecommendationService:
    return RecommendationService(load_demo_models(models_dir), load_rules(), load_profiles())


def recommend(session: Session, request: RecommendationRequest,
              service: RecommendationService | None = None) -> RecommendationResult:
    repo = Repository(session)
    return (service or build_service()).recommend(request, repo.food(request.commodity),
                                                  repo.structures())


__all__ = ["RecommendationRequest", "RecommendationResult", "RecommendationService",
           "Repository", "build_service", "recommend"]
