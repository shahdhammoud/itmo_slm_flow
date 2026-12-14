"""Typed, modular CatBoost routing policy (trained by ``scripts/train_boosting_router.py``)."""

from core.router.boosting.bm25 import BM25Scorer
from core.router.boosting.extractor import BoostingFeatureExtractor
from core.router.boosting.policy import DEFAULT_ARTIFACTS_DIR, BoostingRoutingPolicy
from core.router.boosting.statistics import FeatureStats
from core.router.boosting.types import (
    ROUTING_FEATURES,
    X1_FEATURES,
    X2_FEATURES,
    BoostingRouterConfig,
    EncoderConfig,
    EncoderFeatures,
    RoutingFeatures,
    StaticFeatures,
)

__all__ = [
    "BM25Scorer",
    "BoostingFeatureExtractor",
    "BoostingRouterConfig",
    "BoostingRoutingPolicy",
    "DEFAULT_ARTIFACTS_DIR",
    "EncoderConfig",
    "EncoderFeatures",
    "FeatureStats",
    "ROUTING_FEATURES",
    "RoutingFeatures",
    "StaticFeatures",
    "X1_FEATURES",
    "X2_FEATURES",
]
