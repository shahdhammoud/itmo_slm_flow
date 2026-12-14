"""Trained routing policy: a CatBoost model scores how much the large model would help per extra dollar."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from core.router.boosting.extractor import BoostingFeatureExtractor
from core.router.boosting.types import BoostingRouterConfig

if TYPE_CHECKING:
    from catboost import CatBoostRegressor

    from core.router.features import TFeatureVector
    from core.tasks import RAGTask

DEFAULT_ARTIFACTS_DIR = Path("generated/routing")


class BoostingRoutingPolicy:
    """Routes to the LLM when the CatBoost score (expected quality gain per extra dollar) reaches a threshold.

    One model serves all tasks: register the same instance for every task name in ``LMRouter.routing_policies``.

    Args:
        model_path: Trained CatBoost model (``.cbm``).
        config_path: JSON written by the training script (feature order, per-task extra cost, thresholds).
        goal: Name of a threshold in the config, e.g. ``"quality_95"`` (cheapest threshold that kept 95% of
            always-LLM quality on the training data, out-of-fold).
        threshold: Explicit threshold; overrides ``goal``.
        extractor: Feature extractor; built from the config's encoder settings if not given.
    """

    def __init__(
        self,
        model_path: str | Path,
        config_path: str | Path,
        goal: str = "quality_95",
        threshold: float | None = None,
        extractor: BoostingFeatureExtractor | None = None,
    ) -> None:
        from catboost import CatBoostRegressor

        self.config = BoostingRouterConfig.model_validate_json(
            Path(config_path).read_text(encoding="utf-8")
        )
        self.model: CatBoostRegressor = CatBoostRegressor()
        self.model.load_model(str(model_path))

        self.features: list[str] = self.config.features
        self.extra_cost: dict[str, float] = self.config.extra_cost_per_task
        self.threshold = threshold if threshold is not None else self.config.thresholds[goal]
        self.extractor = (
            extractor
            if extractor is not None
            else BoostingFeatureExtractor(**self.config.encoder.model_dump())
        )

    @classmethod
    def from_dir(cls, path: str | Path = DEFAULT_ARTIFACTS_DIR, **kwargs: Any) -> "BoostingRoutingPolicy":
        """Load ``boosting_router.cbm`` and ``boosting_router.json`` from ``path``."""
        artifacts_dir = Path(path)
        return cls(
            artifacts_dir / "boosting_router.cbm",
            artifacts_dir / "boosting_router.json",
            **kwargs,
        )

    def score(self, task_instance: RAGTask) -> float:
        """Predicted quality gain of the LLM over the SLM, per extra dollar (higher = route to the LLM)."""
        task_name = task_instance.name
        try:
            extra_cost = self.extra_cost[task_name]
        except KeyError as error:
            raise ValueError(f"No extra cost configured for task {task_name!r}") from error

        if extra_cost <= 0:
            raise ValueError(f"Extra cost for task {task_name!r} must be positive")

        feature_row = self.extractor.extract(task_name, task_instance.query, task_instance.documents)
        feature_frame = pd.DataFrame([feature_row]).loc[:, self.features]
        predicted_gain = float(self.model.predict(feature_frame)[0])
        return predicted_gain / extra_cost

    async def call_large_model(self, fvector: TFeatureVector, task_instance: RAGTask) -> bool:
        """Return ``True`` when the routing score reaches the threshold.

        ``fvector`` is kept for the ``Routable`` protocol; features are extracted
        from the task query and documents instead.
        """
        del fvector
        score = await asyncio.to_thread(self.score, task_instance)
        return score >= self.threshold
