"""Local risk scorer: a logistic regression stored as plain JSON.

Why this shape:

* it runs from a fresh clone with no other service;
* the model file is data, not code, so nothing is unpickled;
* drivers come straight from the coefficients, with no extra library.

The stronger model is the DataRobot deployment. This one is the fallback that is
always available. ``make train`` writes the file from the public dataset.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hadir.risk.domain import AppointmentFeatures, Driver, RiskScore
from hadir.shared.clock import Clock

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[4] / "data" / "models" / "risk_lr.json"
NUMERIC_FEATURES = (
    "age",
    "lead_time_days",
    "prior_appointments",
    "prior_no_show_rate",
    "first_visit",
)
MAX_DRIVERS = 3


class LocalLogisticScorer:
    def __init__(self, model: dict[str, Any], clock: Clock) -> None:
        missing = [name for name in NUMERIC_FEATURES if name not in model.get("numeric", {})]
        if missing or "intercept" not in model:
            raise ValueError(f"risk model file is incomplete: {missing or 'intercept'}")
        self._model = model
        self._clock = clock

    @classmethod
    def from_file(cls, clock: Clock, path: Path = DEFAULT_MODEL_PATH) -> LocalLogisticScorer:
        with open(path, encoding="utf-8") as handle:
            return cls(json.load(handle), clock)

    @property
    def is_placeholder(self) -> bool:
        return bool(self._model.get("placeholder", False))

    @property
    def name(self) -> str:
        return "local model (placeholder coefficients)" if self.is_placeholder else "local model"

    def score(self, features: Sequence[AppointmentFeatures]) -> list[RiskScore]:
        now = self._clock.now()
        return [self._score_one(item, now) for item in features]

    def _score_one(self, item: AppointmentFeatures, now: Any) -> RiskScore:
        values = {
            "age": float(item.age),
            "lead_time_days": float(item.lead_time_days),
            "prior_appointments": float(item.prior_appointments),
            "prior_no_show_rate": float(item.prior_no_show_rate),
            "first_visit": 1.0 if item.prior_appointments == 0 else 0.0,
        }
        contributions: dict[str, float] = {}
        for name in NUMERIC_FEATURES:
            spec = self._model["numeric"][name]
            standardised = (values[name] - spec["mean"]) / (spec["scale"] or 1.0)
            contributions[name] = spec["coef"] * standardised
        contributions["weekday"] = float(self._model.get("weekday", {}).get(str(item.weekday), 0.0))

        logit = self._model["intercept"] + sum(contributions.values())
        probability = 1.0 / (1.0 + math.exp(-logit))
        pushing_up = sorted(
            ((name, value) for name, value in contributions.items() if value > 0),
            key=lambda pair: pair[1],
            reverse=True,
        )[:MAX_DRIVERS]
        return RiskScore(
            appointment_id=item.appointment_id,
            probability=round(probability, 4),
            drivers=tuple(Driver(name, round(value, 4)) for name, value in pushing_up),
            scored_by=self.name,
            scored_at=now,
        )
