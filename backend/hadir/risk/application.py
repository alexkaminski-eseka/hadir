"""Scoring a day's appointments and caching the result.

Scores are computed once, as a batch, and cached. "Run tomorrow" reads the
cache, so a live demo never waits on an external scoring job.
"""

from __future__ import annotations

from collections.abc import Sequence

from hadir.risk.domain import AppointmentFeatures, RiskScore, Signal, signals_from
from hadir.risk.ports import RiskScorer
from hadir.shared.events import Ctx, EventBus, EventType


class RiskService:
    def __init__(self, *, scorer: RiskScorer, bus: EventBus) -> None:
        self._scorer = scorer
        self._bus = bus
        self._scores: dict[str, RiskScore] = {}

    @property
    def scorer_name(self) -> str:
        return self._scorer.name

    def score_day(self, features: Sequence[AppointmentFeatures], ctx: Ctx) -> list[RiskScore]:
        scores = self._scorer.score(features)
        for score in scores:
            self._scores[score.appointment_id] = score
            self._bus.emit(
                EventType.APPOINTMENT_SCORED,
                ctx,
                appointment_id=score.appointment_id,
                probability=score.probability,
                signals=[signal.value for signal in signals_from(score.drivers)],
                scored_by=score.scored_by,
            )
        return scores

    def restore(self, features: Sequence[AppointmentFeatures]) -> None:
        """Fill the cache again for a clinic opened from its file. Nothing is emitted:
        the log already says what was scored. A score depends on the features alone,
        so it is the same score."""
        for score in self._scorer.score(features):
            self._scores[score.appointment_id] = score

    def score_for(self, appointment_id: str) -> RiskScore | None:
        return self._scores.get(appointment_id)

    def signals_for(self, appointment_id: str) -> list[Signal]:
        score = self.score_for(appointment_id)
        return signals_from(score.drivers) if score else []
