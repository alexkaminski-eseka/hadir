"""The risk scorer port.

Two adapters sit behind it: a local logistic regression that always works, and a
DataRobot batch scorer that is not built yet. Scoring tomorrow's list is a batch
job, so the port takes the whole list at once.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from hadir.risk.domain import AppointmentFeatures, RiskScore


class RiskScorer(Protocol):
    @property
    def name(self) -> str:
        """Shown on the console so it is clear which model produced the scores."""
        ...

    def score(self, features: Sequence[AppointmentFeatures]) -> list[RiskScore]: ...
