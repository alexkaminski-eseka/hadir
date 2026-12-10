"""The kinds of slot the clinic offers, and the rules attached to each.

The minutes and AED values are illustrative. They are labelled as assumptions in
the UI and the README.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class SlotType(StrEnum):
    NEW_CONSULT = "NEW_CONSULT"
    FOLLOW_UP = "FOLLOW_UP"
    SPIROMETRY = "SPIROMETRY"
    SCREENING_CONSULT = "SCREENING_CONSULT"


@dataclass(frozen=True)
class SlotTypeRules:
    minutes: int
    value_aed: int
    in_person_only: bool
    video_allowed: bool
    prep_required: bool


DEFAULT_SLOT_RULES: dict[SlotType, SlotTypeRules] = {
    SlotType.NEW_CONSULT: SlotTypeRules(20, 600, False, False, False),
    SlotType.FOLLOW_UP: SlotTypeRules(20, 350, False, True, False),
    SlotType.SPIROMETRY: SlotTypeRules(30, 800, True, False, True),
    SlotType.SCREENING_CONSULT: SlotTypeRules(20, 400, False, False, False),
}
