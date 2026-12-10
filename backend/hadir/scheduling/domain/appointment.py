"""An appointment and the things that may happen to it."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from hadir.scheduling.domain.policy import SchedulingPolicy
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.errors import NotPermitted, RuleViolation
from hadir.shared.events import Actor


class AppointmentStatus(StrEnum):
    SCHEDULED = "SCHEDULED"
    AT_RISK = "AT_RISK"
    IN_OUTREACH = "IN_OUTREACH"
    CONFIRMED = "CONFIRMED"
    RESCHEDULED = "RESCHEDULED"
    CONVERTED_TO_VIDEO = "CONVERTED_TO_VIDEO"
    CANCELLED = "CANCELLED"
    ESCALATED = "ESCALATED"  # with a person at the clinic
    RESOLVED_BY_PERSON = "RESOLVED_BY_PERSON"  # a person at the clinic dealt with it


# What a patient's own answer makes of a visit. A hand-over to a person does not undo it.
BOOKED_RESULTS = frozenset(
    {
        AppointmentStatus.CONFIRMED,
        AppointmentStatus.RESCHEDULED,
        AppointmentStatus.CONVERTED_TO_VIDEO,
    }
)


class Modality(StrEnum):
    IN_PERSON = "IN_PERSON"
    VIDEO = "VIDEO"


class BookingOrigin(StrEnum):
    SEED = "SEED"
    BACKFILL = "BACKFILL"


@dataclass
class Appointment:
    id: str
    patient_id: str
    slot_id: str
    type: SlotType
    is_new_patient: bool = False
    modality: Modality = Modality.IN_PERSON
    status: AppointmentStatus = AppointmentStatus.SCHEDULED
    origin: BookingOrigin = BookingOrigin.SEED
    reserved_for_demo: bool = False
    late_new_patient: bool = False  # booked into a warned slot after the patient accepted
    # What the status was just before the visit was handed to a person.
    status_before_handover: AppointmentStatus | None = None
    follows_visit_on: date | None = None  # the day of the visit a follow-up follows
    # On a breathing test booked with a new patient's visit: that visit's appointment.
    paired_with: str | None = None
    # On a new patient's visit. No test could be booked with it, so a person has to
    # arrange one. Or the doctor has said that this visit needs no test.
    test_to_arrange: bool = False
    test_not_needed: bool = False

    def flag_at_risk(self) -> None:
        if self.status is AppointmentStatus.SCHEDULED:
            self.status = AppointmentStatus.AT_RISK

    def start_outreach(self) -> None:
        self._require_not_cancelled()
        if self.paired_with is not None:
            raise RuleViolation("a breathing test booked with a visit is reached through it")
        self.status = AppointmentStatus.IN_OUTREACH

    def confirm(self) -> None:
        self._require_not_cancelled()
        self.status = AppointmentStatus.CONFIRMED

    def convert_to_video(self, policy: SchedulingPolicy, visit_day: date) -> None:
        """``visit_day`` is the day this appointment is booked for."""
        self._require_not_cancelled()
        policy.require_video(self.type, self.follows_visit_on, visit_day)
        self.modality = Modality.VIDEO
        self.status = AppointmentStatus.CONVERTED_TO_VIDEO

    def move_to(
        self, slot_id: str, *, late_new_patient: bool, may_stay_video: bool = False
    ) -> None:
        """A video visit stays one only if the caller says the new day allows it."""
        self._require_not_cancelled()
        self.slot_id = slot_id
        self.late_new_patient = late_new_patient
        if not may_stay_video:
            self.modality = Modality.IN_PERSON
        self.status = AppointmentStatus.RESCHEDULED

    def mark_escalated(self) -> None:
        """The visit is with a person now. It remembers what it was before."""
        self._require_not_cancelled()
        if self.status is not AppointmentStatus.ESCALATED:
            # A second matter must not replace what came before the first.
            self.status_before_handover = self.status
        self.status = AppointmentStatus.ESCALATED

    def back_from_a_person(self, *, to_the_agent: bool) -> None:
        """The person this visit was waiting for has dealt with it.

        A visit that was confirmed, moved or changed to video before the hand-over
        is that again. Any other visit goes back to where it was if the agent takes
        the conversation up again. If not, it says that a person dealt with it.
        """
        if self.status is not AppointmentStatus.ESCALATED:
            return  # not with a person, or cancelled: nothing to come back from
        before, self.status_before_handover = self.status_before_handover, None
        if before in BOOKED_RESULTS:
            self.status = before
        elif to_the_agent:
            self.status = before or AppointmentStatus.IN_OUTREACH
        else:
            self.status = AppointmentStatus.RESOLVED_BY_PERSON

    def settled_by_a_person(self) -> None:
        """A person closed a matter the agent had not finished. The booking stands."""
        if self.status is AppointmentStatus.IN_OUTREACH:
            self.status = AppointmentStatus.RESOLVED_BY_PERSON
        else:
            self.back_from_a_person(to_the_agent=False)

    def cancel(self, actor: Actor) -> None:
        """Cancelling without a rebook is irreversible, so only a coordinator may do it."""
        if actor is not Actor.COORDINATOR:
            raise NotPermitted("only a coordinator can cancel without rebooking")
        # The slot of a cancelled visit may be someone else's by now.
        self._require_not_cancelled()
        self.status = AppointmentStatus.CANCELLED

    def end_with_its_visit(self) -> None:
        """A breathing test booked with a visit ends when the visit is cancelled, or
        moves to a time with no test slot after it.

        Only such a test can end this way. Any other appointment ends through
        ``cancel``, which only a coordinator may call.
        """
        if self.paired_with is None:
            raise NotPermitted("only a breathing test booked with a visit ends with it")
        self._require_not_cancelled()
        self.status = AppointmentStatus.CANCELLED

    def _require_not_cancelled(self) -> None:
        if self.status is AppointmentStatus.CANCELLED:
            raise RuleViolation("appointment is cancelled")
