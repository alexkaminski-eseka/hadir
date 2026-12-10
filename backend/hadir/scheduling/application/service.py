"""Scheduling use cases.

Other contexts reach scheduling through this service, never through its
repositories. Each method loads aggregates, lets the domain decide, and emits
the events that describe what changed.
"""

from __future__ import annotations

from collections.abc import Collection
from datetime import date, datetime, time
from enum import StrEnum

from hadir.config import ClinicConfig
from hadir.scheduling.domain import booking
from hadir.scheduling.domain.appointment import Appointment, AppointmentStatus
from hadir.scheduling.domain.policy import (
    NoVideo,
    PolicyWarning,
    RankedSlot,
    SchedulingPolicy,
    Why,
)
from hadir.scheduling.domain.slot import Slot, SlotState
from hadir.shared.clock import Clock
from hadir.shared.errors import HoldExpired, RuleViolation
from hadir.shared.events import Ctx, EventBus, EventType
from hadir.shared.ids import new_id
from hadir.shared.repository import InMemoryRepository


class TimeOfDay(StrEnum):
    ANY = "any"
    EARLY_MORNING = "early_morning"
    MORNING = "morning"
    AFTERNOON = "afternoon"

    def matches(self, start: time) -> bool:
        if self is TimeOfDay.EARLY_MORNING:
            return start < time(10, 0)
        if self is TimeOfDay.MORNING:
            return start < time(12, 0)
        if self is TimeOfDay.AFTERNOON:
            return start >= time(12, 0)
        return True


class SchedulingService:
    def __init__(
        self,
        *,
        slots: InMemoryRepository[Slot],
        appointments: InMemoryRepository[Appointment],
        policy: SchedulingPolicy,
        config: ClinicConfig,
        clock: Clock,
        bus: EventBus,
    ) -> None:
        self._slots = slots
        self._appointments = appointments
        self._policy = policy
        self._config = config
        self._clock = clock
        self._bus = bus

    # --- reads ---------------------------------------------------------------

    def appointment(self, appointment_id: str) -> Appointment:
        return self._appointments.get(appointment_id)

    def slot(self, slot_id: str) -> Slot:
        return self._slots.get(slot_id)

    def slot_of(self, appointment: Appointment) -> Slot:
        return self._slots.get(appointment.slot_id)

    def paired_test_of(self, appointment_id: str) -> Appointment | None:
        """The breathing test booked with this visit, if it has one."""
        found = self._appointments.where(
            lambda a: (
                a.paired_with == appointment_id and a.status is not AppointmentStatus.CANCELLED
            )
        )
        return found[0] if found else None

    def test_slot_kept_for(self, visit_slot: Slot) -> Slot | None:
        """The breathing-test slot that is kept for the visit in this slot, if there is one."""
        found = self._slots.where(lambda s: s.follows_slot_id == visit_slot.id)
        return found[0] if found else None

    def warnings_for(self, appointment_id: str, slot_id: str) -> frozenset[PolicyWarning]:
        appointment = self.appointment(appointment_id)
        return self._policy.warnings_for(self.slot(slot_id), appointment.is_new_patient)

    def why_not_video(self, appointment_id: str) -> NoVideo | None:
        """Why this visit cannot be a video visit on the day it is booked for. None if it can."""
        appointment = self.appointment(appointment_id)
        return self._policy.why_not_video(
            appointment.type, appointment.follows_visit_on, self.slot_of(appointment).start.date()
        )

    def still_bookable(self, appointment_id: str, slot_ids: Collection[str]) -> list[Slot]:
        """Of these slots, the ones this appointment could still move to, earliest first.

        A slot counts if it is open, or held for this appointment. A slot that is
        past, booked, or held for someone else does not.
        """
        now = self._clock.now()
        found = []
        for slot_id in slot_ids:
            slot = self.slot(slot_id)
            open_now = slot.is_available(now)  # also drops a hold that has run out
            held_here = slot.hold is not None and slot.hold.holder_id == appointment_id
            if slot.start > now and (open_now or held_here):
                found.append(slot)
        return sorted(found, key=lambda slot: (slot.start, slot.id))

    def alternatives(
        self,
        appointment_id: str,
        *,
        date_from: date,
        date_to: date,
        time_of_day: TimeOfDay = TimeOfDay.ANY,
        requested_start: datetime | None = None,
    ) -> list[RankedSlot]:
        """Open slots of the same type, ranked by the clinic's policy.

        Returns at most ``alternatives_limit`` slots, plus the slot the patient
        asked for by name if it is open, even when it carries a warning.
        """
        appointment = self.appointment(appointment_id)
        now = self._clock.now()
        open_now = [
            slot for slot in self._slots.all() if slot.start > now and slot.is_available(now)
        ]
        same_type = [
            slot
            for slot in open_now
            if slot.type is appointment.type
            and slot.id != appointment.slot_id
            and not slot.kept_for_a_visit  # only that visit's own breathing test goes there
        ]
        candidates = [
            slot
            for slot in same_type
            if date_from <= slot.start.date() <= date_to and time_of_day.matches(slot.start.time())
        ]
        ranked = self._policy.rank(candidates, appointment.is_new_patient, open_now)
        ranked = ranked[: self._config.alternatives_limit]

        if requested_start is not None:
            asked = next((slot for slot in same_type if slot.start == requested_start), None)
            if asked is not None and all(item.slot.id != asked.id for item in ranked):
                warnings = self._policy.warnings_for(asked, appointment.is_new_patient)
                why = Why.LATE_SLOT if warnings else Why.REQUESTED
                ranked.append(RankedSlot(asked, why, warnings))
        return ranked

    # --- writes --------------------------------------------------------------

    def flag_at_risk(self, appointment_id: str, ctx: Ctx) -> None:
        appointment = self.appointment(appointment_id)
        appointment.flag_at_risk()
        value = self._config.slot_rules[appointment.type].value_aed
        self._bus.emit(
            EventType.APPOINTMENT_FLAGGED_AT_RISK,
            ctx,
            appointment_id=appointment.id,
            value_at_risk=value,
        )

    def start_outreach(self, appointment_id: str) -> None:
        self.appointment(appointment_id).start_outreach()

    def mark_escalated(self, appointment_id: str) -> None:
        self.appointment(appointment_id).mark_escalated()

    def back_from_a_person(self, appointment_id: str, *, to_the_agent: bool) -> None:
        """The person this visit was waiting for has dealt with it."""
        self.appointment(appointment_id).back_from_a_person(to_the_agent=to_the_agent)

    def settled_by_a_person(self, appointment_id: str) -> None:
        """A person closed a matter the agent had not finished. The booking stands."""
        self.appointment(appointment_id).settled_by_a_person()

    def hold(
        self,
        appointment_id: str,
        slot_id: str,
        acknowledged: Collection[PolicyWarning],
        ctx: Ctx,
    ) -> Slot:
        appointment = self.appointment(appointment_id)
        slot = self.slot(slot_id)
        if slot.type is not appointment.type:
            raise RuleViolation("a reschedule must keep the same appointment type")
        if slot.kept_for_a_visit:
            raise RuleViolation("that time is kept for the breathing test of another visit")
        self._policy.require_acknowledged(slot, appointment.is_new_patient, acknowledged)

        now = self._clock.now()
        for other in self._held_by(appointment.id):
            if other.id != slot.id:
                other.release_hold(appointment.id)  # one hold per appointment
        slot.hold_for(appointment.id, now, self._config.hold_ttl)
        assert slot.hold is not None
        self._bus.emit(
            EventType.SLOT_HELD,
            ctx,
            slot_id=slot.id,
            holder=appointment.id,
            expires_at=slot.hold.expires_at.isoformat(),
        )
        return slot

    def reschedule(
        self,
        appointment_id: str,
        slot_id: str,
        acknowledged: Collection[PolicyWarning],
        ctx: Ctx,
    ) -> Slot:
        appointment = self.appointment(appointment_id)
        old_slot = self.slot_of(appointment)
        new_slot = self.slot(slot_id)
        now = self._clock.now()
        try:
            booking.reschedule(appointment, old_slot, new_slot, self._policy, acknowledged, now)
        except HoldExpired:
            self._bus.emit(EventType.HOLD_EXPIRED, ctx, slot_id=new_slot.id, holder=appointment.id)
            raise
        self._bus.emit(
            EventType.APPOINTMENT_RESCHEDULED,
            ctx,
            appointment_id=appointment.id,
            from_slot=old_slot.id,
            to_slot=new_slot.id,
            late_new_patient=appointment.late_new_patient,
            modality=appointment.modality.value,
        )
        # Before the old time is offered to the waitlist, so that whoever takes it
        # finds the slot for the breathing test free.
        self._test_follows(appointment, new_slot, now, ctx)
        self._emit_freed(old_slot, ctx)
        return new_slot

    def confirm(self, appointment_id: str, ctx: Ctx) -> None:
        appointment = self.appointment(appointment_id)
        appointment.confirm()
        self._bus.emit(EventType.APPOINTMENT_CONFIRMED, ctx, appointment_id=appointment.id)

    def convert_to_video(self, appointment_id: str, ctx: Ctx) -> None:
        appointment = self.appointment(appointment_id)
        appointment.convert_to_video(self._policy, self.slot_of(appointment).start.date())
        self._bus.emit(EventType.APPOINTMENT_CONVERTED_TO_VIDEO, ctx, appointment_id=appointment.id)

    def cancel(self, appointment_id: str, ctx: Ctx) -> None:
        """Cancel without a rebook. The domain refuses unless the actor is a coordinator."""
        appointment = self.appointment(appointment_id)
        slot = self.slot_of(appointment)
        test = self.paired_test_of(appointment.id)
        test_slot = self.slot_of(test) if test else None
        appointment.cancel(ctx.actor)
        slot.free()
        if test is not None and test_slot is not None:
            # The breathing test booked with the visit goes with it. Its slot stays kept
            # for whoever takes the visit's time.
            booking.end_test_with_visit(test, test_slot, appointment)
        self._bus.emit(EventType.APPOINTMENT_CANCELLED, ctx, appointment_id=appointment.id)
        if test is not None and test_slot is not None:
            self._emit_released(test, test_slot, ctx, "VISIT_CANCELLED")
        self._emit_freed(slot, ctx)

    def release_paired_test(self, slot_id: str, ctx: Ctx) -> Slot:
        """The doctor says that the visit in this slot needs no breathing test.

        ``slot_id`` is the visit's slot or the test's. A booked test is cancelled. A
        kept time with no test in it, after a returning patient's visit, is given up.
        Either way the time is free for anyone, so the waitlist is offered it. The
        domain refuses unless the actor is a coordinator, before anything changes.
        """
        slot = self.slot(slot_id)
        visit_slot = self.slot(slot.follows_slot_id) if slot.follows_slot_id else slot
        visit = self.appointment(visit_slot.appointment_id) if visit_slot.appointment_id else None
        if visit is None:
            raise RuleViolation("no visit is booked there")
        test = self.paired_test_of(visit.id)
        if test is not None:
            test_slot = self.slot_of(test)
            booking.release_paired_test(test, test_slot, visit, ctx.actor)
        else:
            kept = self.test_slot_kept_for(visit_slot)
            if kept is None:
                raise RuleViolation("no breathing test is booked with this visit")
            test_slot = kept
            booking.release_kept_slot(test_slot, visit_slot, visit, ctx.actor)
        self._bus.emit(
            EventType.PAIRED_TEST_RELEASED,
            ctx,
            appointment_id=test.id if test else None,
            paired_with=visit.id,
            slot_id=test_slot.id,
            reason="NOT_NEEDED",
        )
        self._emit_freed(test_slot, ctx)
        return test_slot

    def expire_due_holds(self, ctx: Ctx) -> int:
        now = self._clock.now()
        expired = 0
        for slot in self._slots.where(lambda s: s.state is SlotState.HELD):
            holder = slot.hold.holder_id if slot.hold else None
            if slot.expire_hold_if_due(now):
                expired += 1
                self._bus.emit(EventType.HOLD_EXPIRED, ctx, slot_id=slot.id, holder=holder)
        return expired

    # --- helpers -------------------------------------------------------------

    def _held_by(self, holder_id: str) -> list[Slot]:
        return self._slots.where(
            lambda s: (
                s.state is SlotState.HELD and s.hold is not None and s.hold.holder_id == holder_id
            )
        )

    def _test_follows(self, visit: Appointment, visit_slot: Slot, now: datetime, ctx: Ctx) -> None:
        """What a visit's move does to the breathing test that goes with it.

        The test moves into the slot kept for the visit's new time. Where no slot is
        kept, or the doctor gave it away, the test ends and the visit is marked, so
        that a person arranges one. A visit that was waiting for a test gets one if
        its new time has a slot.
        """
        if not booking.needs_a_test(visit):
            return
        test = self.paired_test_of(visit.id)
        kept = self.test_slot_kept_for(visit_slot)
        if kept is not None and not kept.is_available(now):
            kept = None
        if test is None:
            if kept is None:
                visit.test_to_arrange = True
            else:
                self.book_paired_test(visit, visit_slot, kept, ctx)
            return
        left = self.slot_of(test)
        if kept is None:
            booking.leave_test_to_arrange(test, left, visit)
            self._emit_released(test, left, ctx, "NO_TEST_SLOT_AFTER_VISIT")
            return
        booking.move_paired_test(test, left, kept, visit, visit_slot, now, self._config.hold_ttl)
        self._bus.emit(
            EventType.PAIRED_TEST_MOVED,
            ctx,
            appointment_id=test.id,
            paired_with=visit.id,
            from_slot=left.id,
            to_slot=kept.id,
        )

    def book_paired_test(
        self, visit: Appointment, visit_slot: Slot, test_slot: Slot, ctx: Ctx
    ) -> Appointment:
        """Book the breathing test that goes with a new patient's visit, in its kept slot."""
        test = booking.book_paired_test(
            visit, visit_slot, test_slot, new_id("apt"), self._clock.now(), self._config.hold_ttl
        )
        self._appointments.add(test)
        self._bus.emit(
            EventType.PAIRED_TEST_BOOKED,
            ctx,
            appointment_id=test.id,
            paired_with=visit.id,
            slot_id=test_slot.id,
        )
        return test

    def _emit_released(self, test: Appointment, slot: Slot, ctx: Ctx, reason: str) -> None:
        self._bus.emit(
            EventType.PAIRED_TEST_RELEASED,
            ctx,
            appointment_id=test.id,
            paired_with=test.paired_with,
            slot_id=slot.id,
            reason=reason,
        )

    def _emit_freed(self, slot: Slot, ctx: Ctx) -> None:
        self._bus.emit(
            EventType.SLOT_FREED,
            ctx,
            slot_id=slot.id,
            type=slot.type.value,
            value=self._config.slot_rules[slot.type].value_aed,
        )
