"""The synthetic clinic: its shape, its canaries, and the scenarios it guarantees."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import pairwise

from hadir import seeding
from hadir.config import ClinicConfig
from hadir.scheduling.domain.policy import NoVideo
from hadir.scheduling.domain.slot import SlotState
from hadir.scheduling.domain.slot_types import SlotType
from tests.builders import CLINIC_DAY, NOW, POLICY, at
from tests.world import NEXT_DAY, World


def test_the_same_seed_gives_the_same_clinic():
    first = seeding.generate(CLINIC_DAY, booked_at=NOW)
    second = seeding.generate(CLINIC_DAY, booked_at=NOW)
    other = seeding.generate(CLINIC_DAY, booked_at=NOW, seed=1)

    assert first.patients == second.patients
    assert first.appointments == second.appointments
    assert first.features == second.features
    assert first.patients != other.patients


def test_the_clinic_day_has_about_forty_appointments(world: World):
    data = world.data
    on_the_day = [s for s in data.slots if s.start.date() == CLINIC_DAY]

    visits = [a for a in data.appointments if a.paired_with is None]
    assert len(visits) == 42
    assert Counter(a.type for a in visits) == {
        SlotType.FOLLOW_UP: 24,
        SlotType.NEW_CONSULT: 8,
        SlotType.SPIROMETRY: 8,
        SlotType.SCREENING_CONSULT: 2,
    }
    # And the breathing test that goes with each of the 8 new patients' consults, in a
    # second test room that has a slot after every consult but the last two of the day.
    assert len(data.appointments) == 50
    assert len(on_the_day) == 56 + 10
    assert sum(s.state is SlotState.BOOKED for s in on_the_day) == 50


def test_a_consult_is_twenty_minutes_and_a_breathing_test_thirty_on_every_day(world: World):
    lengths = {(slot.type, slot.minutes) for slot in world.data.slots}

    assert lengths == {
        (SlotType.NEW_CONSULT, 20),
        (SlotType.FOLLOW_UP, 20),
        (SlotType.SCREENING_CONSULT, 20),
        (SlotType.SPIROMETRY, 30),
    }


def test_no_two_slots_of_one_doctor_or_one_room_overlap(world: World):
    """One test room keeps up with a doctor's new patients because a follow-up comes
    between two of them. Two new patients in a row would need the room twice at once."""
    by_resource = defaultdict(list)
    for slot in world.data.slots:
        by_resource[slot.resource].append(slot)

    assert set(by_resource) == {"Dr A", "Dr B", "Spirometry room", seeding.TEST_ROOM}
    for slots in by_resource.values():
        slots.sort(key=lambda slot: slot.start)
        for earlier, later in pairwise(slots):
            assert earlier.end <= later.start, (earlier.resource, earlier.start, later.start)


def test_the_first_test_room_has_a_start_every_half_hour_and_none_over_lunch(world: World):
    starts = sorted(
        slot.start.time()
        for slot in world.data.slots
        if slot.resource == "Spirometry room" and slot.start.date() == CLINIC_DAY
    )

    assert len(starts) == 14
    assert all(start.minute in (0, 30) and start.hour != 12 for start in starts)
    assert starts[0] == at(CLINIC_DAY, 8).time() and starts[-1] == at(CLINIC_DAY, 15, 30).time()


def test_roughly_a_third_of_the_day_scores_as_at_risk(world: World):
    threshold = world.core.config.risk_threshold
    at_risk = [
        a for a in world.data.appointments
        if a.paired_with is None  # a test booked with a visit has no score of its own
        and world.core.risk.score_for(a.id).probability >= threshold
    ]  # fmt: skip
    assert 12 <= len(at_risk) <= 15


def test_every_patient_carries_canaries_in_the_sensitive_fields(world: World):
    patients = world.data.patients

    assert len(patients) == 57
    assert all("-CNRY" in p.surname for p in patients)
    assert all(p.phone.startswith("+971-5CNRY") for p in patients)
    assert all(tag.startswith("COND-CNRY") for p in patients for tag in p.condition_tags)
    assert len({p.date_of_birth for p in patients}) == len(patients)
    assert len({p.surname for p in patients}) == len(patients)
    assert len({p.phone for p in patients}) == len(patients)
    assert all("CNRY" not in p.first_name for p in patients)


def test_three_appointments_are_reserved_for_live_participants(world: World):
    reserved = [a for a in world.data.appointments if a.reserved_for_demo]
    starts = {(a.type, world.slot_of(a).start) for a in reserved}

    assert starts == {
        (SlotType.SPIROMETRY, at(CLINIC_DAY, 9)),
        (SlotType.NEW_CONSULT, at(CLINIC_DAY, 10, 40)),
        (SlotType.FOLLOW_UP, at(CLINIC_DAY, 11, 20)),
    }
    assert sorted(a.id for a in reserved) == sorted(world.data.demo_appointment_ids)


def test_the_seed_obeys_the_scheduling_policy(world: World):
    for appointment in world.data.appointments:
        slot = world.slot_of(appointment)
        assert POLICY.warnings_for(slot, appointment.is_new_patient) == frozenset()


def test_the_waitlist_can_refill_every_kind_of_slot(world: World):
    waitlist = world.data.waitlist
    kinds = Counter(tuple(sorted(t.value for t in e.eligible_types)) for e in waitlist)

    assert len(waitlist) == 15
    assert kinds == {
        ("NEW_CONSULT", "SCREENING_CONSULT"): 6,
        ("NEW_CONSULT",): 1,
        ("SPIROMETRY",): 5,
        ("FOLLOW_UP",): 3,
    }
    # Each reserved demo slot has someone on the waitlist who could take it.
    for appointment_id in world.data.demo_appointment_ids:
        slot = world.slot_of(world.core.appointments.get(appointment_id))
        probe = type(slot)(id="probe", start=slot.start, type=slot.type, minutes=slot.minutes,
                           resource=slot.resource)  # fmt: skip
        assert any(entry.can_take(probe) for entry in waitlist), slot.type


def test_the_next_clinic_day_has_the_slots_the_scenarios_need(world: World):
    for slot_type, hour, minute in [
        (SlotType.SPIROMETRY, 8, 0),
        (SlotType.SPIROMETRY, 15, 0),
        (SlotType.NEW_CONSULT, 13, 40),
        (SlotType.NEW_CONSULT, 15, 40),
        (SlotType.FOLLOW_UP, 8, 0),
        (SlotType.SCREENING_CONSULT, 10, 0),
    ]:
        assert world.open_slot(slot_type, NEXT_DAY, hour, minute).state is SlotState.OPEN


def test_slots_only_fall_on_clinic_days():
    config = ClinicConfig()
    saturday = date(2026, 12, 12)
    data = seeding.generate(saturday, booked_at=NOW)

    assert seeding.next_clinic_day(saturday, config) == date(2026, 12, 14)  # skips Sunday
    assert all(s.start.weekday() in config.clinic_weekdays for s in data.slots)


# --- the visit a follow-up follows ------------------------------------------------

FINGERPRINT = "468eeb407279fb6b358a0a8c1413d31865b24e454e8671141b6bdb70fa1b3f5e"


def test_every_follow_up_follows_an_earlier_visit_and_nothing_else_does(world: World):
    for appointment in world.data.appointments:
        if appointment.type is SlotType.FOLLOW_UP:
            assert appointment.follows_visit_on is not None
            assert appointment.follows_visit_on < CLINIC_DAY
            # The clinic was open on the day of the earlier visit.
            assert appointment.follows_visit_on.weekday() in world.core.config.clinic_weekdays
        else:
            assert appointment.follows_visit_on is None


def test_the_live_participants_follow_up_can_be_a_video_visit_for_some_days_yet(world: World):
    demo = world.demo_appointment(SlotType.FOLLOW_UP)
    last_day = demo.follows_visit_on + timedelta(days=14)

    # Ten days before the clinic day is a Sunday, so the earlier visit is the Monday after.
    assert demo.follows_visit_on == date(2026, 11, 30)
    assert last_day >= CLINIC_DAY + timedelta(days=4)
    assert world.core.scheduling.why_not_video(demo.id) is None
    assert POLICY.why_not_video(demo.type, demo.follows_visit_on, last_day) is None
    the_day_after = last_day + timedelta(days=1)
    refused = POLICY.why_not_video(demo.type, demo.follows_visit_on, the_day_after)
    assert refused is NoVideo.OUTSIDE_WINDOW


def test_every_follow_up_a_run_contacts_can_be_a_video_visit(world: World):
    plan = world.core.prepare_run(CLINIC_DAY, "run-test")
    contacted = [world.core.appointments.get(contact.appointment_id) for contact in plan.to_contact]
    follow_ups = [a for a in contacted if a.type is SlotType.FOLLOW_UP]

    assert len(follow_ups) >= 3
    assert all(world.core.scheduling.why_not_video(a.id) is None for a in follow_ups)


def test_some_follow_ups_are_too_long_after_the_earlier_visit_for_video(world: World):
    reasons = Counter(
        world.core.scheduling.why_not_video(a.id)
        for a in world.data.appointments
        if a.type is SlotType.FOLLOW_UP
    )

    assert reasons[NoVideo.OUTSIDE_WINDOW] >= 1 and reasons[None] >= 2
    assert set(reasons) == {None, NoVideo.OUTSIDE_WINDOW}


def test_the_seed_gives_the_same_patients_slots_bookings_and_scores_as_before():
    """A fingerprint of what the seed makes from the day's template: 20-minute consults
    and a test room with a start every 30 minutes. It leaves out earlier visits and the
    breathing test that goes with a new patient's visit.

    Whatever is added to the seed later has to leave these as they are: the ids, the
    names, the features that are scored, the slots and the waitlist. The second test
    room and the tests booked in it are left out here and counted in their own tests.
    """
    data = seeding.generate(CLINIC_DAY, booked_at=NOW)
    data.slots = [slot for slot in data.slots if slot.resource != seeding.TEST_ROOM]
    data.appointments = [a for a in data.appointments if a.paired_with is None]
    lines = [
        f"{p.id} {p.first_name} {p.surname} {p.date_of_birth} {p.phone} {p.preferred_language} "
        f"{p.condition_tags}"
        for p in data.patients
    ]
    lines += [f"{s.id} {s.start.isoformat()} {s.type.value} {s.resource}" for s in data.slots]
    lines += [
        f"{a.id} {a.patient_id} {a.slot_id} {a.type.value} {a.is_new_patient} {a.reserved_for_demo}"
        for a in data.appointments
    ]
    lines += [
        f"{f.appointment_id} {f.age} {f.lead_time_days} {f.weekday} {f.prior_appointments} "
        f"{f.prior_no_show_rate}"
        for f in data.features
    ]
    lines += [
        f"{e.id} {e.patient_id} {sorted(t.value for t in e.eligible_types)} {e.priority} "
        f"{e.added_at.isoformat()} {e.is_new_patient}"
        for e in data.waitlist
    ]

    assert hashlib.sha256("\n".join(lines).encode()).hexdigest() == FINGERPRINT
