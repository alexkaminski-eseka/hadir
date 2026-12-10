"""Synthetic clinic data. Nothing here describes a real person.

One clinic day of about 40 appointments, open slots on the following days, a
waitlist, and three appointments reserved for live demo participants. The same
seed always produces the same data.

Every patient carries canary values in the sensitive fields (surname, phone,
condition tags, date of birth). The security tests search every output for
them.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import TYPE_CHECKING

from hadir.config import ClinicConfig
from hadir.engagement.domain.patients import PatientRecord
from hadir.risk.domain import AppointmentFeatures
from hadir.scheduling.domain import booking
from hadir.scheduling.domain.appointment import Appointment
from hadir.scheduling.domain.policy import SchedulingPolicy
from hadir.scheduling.domain.slot import Slot
from hadir.scheduling.domain.slot_types import SlotType
from hadir.scheduling.domain.waitlist import AvailabilityWindow, WaitlistEntry
from hadir.shared.clock import CLINIC_TZ
from hadir.shared.events import SYSTEM

if TYPE_CHECKING:
    from hadir.core import Core

DEFAULT_SEED = 20261209
FOLLOWING_DAYS = 5
OPEN_SHARE_ON_FOLLOWING_DAYS = 0.35
AT_RISK_PROFILES = 11  # plus the three demo appointments: about 14 of 40 at risk
SEED_HOLD = timedelta(minutes=1)
# Where a new patient has the breathing test that goes with the consult. Each consult
# that leaves room for one has a slot here, straight after it.
TEST_ROOM = "Spirometry room 2"
# The live participant's follow-up may be a video visit on the clinic day and for at
# least this many days after it. A later day shows the clinic's rule saying no.
DEMO_VIDEO_DAYS_LEFT = 4

NC, FU, SP, SC = (
    SlotType.NEW_CONSULT,
    SlotType.FOLLOW_UP,
    SlotType.SPIROMETRY,
    SlotType.SCREENING_CONSULT,
)

# (resource, slot type, start times). Resource names are placeholders.
#
# Every consult with a doctor is 20 minutes and a breathing test is 30. A new patient's
# consult has its test straight after it, in the one room kept for that. So while a doctor
# sees new patients, every second visit is a follow-up: the room is free again when the
# next new patient comes out. The last two consults of the day end too late for a test.
# They stay new-patient times, and they are the ones the clinic warns about.
DAY_TEMPLATE: list[tuple[str, SlotType, list[str]]] = [
    ("Dr A", NC, ["08:00", "08:40", "09:20", "10:00", "10:40", "11:20"]),
    ("Dr A", FU, ["08:20", "09:00", "09:40", "10:20", "11:00", "11:40"]),
    (
        "Dr A",
        FU,
        ["13:00", "13:20", "13:40", "14:00", "14:20", "14:40", "15:00", "15:20", "15:40"],
    ),
    (
        "Dr B",
        FU,
        ["08:00", "08:20", "08:40", "09:00", "09:20", "09:40", "11:00", "11:20", "11:40"],
    ),
    ("Dr B", SC, ["10:00", "10:20", "10:40"]),
    ("Dr B", NC, ["13:00", "13:40", "14:20", "15:00", "15:20", "15:40"]),
    ("Dr B", FU, ["13:20", "14:00", "14:40"]),
    (
        "Spirometry room",
        SP,
        [
            "08:00",
            "08:30",
            "09:00",
            "09:30",
            "10:00",
            "10:30",
            "11:00",
            "11:30",
            "13:00",
            "13:30",
            "14:00",
            "14:30",
            "15:00",
            "15:30",
        ],
    ),
]

# Left open on the clinic day. The two late new-patient slots are never pre-booked, and
# the test room has free times through the day.
OPEN_ON_CLINIC_DAY = {
    ("Dr B", NC, "15:00"),
    ("Dr B", NC, "15:20"),
    ("Dr B", NC, "15:40"),
    ("Dr A", NC, "11:20"),
    ("Spirometry room", SP, "10:30"),
    ("Spirometry room", SP, "11:30"),
    ("Spirometry room", SP, "13:30"),
    ("Spirometry room", SP, "14:30"),
    ("Spirometry room", SP, "15:00"),
    ("Spirometry room", SP, "15:30"),
    ("Dr A", FU, "15:20"),
    ("Dr A", FU, "15:40"),
    ("Dr B", FU, "11:40"),
    ("Dr B", SC, "10:40"),
}

# Claimed by live participants through the join page. The simulator skips them.
DEMO_SLOTS = [
    ("Spirometry room", SP, "09:00"),
    ("Dr A", NC, "10:40"),
    ("Dr B", FU, "11:20"),
]

# Always open on the first following clinic day, so the demo scenarios have somewhere to go:
# an early breathing test, a paired new-patient slot, a late one, and a follow-up.
GUARANTEED_NEXT_DAY = {
    ("Spirometry room", SP, "08:00"),
    ("Spirometry room", SP, "15:00"),
    ("Dr B", NC, "13:40"),
    ("Dr B", NC, "15:40"),
    ("Dr B", FU, "08:00"),
    ("Dr B", SC, "10:00"),
}

FIRST_NAMES = [
    "Ahmed", "Fatima", "Mohammed", "Aisha", "Khalid", "Mariam", "Yousef", "Layla", "Hassan",
    "Noor", "Salem", "Huda", "Tariq", "Reem", "Sami", "Dana", "Priya", "Rahul", "Anil", "Deepa",
    "Sanjay", "Kavita", "Imran", "Sana", "Arjun", "Meera", "Maria", "Jose", "Grace", "Ramon",
    "Liza", "Carlo", "John", "Sarah", "James", "Emma", "Liam", "Olivia", "Daniel", "Sophie",
    "Wei", "Mei",
]  # fmt: skip
SURNAMES = [
    "Al Mansoori", "Haddad", "Khan", "Sharma", "Nair", "Santos", "Reyes", "Smith", "Brown",
    "Ali", "Hussain", "Farouk", "Qasim", "Menon", "Cruz", "Taylor", "Wilson", "Aziz", "Darwish",
    "Iyer",
]  # fmt: skip


@dataclass
class SeedData:
    clinic_date: date
    patients: list[PatientRecord] = field(default_factory=list)
    slots: list[Slot] = field(default_factory=list)
    appointments: list[Appointment] = field(default_factory=list)
    waitlist: list[WaitlistEntry] = field(default_factory=list)
    features: list[AppointmentFeatures] = field(default_factory=list)
    demo_appointment_ids: list[str] = field(default_factory=list)


def next_clinic_day(after: date, config: ClinicConfig) -> date:
    """The first clinic day strictly after the given date."""
    day = after + timedelta(days=1)
    while day.weekday() not in config.clinic_weekdays:
        day += timedelta(days=1)
    return day


def generate(
    clinic_date: date,
    *,
    booked_at: datetime,
    seed: int = DEFAULT_SEED,
    config: ClinicConfig | None = None,
) -> SeedData:
    config = config or ClinicConfig()
    rng = random.Random(seed)  # noqa: S311 - repeatable synthetic data, not security
    builder = _Builder(rng, clinic_date, booked_at, config)
    builder.build_clinic_day()
    builder.build_following_days()
    builder.build_waitlist()
    # Last, and with a random source of its own, so that nothing made above changes.
    builder.build_earlier_visits(random.Random(f"{seed}:earlier-visits"))  # noqa: S311
    builder.build_paired_tests(random.Random(f"{seed}:paired-tests"))  # noqa: S311
    return builder.data


def load(core: Core, data: SeedData) -> None:
    """Put seed data into a fresh core and score the day."""
    for record in data.patients:
        core.directory.add(record)
    for slot in data.slots:
        core.slots.add(slot)
    for appointment in data.appointments:
        core.appointments.add(appointment)
    for entry in data.waitlist:
        core.waitlist.add(entry)
    core.risk.score_day(data.features, SYSTEM)


def restore(core: Core, data: SeedData) -> None:
    """Give a core that was opened from its file what the file does not hold.

    The file holds the slots, the appointments, the waitlist and everything that
    happened. The patient directory and the scores are rebuilt from the same seed.
    """
    for record in data.patients:
        core.directory.add(record)
    core.risk.restore(data.features)


class _Builder:
    def __init__(
        self, rng: random.Random, clinic_date: date, booked_at: datetime, config: ClinicConfig
    ) -> None:
        self.rng = rng
        self.clinic_date = clinic_date
        self.booked_at = booked_at
        self.config = config
        self.policy = SchedulingPolicy(
            clinic_close=config.clinic_close,
            rules=config.slot_rules,
            video_follow_up_days=config.video_follow_up_days,
        )
        self._likely_missed: set[str] = set()  # appointments the seed gave a risky profile
        self.data = SeedData(clinic_date=clinic_date)
        self._used_dobs: set[date] = set()
        self._used_canaries: set[str] = set()

    # --- the clinic day ------------------------------------------------------

    def build_clinic_day(self) -> None:
        bookable: list[tuple[Slot, bool]] = []
        for resource, slot_type, starts in DAY_TEMPLATE:
            for start in starts:
                slot = self._slot(self.clinic_date, resource, slot_type, start)
                key = (resource, slot_type, start)
                if key not in OPEN_ON_CLINIC_DAY:
                    bookable.append((slot, key in DEMO_SLOTS))

        ordinary = [slot for slot, is_demo in bookable if not is_demo]
        at_risk_ids = {slot.id for slot in self.rng.sample(ordinary, AT_RISK_PROFILES)}
        for slot, is_demo in bookable:
            self._book(slot, at_risk=is_demo or slot.id in at_risk_ids, demo=is_demo)

    def _book(self, slot: Slot, *, at_risk: bool, demo: bool) -> None:
        is_new = slot.type is NC
        features = self._features(is_new=is_new, at_risk=at_risk, demo=demo)
        patient = self._patient(age=features["age"], first_name="Guest" if demo else None)
        appointment = Appointment(
            id=self._id("apt"),
            patient_id=patient.id,
            slot_id=slot.id,
            type=slot.type,
            is_new_patient=is_new,
            reserved_for_demo=demo,
        )
        # The seed uses the same path as every other booking, so it obeys the same policy.
        self.policy.require_acknowledged(slot, is_new, ())
        slot.hold_for(appointment.id, self.booked_at, SEED_HOLD)
        slot.book(appointment.id, appointment.id, self.booked_at)

        self.data.appointments.append(appointment)
        self.data.features.append(
            AppointmentFeatures(
                appointment_id=appointment.id, weekday=self.clinic_date.weekday(), **features
            )
        )
        if demo:
            self.data.demo_appointment_ids.append(appointment.id)
        if at_risk:
            self._likely_missed.add(appointment.id)

    def _features(self, *, is_new: bool, at_risk: bool, demo: bool) -> dict:
        rng = self.rng
        if demo:  # long lead time and one earlier miss
            return {
                "age": rng.randint(28, 45),
                "lead_time_days": 45,
                "prior_appointments": 0 if is_new else 2,
                "prior_no_show_rate": 0.0 if is_new else 0.5,
            }
        if at_risk and is_new:  # a first visit booked a long time ago
            return {
                "age": rng.randint(22, 40),
                "lead_time_days": rng.randint(48, 60),
                "prior_appointments": 0,
                "prior_no_show_rate": 0.0,
            }
        if at_risk:
            return {
                "age": rng.randint(20, 45),
                "lead_time_days": rng.randint(30, 60),
                "prior_appointments": rng.randint(2, 8),
                "prior_no_show_rate": round(rng.uniform(0.4, 0.8), 2),
            }
        return {
            "age": rng.randint(35, 80),
            "lead_time_days": rng.randint(0, 9),
            "prior_appointments": 0 if is_new else rng.randint(1, 6),
            "prior_no_show_rate": 0.0 if is_new else round(rng.uniform(0.0, 0.1), 2),
        }

    # --- the following days --------------------------------------------------

    def build_following_days(self) -> None:
        day = self.clinic_date
        for index in range(FOLLOWING_DAYS):
            day = next_clinic_day(day, self.config)
            for resource, slot_type, starts in DAY_TEMPLATE:
                for start in starts:
                    guaranteed = index == 0 and (resource, slot_type, start) in GUARANTEED_NEXT_DAY
                    if guaranteed or self.rng.random() < OPEN_SHARE_ON_FOLLOWING_DAYS:
                        self._slot(day, resource, slot_type, start)

    # --- the visit a follow-up follows ---------------------------------------

    def build_earlier_visits(self, rng: random.Random) -> None:
        """Give every follow-up the day of the visit it follows.

        The clinic allows a video visit only within some days of that visit. A
        follow-up the seed made likely to be missed follows a recent visit, so the
        simulated patient who asks for video is one the clinic can say yes to. Of
        the others about half follow an older visit, and the first always does.
        """
        window = self.config.video_follow_up_days
        others = 0
        for appointment in self.data.appointments:
            if appointment.type is not FU:
                continue
            older = False
            if appointment.reserved_for_demo:
                days_ago = max(window - DEMO_VIDEO_DAYS_LEFT, 0)
            elif appointment.id in self._likely_missed:
                days_ago = rng.randint(min(2, window), window)
            else:
                older = others == 0 or rng.random() < 0.5
                others += 1
                days_ago = (
                    rng.randint(window + 1, window + 46)
                    if older
                    else rng.randint(min(2, window), window)
                )
            appointment.follows_visit_on = self._open_day(days_ago, nearer=not older)

    def _open_day(self, days_ago: int, *, nearer: bool) -> date:
        """That many days before the clinic day, or the next day the clinic was open.

        A recent visit moves nearer to the clinic day and an older one further back,
        so neither changes sides of the clinic's days for video.
        """
        day = self.clinic_date - timedelta(days=days_ago)
        while day.weekday() not in self.config.clinic_weekdays:
            day += timedelta(days=1 if nearer else -1)
        return day

    # --- the breathing test that goes with a new patient's visit ----------------

    def build_paired_tests(self, rng: random.Random) -> None:
        """A second test room, with a slot kept straight after each new-patient consult.

        A consult a new patient has booked gets its test there. The slot after an open
        consult stays free and kept, for whoever takes that consult. A consult too
        late in the day to leave room for a test has no slot: that is the one the
        clinic warns about.
        """
        self.rng = rng  # the ids made below come from this pass's own random source
        visits = {a.slot_id: a for a in self.data.appointments if booking.needs_a_test(a)}
        taken: set[datetime] = set()
        for consult in [slot for slot in self.data.slots if slot.type is NC]:
            if consult.start.time() > self.policy.late_cutoff() or consult.end in taken:
                continue  # no room after it, or the one room is in use at that time
            taken.add(consult.end)
            test_slot = self._slot(
                consult.start.date(), TEST_ROOM, SP, f"{consult.end:%H:%M}", follows=consult
            )
            visit = visits.get(consult.id)
            if visit is not None:
                self.data.appointments.append(
                    booking.book_paired_test(
                        visit, consult, test_slot, self._id("apt"), self.booked_at, SEED_HOLD
                    )
                )

    # --- the waitlist --------------------------------------------------------

    def build_waitlist(self) -> None:
        last_day = self.clinic_date + timedelta(days=FOLLOWING_DAYS + 2)
        all_day = AvailabilityWindow(self.clinic_date, last_day, time(8, 0), time(16, 0))
        mornings = AvailabilityWindow(self.clinic_date, last_day, time(8, 0), time(12, 0))
        groups: list[tuple[int, frozenset[SlotType], bool]] = [
            (6, frozenset({SC, NC}), True),  # screening referrals: new patients
            (1, frozenset({NC}), False),  # a returning patient who needs a long consult
            (5, frozenset({SP}), False),  # existing patients wanting an earlier breathing test
            (3, frozenset({FU}), False),  # existing patients wanting an earlier follow-up
        ]
        for count, types, is_new in groups:
            for position in range(count):
                patient = self._patient(age=self.rng.randint(40, 75))
                first_in_group = position == 0
                self.data.waitlist.append(
                    WaitlistEntry(
                        id=self._id("wle"),
                        patient_id=patient.id,
                        eligible_types=types,
                        # The first of each group is free all day and most urgent, so the
                        # reserved demo slots can always be refilled.
                        windows=(
                            all_day if first_in_group or self.rng.random() < 0.6 else mornings,
                        ),
                        priority=1 if first_in_group else self.rng.randint(2, 5),
                        added_at=self.booked_at - timedelta(days=self.rng.randint(1, 30)),
                        is_new_patient=is_new,
                    )
                )

    # --- helpers -------------------------------------------------------------

    def _slot(
        self,
        day: date,
        resource: str,
        slot_type: SlotType,
        start: str,
        *,
        follows: Slot | None = None,
    ) -> Slot:
        hour, minute = (int(part) for part in start.split(":"))
        slot = Slot(
            id=self._id("slt"),
            start=datetime.combine(day, time(hour, minute), tzinfo=CLINIC_TZ),
            type=slot_type,
            minutes=self.config.slot_rules[slot_type].minutes,
            resource=resource,
            follows_slot_id=follows.id if follows else None,
        )
        self.data.slots.append(slot)
        return slot

    def _patient(self, *, age: int, first_name: str | None = None) -> PatientRecord:
        rng = self.rng
        record = PatientRecord(
            id=self._id("pat"),
            first_name=first_name or rng.choice(FIRST_NAMES),
            surname=f"{rng.choice(SURNAMES)}-CNRY{self._canary(4)}",
            date_of_birth=self._date_of_birth(age),
            phone=f"+971-5CNRY{self._canary(6, digits=True)}",
            preferred_language="ar" if rng.random() < 0.3 else "en",
            condition_tags=tuple(f"COND-CNRY{self._canary(4)}" for _ in range(rng.randint(0, 2))),
        )
        self.data.patients.append(record)
        return record

    def _date_of_birth(self, age: int) -> date:
        while True:
            candidate = self.clinic_date - timedelta(days=age * 365 + self.rng.randint(1, 364))
            if candidate not in self._used_dobs:
                self._used_dobs.add(candidate)
                return candidate

    def _canary(self, length: int, *, digits: bool = False) -> str:
        alphabet = "0123456789" if digits else "0123456789abcdef"
        while True:
            value = "".join(self.rng.choice(alphabet) for _ in range(length))
            if value not in self._used_canaries:
                self._used_canaries.add(value)
                return value

    def _id(self, prefix: str) -> str:
        return f"{prefix}_{self.rng.getrandbits(48):012x}"
