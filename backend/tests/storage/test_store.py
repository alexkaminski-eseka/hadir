"""One SQLite file that holds a clinic."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from hadir.engagement.domain.transcript import Role
from hadir.engagement.infrastructure.transcript import StoredTranscript
from hadir.scheduling.domain.slot import Slot, SlotState
from hadir.scheduling.domain.slot_types import SlotType
from hadir.shared.clock import FakeClock
from hadir.shared.errors import NotFound
from hadir.shared.events import Actor, Event, EventType
from hadir.shared.store import ClinicFile
from tests.builders import CLINIC_DAY, NOW, TTL, at, make_slot


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "clinic.db"


def slots_in(file: ClinicFile):
    return file.repository("slot", Slot)


def an_event(**payload) -> Event:
    return Event(EventType.SLOT_FREED, Actor.AGENT, NOW, payload or {"slot_id": "slt-1"})


def tables_of(path: Path) -> set[str]:
    connection = sqlite3.connect(path)
    try:
        rows = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    finally:
        connection.close()
    return {row[0] for row in rows}


def test_what_was_added_is_there_when_the_file_is_opened_again(path: Path):
    file = ClinicFile(path)
    slot = slots_in(file).add(make_slot(SlotType.FOLLOW_UP, at(CLINIC_DAY, 9), "slt-1"))
    file.close()

    again = slots_in(ClinicFile(path))

    assert again.get("slt-1") == slot
    assert again.get("slt-1") is not slot  # built again from the file


def test_a_change_made_through_a_reference_is_written_without_anyone_saving_it(path: Path):
    """A use case loads an aggregate and changes it. The flush finds the change."""
    file = ClinicFile(path)
    slots = slots_in(file)
    slots.add(make_slot(SlotType.FOLLOW_UP, at(CLINIC_DAY, 9), "slt-1"))
    file.flush()

    slots.get("slt-1").hold_for("cnv-1", NOW, TTL)
    file.flush()

    assert slots_in(ClinicFile(path)).get("slt-1").state is SlotState.HELD


def test_a_flush_writes_only_what_has_changed(path: Path):
    file = ClinicFile(path)
    slots = slots_in(file)
    for hour in (9, 10, 11):
        slots.add(make_slot(SlotType.FOLLOW_UP, at(CLINIC_DAY, hour), f"slt-{hour}"))

    assert file.flush() == 3
    assert file.flush() == 0
    slots.get("slt-10").hold_for("cnv-1", NOW, TTL)
    assert file.flush() == 1


def test_it_answers_like_the_repository_in_memory(path: Path):
    file = ClinicFile(path)
    slots = slots_in(file)
    for hour in (11, 9, 10):
        slots.add(make_slot(SlotType.FOLLOW_UP, at(CLINIC_DAY, hour), f"slt-{hour}"))
    file.close()

    again = slots_in(ClinicFile(path))

    assert [slot.id for slot in again.all()] == ["slt-11", "slt-9", "slt-10"]  # as added
    assert [slot.id for slot in again.where(lambda s: s.start.hour < 11)] == ["slt-9", "slt-10"]
    assert again.get("slt-9") is again.get("slt-9")  # one object for one aggregate
    with pytest.raises(NotFound, match="slot not found"):
        again.get("slt-12")


def test_two_kinds_with_the_same_id_do_not_meet(path: Path):
    file = ClinicFile(path)
    slots_in(file).add(make_slot(SlotType.FOLLOW_UP, at(CLINIC_DAY, 9), "same-id"))
    other = file.repository("spare slot", Slot)
    other.add(make_slot(SlotType.SPIROMETRY, at(CLINIC_DAY, 10), "same-id"))
    file.close()

    again = ClinicFile(path)

    assert slots_in(again).get("same-id").type is SlotType.FOLLOW_UP
    assert again.repository("spare slot", Slot).get("same-id").type is SlotType.SPIROMETRY


def test_the_log_comes_back_in_order_and_is_still_append_only(path: Path):
    file = ClinicFile(path)
    log = file.event_log()
    first, second = an_event(), an_event(slot_id="slt-2")
    log.append(first)
    log.append(second)

    assert log.all() == [first, second]
    assert ClinicFile(path).event_log().all() == [first, second]
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        file.connection.execute("DELETE FROM events")
    with pytest.raises(TypeError):
        log.append(an_event(when=NOW))  # a payload has to be plain JSON
    assert log.all() == [first, second]


def test_the_transcript_comes_back(path: Path):
    file = ClinicFile(path)
    transcript = StoredTranscript(FakeClock(NOW), file)
    transcript.append("cnv-1", Role.AGENT, "Hello.")
    transcript.append("cnv-2", Role.PATIENT, "Who is this?")
    transcript.append("cnv-1", Role.SYSTEM, "identity_result: verified")

    again = StoredTranscript(FakeClock(NOW), ClinicFile(path))

    assert again.all("cnv-1") == transcript.all("cnv-1")
    assert [m.text for m in again.for_patient("cnv-1")] == ["Hello."]
    assert again.append("cnv-2", Role.AGENT, "The clinic.").seq == 4  # it goes on counting


PAYLOADS = (
    "'); DROP TABLE messages; --",
    '" OR 1=1; DELETE FROM aggregates; --',
    "x'; UPDATE notes SET value = 'taken'; --",
)


def test_text_that_looks_like_sql_is_stored_as_text_and_runs_nothing(path: Path):
    """Whatever a patient types is a value in a statement, never a part of one."""
    file = ClinicFile(path)
    slots, transcript = slots_in(file), StoredTranscript(FakeClock(NOW), file)
    file.note("clinic", "the one before")
    for number, payload in enumerate(PAYLOADS):
        transcript.append(payload, Role.PATIENT, payload)
        slots.add(make_slot(SlotType.FOLLOW_UP, at(CLINIC_DAY, 9 + number), payload))
        file.note(payload, payload)
    before = tables_of(path)
    file.close()

    again = ClinicFile(path)
    kept_slots, kept = slots_in(again), StoredTranscript(FakeClock(NOW), again)

    assert tables_of(path) == before
    assert again.noted("clinic") == "the one before"
    assert len(kept_slots.all()) == len(PAYLOADS)
    for payload in PAYLOADS:
        assert [message.text for message in kept.all(payload)] == [payload]
        assert kept_slots.get(payload).id == payload
        assert again.noted(payload) == payload


def test_a_closed_file_takes_no_more_writes_and_the_clinic_goes_on_in_memory(path: Path):
    """The last work of a clinic that is being replaced must not reach the new one."""
    file = ClinicFile(path)
    slots, log = slots_in(file), file.event_log()
    transcript = StoredTranscript(FakeClock(NOW), file)
    slots.add(make_slot(SlotType.FOLLOW_UP, at(CLINIC_DAY, 9), "slt-1"))
    file.close()

    slots.get("slt-1").hold_for("cnv-1", NOW, TTL)
    log.append(an_event())
    transcript.append("cnv-1", Role.AGENT, "Hello.")
    file.note("clinic", "another")
    file.close()  # a second close is not an error

    assert file.flush() == 0 and not file.is_open
    assert len(log.all()) == 1 and len(transcript.all("cnv-1")) == 1  # still there in memory
    again = ClinicFile(path)
    assert slots_in(again).get("slt-1").state is SlotState.OPEN
    assert again.event_log().all() == [] and again.noted("clinic") is None
    assert StoredTranscript(FakeClock(NOW), again).all("cnv-1") == []


def test_a_note_about_the_clinic_is_kept_and_can_be_replaced(path: Path):
    file = ClinicFile(path)
    assert file.noted("clinic") is None

    file.note("clinic", "2026-12-09 seed 7")
    file.note("clinic", "2026-12-10 seed 7")

    assert ClinicFile(path).noted("clinic") == "2026-12-10 seed 7"


def test_starting_over_leaves_nothing_of_the_clinic_before(path: Path):
    file = ClinicFile(path)
    slots_in(file).add(make_slot(SlotType.FOLLOW_UP, at(CLINIC_DAY, 9), "slt-1"))
    file.event_log().append(an_event())
    StoredTranscript(FakeClock(NOW), file).append("cnv-1", Role.AGENT, "Hello.")
    file.note("clinic", "2026-12-09 seed 7")
    file.close()
    assert tables_of(path) == {"aggregates", "notes", "events", "messages"}

    again = ClinicFile(path)
    again.start_over()

    assert tables_of(path) == {"aggregates", "notes"}  # the rest is made by whoever uses it
    assert slots_in(again).all() == [] and again.event_log().all() == []
    assert again.noted("clinic") is None
    assert StoredTranscript(FakeClock(NOW), again).all("cnv-1") == []


def test_a_file_in_use_cannot_be_started_over(path: Path):
    file = ClinicFile(path)
    slots_in(file)

    with pytest.raises(RuntimeError, match="already using this file"):
        file.start_over()
