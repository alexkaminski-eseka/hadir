"""The patient directory.

Data minimisation is built into the interface. The directory can *check* a date
of birth but has no method that returns one, so no other part of the system,
and no LLM, can ever read it. Full names and phone numbers are available only
through methods meant for the coordinator's screen.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date
from typing import Protocol

from hadir.shared.errors import NotFound


@dataclass(frozen=True)
class PatientRecord:
    id: str
    first_name: str
    surname: str
    date_of_birth: date
    phone: str
    preferred_language: str = "en"
    condition_tags: tuple[str, ...] = ()


class PatientDirectory(Protocol):
    def first_name(self, patient_id: str) -> str: ...

    def preferred_language(self, patient_id: str) -> str: ...

    def verify_date_of_birth(self, patient_id: str, candidate: date) -> bool: ...

    def display_name(self, patient_id: str) -> str:
        """Full name, for the coordinator's screen only."""
        ...

    def phone_for_escalation(self, patient_id: str) -> str:
        """Phone number, for an escalation card only."""
        ...

    def surnames_except(self, patient_id: str) -> list[str]:
        """Other patients' surnames, for the outbound guard only. Never sent to a model."""
        ...


class InMemoryPatientDirectory:
    def __init__(self, records: Iterable[PatientRecord] = ()) -> None:
        self._records = {record.id: record for record in records}

    def add(self, record: PatientRecord) -> None:
        self._records[record.id] = record

    def first_name(self, patient_id: str) -> str:
        return self._record(patient_id).first_name

    def preferred_language(self, patient_id: str) -> str:
        return self._record(patient_id).preferred_language

    def verify_date_of_birth(self, patient_id: str, candidate: date) -> bool:
        return self._record(patient_id).date_of_birth == candidate

    def display_name(self, patient_id: str) -> str:
        record = self._record(patient_id)
        return f"{record.first_name} {record.surname}"

    def phone_for_escalation(self, patient_id: str) -> str:
        return self._record(patient_id).phone

    def surnames_except(self, patient_id: str) -> list[str]:
        return [record.surname for record in self._records.values() if record.id != patient_id]

    def assign_demo_identity(self, patient_id: str, first_name: str, date_of_birth: date) -> None:
        """Give a reserved demo patient the name and synthetic birthday of a live participant."""
        self._records[patient_id] = replace(
            self._record(patient_id), first_name=first_name, date_of_birth=date_of_birth
        )

    def restore_first_name(self, patient_id: str, first_name: str) -> None:
        """Give a reserved demo patient the first name a live participant chose, in a
        clinic that was opened again from its file."""
        self._records[patient_id] = replace(self._record(patient_id), first_name=first_name)

    def _record(self, patient_id: str) -> PatientRecord:
        try:
            return self._records[patient_id]
        except KeyError:
            raise NotFound("patient not found") from None
