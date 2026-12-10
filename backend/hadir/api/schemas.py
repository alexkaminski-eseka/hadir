"""Request bodies. These, with the routes in ``app.py``, are the API contract."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel


class LoginIn(BaseModel):
    key: str


class MessageIn(BaseModel):
    text: str


class IdentityIn(BaseModel):
    date_of_birth: date


class AcknowledgeIn(BaseModel):
    choice: Literal["book_anyway", "show_earlier"]


class ResolveIn(BaseModel):
    decision: Literal["APPROVED", "EDITED", "RESOLVED"]
    note: str = ""
    resume_conversation: bool = False


class NoteIn(BaseModel):
    note: str = ""


class JoinIn(BaseModel):
    code: str
    first_name: str = ""


class PatientsIn(BaseModel):
    choice: Literal["scripted", "model"]
