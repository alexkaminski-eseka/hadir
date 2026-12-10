"""Where a clinic's transcript is kept."""

from __future__ import annotations

from hadir.engagement.domain.transcript import Transcript
from hadir.engagement.infrastructure.transcript import StoredTranscript
from hadir.shared.clock import Clock
from hadir.shared.store import ClinicFile


def transcript_for(clock: Clock, store: ClinicFile | None = None) -> Transcript:
    """The transcript of a clinic: in the clinic's file if it has one, otherwise in memory."""
    return StoredTranscript(clock, store) if store is not None else Transcript(clock)
