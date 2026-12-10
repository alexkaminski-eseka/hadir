"""What was said in each conversation, kept in the clinic's file.

The same transcript as the one in memory, with a table behind it: a message is
written when it is added, and read back when the file is opened again.
"""

from __future__ import annotations

from datetime import datetime

from hadir.engagement.domain.transcript import Message, Role, Transcript
from hadir.shared.clock import Clock
from hadir.shared.store import ClinicFile


class StoredTranscript(Transcript):
    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS messages (
        seq INTEGER PRIMARY KEY,
        conversation_id TEXT NOT NULL,
        role TEXT NOT NULL,
        text TEXT NOT NULL,
        at TEXT NOT NULL
    );
    """

    def __init__(self, clock: Clock, file: ClinicFile) -> None:
        super().__init__(clock)
        self._file = file
        database = file.connection
        database.executescript(self._SCHEMA)
        database.commit()
        rows = database.execute(
            "SELECT seq, conversation_id, role, text, at FROM messages ORDER BY seq"
        ).fetchall()
        self._messages = [
            Message(
                seq=row[0],
                conversation_id=row[1],
                role=Role(row[2]),
                text=row[3],
                at=datetime.fromisoformat(row[4]),
            )
            for row in rows
        ]

    def append(self, conversation_id: str, role: Role, text: str) -> Message:
        message = super().append(conversation_id, role, text)
        if self._file.is_open:  # a clinic that has been replaced goes on in memory
            with self._file.connection as database:
                database.execute(
                    "INSERT INTO messages (seq, conversation_id, role, text, at)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (
                        message.seq,
                        message.conversation_id,
                        message.role.value,
                        message.text,
                        message.at.isoformat(),
                    ),
                )
        return message
