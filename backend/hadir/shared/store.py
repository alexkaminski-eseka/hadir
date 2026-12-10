"""A clinic kept in one SQLite file.

The in-memory repository hands an aggregate out by reference: a use case loads
one and changes it, and the next load sees the change. Nothing calls "save". The
stored repository keeps that promise. It is the same map in memory with a table
behind it. ``flush`` writes every aggregate whose stored form has changed, and
the event bus asks for a flush after every event. So the file is never more than
one use case behind, and a clinic opened from the file starts where the last one
stopped.

Each aggregate is one JSON document (see ``codec``), so there is one table for
all of them. Moving to another database is a change to this file.

A file that has been closed takes no more writes. The clinic it held goes on in
memory, which is all that the last work of a clinic that is being replaced needs.

The file is not encrypted. It holds what the clinic in memory holds.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from hadir.shared.codec import from_plain, to_plain
from hadir.shared.events import Event, SqliteEventLog
from hadir.shared.repository import InMemoryRepository


class ClinicFile:
    """One SQLite file, and everything a clinic keeps in it."""

    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS aggregates (
        kind TEXT NOT NULL,
        id TEXT NOT NULL,
        body TEXT NOT NULL,
        PRIMARY KEY (kind, id)
    );
    CREATE TABLE IF NOT EXISTS notes (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    );
    """
    # Every table a clinic keeps, whoever creates it. A test fails if one is missing.
    _START_OVER = """
    DROP TABLE IF EXISTS aggregates;
    DROP TABLE IF EXISTS notes;
    DROP TABLE IF EXISTS events;
    DROP TABLE IF EXISTS messages;
    """

    def __init__(self, path: str | Path) -> None:
        # One thread at a time uses the clinic: the event loop's. It need not be the
        # thread that opened the file.
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(self._SCHEMA)
        self._db.commit()
        self._open = True
        self._repositories: list[SqliteRepository] = []

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def connection(self) -> sqlite3.Connection:
        return self._db

    def repository[T](self, name: str, kind: type[T]) -> SqliteRepository[T]:
        repository = SqliteRepository(name, kind, self)
        self._repositories.append(repository)
        return repository

    def event_log(self) -> StoredEventLog:
        return StoredEventLog(self)

    def flush(self) -> int:
        """Write every aggregate that has changed. Returns how many were written."""
        if not self._open:
            return 0
        changed = [(repository, repository.changed()) for repository in self._repositories]
        rows = [
            (repository.kind, item_id, body)
            for repository, bodies in changed
            for item_id, body in bodies.items()
        ]
        if rows:
            with self._db:  # one transaction: all of it or none
                self._db.executemany(
                    "INSERT INTO aggregates (kind, id, body) VALUES (?, ?, ?)"
                    " ON CONFLICT (kind, id) DO UPDATE SET body = excluded.body",
                    rows,
                )
            for repository, bodies in changed:
                repository.written(bodies)
        return len(rows)

    def note(self, key: str, value: str) -> None:
        """Keep one fact about the clinic itself, such as which day it is for."""
        if not self._open:
            return
        with self._db:
            self._db.execute(
                "INSERT INTO notes (key, value) VALUES (?, ?)"
                " ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def noted(self, key: str) -> str | None:
        row = self._db.execute("SELECT value FROM notes WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def start_over(self) -> None:
        """Empty the file for a new clinic. Call it before anything is built on the file."""
        if self._repositories:
            raise RuntimeError("a clinic is already using this file")
        self._db.executescript(self._START_OVER)
        self._db.executescript(self._SCHEMA)
        self._db.commit()

    def close(self) -> None:
        """Write what has changed and let go of the file. Later writes are dropped."""
        if not self._open:
            return
        self.flush()
        self._open = False
        self._db.close()


class SqliteRepository[T](InMemoryRepository[T]):
    """Aggregates of one kind: held in memory, and written to the file by a flush."""

    def __init__(self, name: str, kind: type[T], file: ClinicFile) -> None:
        super().__init__(name)
        self.kind = name
        self._stored: dict[str, str] = {}
        rows = file.connection.execute(
            "SELECT id, body FROM aggregates WHERE kind = ? ORDER BY rowid", (name,)
        )
        for item_id, body in rows.fetchall():
            self._items[item_id] = from_plain(kind, json.loads(body))
            self._stored[item_id] = body

    def changed(self) -> dict[str, str]:
        """The stored form of every aggregate that differs from what the file holds."""
        bodies = {item_id: json.dumps(to_plain(item)) for item_id, item in self._items.items()}
        return {
            item_id: body for item_id, body in bodies.items() if self._stored.get(item_id) != body
        }

    def written(self, bodies: dict[str, str]) -> None:
        self._stored.update(bodies)


class StoredEventLog:
    """The event log of a stored clinic.

    It is read from memory and written through to the file's append-only table, so
    a console that asks for the log every second does not read the file each time.
    """

    def __init__(self, file: ClinicFile) -> None:
        self._file = file
        self._table = SqliteEventLog(file.connection)
        self._events = self._table.all()

    def append(self, event: Event) -> None:
        if self._file.is_open:
            self._table.append(event)
        else:
            json.dumps(event.payload)  # the same promise as the other logs: plain JSON
        self._events.append(event)

    def all(self) -> list[Event]:
        return list(self._events)
