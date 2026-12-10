"""Every clinic file a test opens is closed when the test ends."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from hadir.shared.store import ClinicFile


@pytest.fixture(autouse=True)
def every_file_is_closed(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    opened: list[ClinicFile] = []
    open_file = ClinicFile.__init__

    def and_remember(self: ClinicFile, path: str | Path) -> None:
        open_file(self, path)
        opened.append(self)

    monkeypatch.setattr(ClinicFile, "__init__", and_remember)
    yield
    for file in opened:
        file.close()
