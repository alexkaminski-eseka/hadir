"""A small in-memory repository used by tests, evals and the first build.

Aggregates are stored by reference: a use case loads one, changes it and the
change is visible to the next load. The SQLite repositories that come later
keep the same interface.
"""

from __future__ import annotations

from collections.abc import Callable

from hadir.shared.errors import NotFound


class InMemoryRepository[T]:
    def __init__(self, name: str) -> None:
        self._name = name
        self._items: dict[str, T] = {}

    def add(self, item: T) -> T:
        self._items[item.id] = item  # type: ignore[attr-defined]
        return item

    def get(self, item_id: str) -> T:
        try:
            return self._items[item_id]
        except KeyError:
            raise NotFound(f"{self._name} not found") from None

    def all(self) -> list[T]:
        return list(self._items.values())

    def where(self, predicate: Callable[[T], bool]) -> list[T]:
        return [item for item in self._items.values() if predicate(item)]
