"""Aggregates as plain JSON values, and back.

A stored aggregate is one JSON document. ``to_plain`` turns a dataclass into
plain values. ``from_plain`` builds it again by reading the types its fields
declare.

Reading cannot run code from a file. It builds only the class it was asked for,
field by field, and a document cannot name a class. A field of a type this module
does not know is an error in both directions, so a new kind of field cannot be
stored wrongly without a test failing.
"""

from __future__ import annotations

import dataclasses
import json
import types
from datetime import date, datetime, time
from enum import Enum
from functools import cache
from typing import Any, Union, get_args, get_origin, get_type_hints

_SIMPLE = (bool, int, float, str)


def to_plain(value: Any) -> Any:
    """The value as JSON can hold it. A set is written in a fixed order."""
    if isinstance(value, Enum):
        return value.value
    if value is None or isinstance(value, _SIMPLE):
        return value
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {name: to_plain(getattr(value, name)) for name in _names(type(value))}
    if isinstance(value, (set, frozenset)):
        return sorted((to_plain(item) for item in value), key=_as_text)
    if isinstance(value, (list, tuple)):
        return [to_plain(item) for item in value]
    raise TypeError(f"a {type(value).__name__} cannot be stored")


def from_plain(kind: Any, plain: Any) -> Any:
    """Build a value of the declared type ``kind`` from plain JSON values."""
    origin = get_origin(kind)
    if origin in (Union, types.UnionType):
        options = [option for option in get_args(kind) if option is not type(None)]
        if plain is None and len(options) < len(get_args(kind)):
            return None
        if len(options) == 1:
            return from_plain(options[0], plain)
    elif origin in (set, frozenset, list):
        (item,) = get_args(kind)
        return origin(from_plain(item, each) for each in _listed(kind, plain))
    elif origin is tuple:
        items = get_args(kind)
        if len(items) == 2 and items[1] is Ellipsis:
            return tuple(from_plain(items[0], each) for each in _listed(kind, plain))
        return tuple(
            from_plain(item, each) for item, each in zip(items, _listed(kind, plain), strict=True)
        )
    elif isinstance(kind, type):
        if dataclasses.is_dataclass(kind):
            return _built(kind, plain)
        if issubclass(kind, Enum):
            return kind(plain)
        if kind in (datetime, date, time):
            return kind.fromisoformat(_checked(str, plain))
        if kind in _SIMPLE:
            return _checked(kind, plain)
    raise TypeError(f"a field of type {kind!r} cannot be read from storage")


def _built(kind: type, plain: Any) -> Any:
    if not isinstance(plain, dict):
        raise ValueError(f"a stored {kind.__name__} has to be an object")
    hints = _hints(kind)
    unknown = sorted(set(plain) - set(hints))
    if unknown:
        raise ValueError(f"a stored {kind.__name__} has a field the class does not: {unknown[0]}")
    # A field added since the document was written takes its default.
    return kind(**{name: from_plain(hints[name], value) for name, value in plain.items()})


def _checked(kind: type, plain: Any) -> Any:
    if kind is float and isinstance(plain, int) and not isinstance(plain, bool):
        return float(plain)
    if type(plain) is not kind:
        raise ValueError(f"expected a stored {kind.__name__}, found a {type(plain).__name__}")
    return plain


def _listed(kind: Any, plain: Any) -> list[Any]:
    if not isinstance(plain, list):
        raise ValueError(f"a stored {kind!r} has to be a list")
    return plain


def _as_text(plain: Any) -> str:
    return json.dumps(plain, sort_keys=True)


@cache
def _names(kind: type) -> tuple[str, ...]:
    return tuple(field.name for field in dataclasses.fields(kind))


@cache
def _hints(kind: type) -> dict[str, Any]:
    hints = get_type_hints(kind)
    return {name: hints[name] for name in _names(kind)}
