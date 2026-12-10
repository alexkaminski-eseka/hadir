"""Removing a date of birth that a patient types into chat.

The identity check uses a form so that the date of birth never reaches the LLM.
A patient may still type it into the chat. This removes anything that looks like
a full date with a birth-like year before the message is stored or shown to the
agent. Appointment dates ("can you do 12/12?") are left alone.

Dates written with Arabic month names are not covered yet.
"""

from __future__ import annotations

import re

REPLACEMENT = "[date removed]"

_YEAR = r"(?:19\d{2}|20[01]\d)"  # 1900 to 2019: a birth year, not an appointment year
_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?"
    r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_DIGITS = str.maketrans(
    {
        **{chr(0x0660 + n): str(n) for n in range(10)},  # Arabic-Indic digits
        **{chr(0x06F0 + n): str(n) for n in range(10)},  # Eastern Arabic-Indic digits
    }
)
_BIRTH_DATE = re.compile(
    "|".join(
        [
            rf"\b\d{{1,2}}[/.\-]\d{{1,2}}[/.\-]{_YEAR}\b",  # 12/03/1986
            rf"\b{_YEAR}[/.\-]\d{{1,2}}[/.\-]\d{{1,2}}\b",  # 1986-03-12
            rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}\.?,?\s+{_YEAR}\b",  # 12 March 1986
            rf"\b{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+{_YEAR}\b",  # March 12, 1986
            rf"\b{_YEAR}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\b",  # 19860312
        ]
    ),
    re.IGNORECASE,
)


def redact_birth_dates(text: str) -> tuple[str, bool]:
    """Return the text with birth-like dates removed, and whether anything was removed."""
    cleaned, count = _BIRTH_DATE.subn(REPLACEMENT, text.translate(_DIGITS))
    return (cleaned, True) if count else (text, False)
