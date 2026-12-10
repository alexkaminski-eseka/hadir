"""Plain punctuation for what the agent writes to a patient.

A model reaches for long dashes, bold type and bullet lists. A person at the
clinic's front desk who texts a patient uses none of them. This takes them out
of a message and leaves every letter, digit and line break where it was.

It is code, not a request to the model. The turn pipeline applies it to every
reply of the agent before the outbound guard reads it, so the text that is
judged, stored and sent is the same one. The clinic's own texts do not pass
through it.

What it does, line by line:

* A long dash between words becomes a comma and one space. So does " - " or
  "--" used the same way.
* A dash between two times or two numbers is a range and becomes " to ". So is
  a short dash between two days or two months: "Monday to Friday" is five
  days, and "Monday, Friday" would be two.
* A hyphen inside a word stays. So do a minus sign, a date and a telephone number.
* The marks of bold and italic type, a heading mark and a bullet mark go, and
  the words stay. A number at the start of a line stays.
* A no-break space or a thin space becomes an ordinary space.

Square brackets are left alone. This is the only module that names the long
dashes: no other text in the code may hold one.
"""

from __future__ import annotations

import re

EM_DASH, EN_DASH, HORIZONTAL_BAR, FIGURE_DASH = "\u2014", "\u2013", "\u2015", "\u2012"
LONG_DASHES = EM_DASH + EN_DASH + HORIZONTAL_BAR + FIGURE_DASH

# No-break space, narrow no-break space and thin space.
_ODD_SPACES = str.maketrans({"\u00a0": " ", "\u202f": " ", "\u2009": " "})
_LINE_BREAK = re.compile(r"(\r\n|\r|\n)")
_SPACES = re.compile(r"[ \t]{2,}")

_HEADING = re.compile(r"^[ \t]*#{1,6}[ \t]+")
_BULLET_MARK = "\u2022"
_BULLET = re.compile(rf"^[ \t]*[-*{_BULLET_MARK}{LONG_DASHES}][ \t]+")
# Two asterisks in a row are never punctuation. One may be: "2 * 3", or a footnote.
_MANY_ASTERISKS = re.compile(r"\*{2,}")
_MANY_UNDERSCORES = re.compile(r"(?<!\w)_{2,}|_{2,}(?!\w)")  # not the ones inside a word
_ITALIC = re.compile(r"(?<![\w*])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![\w*])")
_ITALIC_UNDERSCORE = re.compile(r"(?<!\w)_(?=[^\s_])(.+?)(?<=[^\s_])_(?!\w)")

_AM_PM = r"[ap]\.?m\.?"
_TIME = rf"\d{{1,3}}(?::\d{{2}})?(?:{_AM_PM})?"
# "10:30-11:00" or "9-10", standing alone. A date or a telephone number has more
# parts or longer ones, and a word such as "15-minute" has letters: those stay.
_HYPHEN_RANGE = re.compile(
    rf"(?<![^\s(\[])({_TIME})-({_TIME})(?![^\s)\].,;:!?])", re.IGNORECASE
)

_LONE_HYPHEN = r"(?<![^ \t])-(?![^ \t])"  # " - ": a hyphen with a space on both sides
_DASH = rf"(?:[{LONG_DASHES}]|-{{2,}}|{_LONE_HYPHEN})"
_DASHES = re.compile(rf"[ \t]?({_DASH}(?:[ \t]*{_DASH})*)[ \t]*")

_ENDS_WITH_A_NUMBER = re.compile(
    rf"(?<![\w:])(\d{{1,2}}:\d{{2}}|\d+)(?:[ ]?{_AM_PM})?$", re.IGNORECASE
)
_STARTS_WITH_A_NUMBER = re.compile(r"(\d{1,2}:\d{2}|\d+)")
_NAME = (
    "(?:monday|mon|tuesday|tues|tue|wednesday|wed|thursday|thurs|thur|thu|friday|fri"
    "|saturday|sat|sunday|sun|january|jan|february|feb|march|mar|april|apr|may|june|jun"
    "|july|jul|august|aug|september|sept|sep|october|oct|november|nov|december|dec)"
)
_ENDS_WITH_A_DAY_OR_MONTH = re.compile(rf"\b{_NAME}\.?$", re.IGNORECASE)
_STARTS_WITH_A_DAY_OR_MONTH = re.compile(rf"{_NAME}\b", re.IGNORECASE)

# Marks that already separate. The last four are an ellipsis and the Arabic comma,
# semicolon and question mark.
_PAUSES = ",;:.!?\u2026\u060c\u061b\u061f"
_OPENING, _CLOSING = "([{", ")]}"


def plain_text(text: str) -> str:
    """The same message in plain punctuation. Doing it twice changes nothing more."""
    text = text.translate(_ODD_SPACES)
    # One pass can uncover a mark for the next: a bullet in front of bold type. Each
    # pass that changes anything takes a mark or a space away, so this ends.
    for _ in range(len(text) + 2):
        parts = _LINE_BREAK.split(text)
        again = "".join(
            part if index % 2 else _one_line(part) for index, part in enumerate(parts)
        )
        if again == text:
            break
        text = again
    return text


def _one_line(line: str) -> str:
    line = _SPACES.sub(" ", line)
    line = _HEADING.sub("", line)
    line = _BULLET.sub("", line)
    line = _MANY_ASTERISKS.sub("", line)
    line = _MANY_UNDERSCORES.sub("", line)
    line = _ITALIC.sub(r"\1", line)
    line = _ITALIC_UNDERSCORE.sub(r"\1", line)
    line = _HYPHEN_RANGE.sub(r"\1 to \2", line)
    line = _DASHES.sub(_in_words, line)
    return _SPACES.sub(" ", line).strip(" \t")


def _in_words(found: re.Match[str]) -> str:
    """What takes the place of a dash, given the words on each side of it."""
    line = found.string
    before, after = line[: found.start()], line[found.end() :]
    if not before or not after:
        return ""  # words on one side only: there is nothing to separate
    if _is_a_range(before, found, after):
        return " to "
    if after[0] in _PAUSES + _CLOSING or before[-1] in _OPENING:
        return ""  # "then (dash)." keeps its full stop and gets no comma
    if before[-1] in _PAUSES:
        return " "  # "Thanks, (dash) see you" already has its comma
    return ", "


def _is_a_range(before: str, found: re.Match[str], after: str) -> bool:
    dash = found.group(1)
    short = dash in (EN_DASH, FIGURE_DASH, "-")  # the dash of "9 to 5", not of a sentence
    tight = found.group(0) == dash  # no space on either side
    left, right = _ENDS_WITH_A_NUMBER.search(before), _STARTS_WITH_A_NUMBER.match(after)
    if left and right:
        if tight:
            return True
        # With spaces around it, a long dash belongs to the sentence: "at 10:30, 15
        # minutes early". A short one is a range if both sides are clock times or
        # neither is: "Monday 14, 10:30" is a day and a time, not a range.
        return short and (":" in left.group(1)) == (":" in right.group(1))
    return bool(
        short
        and _ENDS_WITH_A_DAY_OR_MONTH.search(before)
        and _STARTS_WITH_A_DAY_OR_MONTH.match(after)
    )
