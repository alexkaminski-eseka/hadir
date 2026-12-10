"""Plain punctuation for what the agent writes: dashes, bold type and bullets go,
and every letter, digit, clock time and line break stays."""

from __future__ import annotations

import re

import pytest

from hadir.engagement.domain.plain_text import LONG_DASHES, plain_text

NBSP, NARROW_NBSP, THIN_SPACE = " ", " ", " "

# A dash between words becomes a comma and one space.
SENTENCE_DASHES = [
    ("We have a time on Monday — would that work?", "We have a time on Monday, would that work?"),
    ("We have a time on Monday—would that work?", "We have a time on Monday, would that work?"),
    ("Monday – if that suits you – is free.", "Monday, if that suits you, is free."),
    ("Your visit is confirmed ― see you then.", "Your visit is confirmed, see you then."),
    ("Your visit is confirmed - see you then.", "Your visit is confirmed, see you then."),
    ("Your visit is confirmed -- see you then.", "Your visit is confirmed, see you then."),
    ("Your visit is confirmed--see you then.", "Your visit is confirmed, see you then."),
    ("Monday 14 December – 10:30", "Monday 14 December, 10:30"),
    ("Come at 10:30 — 15 minutes early is fine.", "Come at 10:30, 15 minutes early is fine."),
    ("Option 2 - 10:30", "Option 2, 10:30"),
    ("We can do Monday–it is free.", "We can do Monday, it is free."),
    ("You may – if you like – come early.", "You may, if you like, come early."),
    ("A — — B", "A, B"),
    ("A —– B", "A, B"),
    # Never two commas, never a comma before a full stop, never a space before a comma.
    ("Thanks, — see you then.", "Thanks, see you then."),
    ("Thanks — , see you then.", "Thanks, see you then."),
    ("See you then —.", "See you then."),
    ("Done. — See you then.", "Done. See you then."),
    ("Is that ok? — Thanks", "Is that ok? Thanks"),
    ("Please note: — bring your card.", "Please note: bring your card."),
    ("It is free (— for now —) on Monday.", "It is free (for now) on Monday."),
    # A dash with a word on one side only has nothing to separate.
    ("See you then —", "See you then"),
    ("— See you then", "See you then"),
    ("See you then -", "See you then"),
]

# A dash between two times or two numbers is a range.
RANGES = [
    ("The visit is 10:30–11:00.", "The visit is 10:30 to 11:00."),
    ("The visit is 10:30—11:00.", "The visit is 10:30 to 11:00."),
    ("The visit is 10:30-11:00.", "The visit is 10:30 to 11:00."),
    ("The visit is 10:30 – 11:00.", "The visit is 10:30 to 11:00."),
    ("The visit is 10:30 - 11:00.", "The visit is 10:30 to 11:00."),
    ("Any time 9–10 am suits.", "Any time 9 to 10 am suits."),
    ("Any time 9-10 am suits.", "Any time 9 to 10 am suits."),
    ("Any time 9 - 10 am suits.", "Any time 9 to 10 am suits."),
    ("We are open 9am–5pm.", "We are open 9am to 5pm."),
    ("We are open 9am-5pm.", "We are open 9am to 5pm."),
    ("We are open 9:00 AM – 5:00 PM.", "We are open 9:00 AM to 5:00 PM."),
    ("It takes 30–45 minutes.", "It takes 30 to 45 minutes."),
    ("It takes 30-45 minutes (2-3 visits).", "It takes 30 to 45 minutes (2 to 3 visits)."),
    # Days and months too: "Monday, Friday" would be two days, not five.
    ("We are open Monday–Friday.", "We are open Monday to Friday."),
    ("We are open Mon – Fri.", "We are open Mon to Fri."),
    ("We are open Monday - Friday.", "We are open Monday to Friday."),
    ("The next ones are in March–April.", "The next ones are in March to April."),
]

# A hyphen inside a word stays. So do a minus sign, a date and a telephone number.
LEFT_ALONE = [
    "Your follow-up is a same-day, in-person visit.",
    "It was -5 this morning.",
    "It is on 2026-12-09.",
    "Call 04-555-0100 or 555-0100.",
    "A 15-minute visit after COVID-19.",
    "Reply 1 to confirm, 2 for another time, or LATE for the end of the day.",
    "A) Wednesday 9 December at 10:30 (earliest available)",
    "B) Wednesday 9 December at 15:30 (late in the clinic day: a same-day test may not fit)",
    # A number at the start of a line is not a bullet mark.
    "1. Monday at 10:30\n2) Tuesday at 09:00",
    # Square brackets are the clinic's and the system's to use.
    "Monday at 10:30 [earliest available]",
    "it's me, born [date removed]",
    # One asterisk, and an underscore inside a word.
    "2 * 3 is 6, and fees apply*",
    "The form is called new_patient_form.",
    "Line one\n\nLine two",
    "I can't cancel an appointment myself. I have asked the clinic team to contact you.",
    "",
]

MARKDOWN = [
    ("**Monday 14 December at 10:30**", "Monday 14 December at 10:30"),
    ("That is **important** to know.", "That is important to know."),
    ("That is __important__ to know.", "That is important to know."),
    ("Please arrive *early*.", "Please arrive early."),
    ("Please arrive _early_.", "Please arrive early."),
    ("***Note:*** bring your inhaler.", "Note: bring your inhaler."),
    ("**Monday**, **Tuesday** or *Friday*", "Monday, Tuesday or Friday"),
    ("**Note: bring your inhaler.", "Note: bring your inhaler."),
    ("# Your options", "Your options"),
    ("### Your options", "Your options"),
    ("- Monday at 10:30\n- Tuesday at 09:00", "Monday at 10:30\nTuesday at 09:00"),
    ("* Monday at 10:30\n• Tuesday at 09:00", "Monday at 10:30\nTuesday at 09:00"),
    ("  - Monday at 10:30", "Monday at 10:30"),
    ("– Monday at 10:30", "Monday at 10:30"),
    ("- **Monday at 10:30** — earliest", "Monday at 10:30, earliest"),
    (
        "Here are two times:\n1. **Monday** at 10:30 — earliest\n2. *Tuesday* at 09:00",
        "Here are two times:\n1. Monday at 10:30, earliest\n2. Tuesday at 09:00",
    ),
    # Nothing but marks leaves nothing to say.
    ("---", ""),
    ("**", ""),
    ("—", ""),
]

SPACES = [
    (f"10:30{NBSP}AM", "10:30 AM"),
    (f"10:30{NARROW_NBSP}AM", "10:30 AM"),
    (f"10{THIN_SPACE}mg", "10 mg"),
    ("See you  then.", "See you then."),
    ("See you then.  \nBye. ", "See you then.\nBye."),
]

OTHER_SCRIPTS = [
    ("موعدك يوم الاثنين — الساعة 10:30", "موعدك يوم الاثنين, الساعة 10:30"),
    ("Ваш визит — в 10:30", "Ваш визит, в 10:30"),
    ("**موعدك** يوم الاثنين", "موعدك يوم الاثنين"),
]

REWRITTEN = SENTENCE_DASHES + RANGES + MARKDOWN + SPACES + OTHER_SCRIPTS
EVERYTHING = [written for written, _ in REWRITTEN] + LEFT_ALONE


@pytest.mark.parametrize(("written", "plain"), REWRITTEN)
def test_it_is_put_into_plain_punctuation(written: str, plain: str):
    assert plain_text(written) == plain


@pytest.mark.parametrize("text", LEFT_ALONE)
def test_it_is_left_alone(text: str):
    assert plain_text(text) == text


@pytest.mark.parametrize("text", EVERYTHING)
def test_doing_it_twice_changes_nothing_more(text: str):
    once = plain_text(text)

    assert plain_text(once) == once


def letters_and_digits(text: str) -> str:
    return "".join(character for character in text if character.isalnum())


@pytest.mark.parametrize("text", EVERYTHING)
def test_no_letter_and_no_digit_is_changed(text: str):
    """The only letters it ever adds are the word "to" of a range."""
    plain = plain_text(text)

    if text in [written for written, _ in RANGES]:
        assert " to " in plain
        plain = plain.replace(" to ", " ")
    assert letters_and_digits(plain) == letters_and_digits(text)


@pytest.mark.parametrize("text", EVERYTHING)
def test_every_clock_time_is_still_there(text: str):
    clock = re.compile(r"\d{1,2}:\d{2}")

    assert clock.findall(plain_text(text)) == clock.findall(text)


@pytest.mark.parametrize("text", EVERYTHING)
def test_every_line_break_is_kept(text: str):
    assert plain_text(text).count("\n") == text.count("\n")
    assert plain_text(text.replace("\n", "\r\n")).count("\r\n") == text.count("\n")


@pytest.mark.parametrize("text", EVERYTHING)
def test_what_comes_out_holds_no_long_dash_no_double_comma_and_no_double_space(text: str):
    plain = plain_text(text)

    assert not set(plain) & set(LONG_DASHES)
    for never in (",,", ", ,", ", .", " ,", "  ", NBSP, NARROW_NBSP, THIN_SPACE):
        assert never not in plain


def test_a_message_of_several_lines_keeps_its_shape():
    written = (
        "Hi Sam — thanks for getting back to me!\n"
        "\n"
        "Here are the **next free times**:\n"
        "- Monday 14 December at 10:30 — earliest available\n"
        "- Tuesday 15 December at 09:00–09:30\n"
        "\n"
        "Which one suits you?"
    )

    assert plain_text(written) == (
        "Hi Sam, thanks for getting back to me!\n"
        "\n"
        "Here are the next free times:\n"
        "Monday 14 December at 10:30, earliest available\n"
        "Tuesday 15 December at 09:00 to 09:30\n"
        "\n"
        "Which one suits you?"
    )
