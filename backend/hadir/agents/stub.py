"""A keyword-following stand-in for the LLM agent.

It exists so that the API and the screens can be built and run without an LLM
key. It follows a few words and numbers, not meaning. It goes through the same
pipeline and the same tools as the real agent, so every rule still applies to
it. It is not the product, and nothing in the demo should rely on it.

What it follows: "1" or "confirm"; "2", "another", "change" or "different" for
other times; "late" for the end of the day, or a time named with it ("late, is
15:40 free?"); "option A", just "a", "the first one", a listed time ("15:40
please") or a listed day and time in full to choose; "3" or "video"; "cancel";
and "yes" or "no" to a waitlist offer.
"""

from __future__ import annotations

import re
from typing import Any

from hadir.agents.ports import AgentMessage, AgentTurn, BoundTools

ACCEPTED_NOTE = re.compile(r"accepted the warning for slot (\S+)\. ")
FAILED_NOTE = "identity_result: failed"
EARLIER_NOTE = "The patient wants earlier times"
LETTERS = "abcd"
CHOICE = re.compile(r"\boption ([a-d])\b")
FIRST = re.compile(r"\bfirst\b")
TIME = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
LIST_WORDS = ("another", "resched", "different", "change", "late")
LATE_STARTS = ("15:40", "15:20")  # the end of the clinic day, latest first
YES = {"yes", "y", "ok", "okay", "sure"}
NO = {"no", "n", "pass"}
PASSED_ON = "I can't help with that part here. I have passed it to the clinic team."
CARD = "The clinic has a note about that time. Please read the card below."
SORRY = "Sorry, that did not work. A member of the clinic team will be in touch."
HELD = "The clinic team has to look at this first. Until then the booking stays as it is."


class StubAgent:
    async def reply(self, turn: AgentTurn, tools: BoundTools) -> list[str]:
        context = tools["get_context"]()
        last = turn.history[-1] if turn.history else None
        said = last.text.strip().lower() if last and last.role == "patient" else ""
        note = last.text if last and last.role == "system" else ""

        if context["identity"] != "VERIFIED":
            tools["request_identity_check"]()
            if note.startswith(FAILED_NOTE):
                return ["That did not match our records. Please try the form once more."]
            if said:
                return ["Before I can say more, please confirm your date of birth in the form."]
            return [
                f"Hello {context['first_name']}, this is {context['clinic_name']} with a "
                "message about an upcoming booking. Please confirm your date of birth in the "
                "form below."
            ]
        if turn.purpose == "BACKFILL":
            replies = _backfill(tools, said, note)
        else:
            replies = _outreach(tools, context, turn.history, said, note)
        # The guard let a flagged message through with an instruction not to answer it.
        return [PASSED_ON, *replies] if turn.directive else replies


def _letter(said: str) -> str | None:
    """The option the patient chose: "a", "Option A, please" or "the first one"."""
    if len(said) == 1 and said in LETTERS:
        return said
    if chosen := CHOICE.search(said):
        return chosen.group(1)
    return LETTERS[0] if FIRST.search(said) else None


def _named_time(text: str) -> str | None:
    """A time of day in the message, as HH:MM."""
    found = TIME.search(text)
    return f"{int(found.group(1)):02d}:{found.group(2)}" if found else None


def _wants_a_list(text: str) -> bool:
    return text == "2" or any(word in text for word in LIST_WORDS)


def _chosen(said: str, options: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The listed time the patient chose: by its day and time in full, as a button on the
    patient's screen sends it, by its letter, or by its time of day."""
    for slot in options:
        if slot["start_label"].lower() in said:
            return slot
    if letter := _letter(said):
        index = LETTERS.index(letter)
        return options[index] if index < len(options) else None
    wanted = f"T{_named_time(said)}"
    return next((slot for slot in options if wanted in slot["start"]), None)


def _words(said: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", said))


def _outreach(
    tools: BoundTools,
    context: dict[str, Any],
    history: tuple[AgentMessage, ...],
    said: str,
    note: str,
) -> list[str]:
    appointment = context["appointment"]
    video = ", 3 to switch to a video visit" if appointment["video_allowed"] else ""
    menu = f"Reply 1 to confirm, 2 for another time{video}, or LATE for the end of the day."

    if accepted := ACCEPTED_NOTE.search(note):
        return _book(tools, accepted.group(1))
    if note.startswith(EARLIER_NOTE):
        return _alternatives(_options(tools, appointment, history))
    if note:  # the identity check has just passed
        return [
            f"Thanks, {context['first_name']}. You have a {appointment['type_label']} on "
            f"{appointment['start_label']}. {menu}"
        ]
    # A request for times wins over a choice: "late, is 15:40 free?" asks, it does not choose.
    if not _wants_a_list(said) and (_letter(said) or _named_time(said)):
        slot = _chosen(said, _options(tools, appointment, history))
        if slot is None:
            return ["Please choose one of the times listed."]
        if slot["warning"]:
            asked = tools["request_acknowledgement"](slot["slot_id"], slot["warning"])
            if asked.get("status") == "PENDING":
                return [CARD]
        return _book(tools, slot["slot_id"])
    if said == "1" or "confirm" in said:
        if not tools["confirm_appointment"]()["ok"]:
            return [SORRY]
        replies = [f"Confirmed. See you on {appointment['start_label']}.", *_prep(tools)]
        tools["end_conversation"]("CONFIRMED")
        return replies
    if _wants_a_list(said):
        return _alternatives(_options(tools, appointment, history))
    if said == "3" or "video" in said:
        changed = tools["convert_to_video"]()
        if _held(changed):
            return [HELD]
        if not changed["ok"]:
            return [f"This appointment has to be in person. {menu}"]
        tools["end_conversation"]("CONVERTED_TO_VIDEO")
        return ["Done. Your appointment is now a video visit at the same time."]
    if "cancel" in said:
        tools["escalate"](
            "IRREVERSIBLE_ACTION",
            "The patient asked to cancel without rebooking.",
            "Call the patient to confirm, then approve the cancellation.",
        )
        return [
            "I can't cancel an appointment myself. I have asked the clinic team to contact "
            "you. Until then your booking stays as it is."
        ]
    return [f"I can help with this booking only. {menu}"]


def _options(
    tools: BoundTools, appointment: dict[str, Any], history: tuple[AgentMessage, ...]
) -> list[dict[str, Any]]:
    """The times to list. A time the patient asked for is added if it is free on that day."""
    starts = _asked_for(history)
    if not starts:
        return tools["find_alternatives"]().get("alternatives", [])[: len(LETTERS)]
    options: list[dict[str, Any]] = []
    for start in starts:
        wanted = f"{appointment['start'][:10]}T{start}"
        found = tools["find_alternatives"](requested_start=f"{wanted}:00+04:00")
        options = found.get("alternatives", [])
        if any(option["start"].startswith(wanted) for option in options):
            break  # that time is free, and is now on the list
    return options[: len(LETTERS)]


def _asked_for(history: tuple[AgentMessage, ...]) -> tuple[str, ...]:
    """The start times to try, from the patient's last request for times.

    The stub keeps no state, so it reads the request back from the history. A time
    the patient named is tried alone. "Late" with no time means the end of the day.
    """
    for message in reversed(history):
        text = message.text.strip().lower()
        if message.role == "patient" and _wants_a_list(text):
            if named := _named_time(text):
                return (named,)
            return LATE_STARTS if "late" in text else ()
    return ()


def _alternatives(options: list[dict[str, Any]]) -> list[str]:
    if not options:
        return ["There are no other times in the next week. Reply 1 to keep your booking."]
    lines = [
        f"{LETTERS[index].upper()}) {slot['start_label']} ({slot['why_text']})"
        for index, slot in enumerate(options)
    ]
    return ["\n".join(["Here are the closest times:", *lines, "Reply with the letter you prefer."])]


def _held(result: dict[str, Any]) -> bool:
    """The core refused because a person has to look at this conversation first."""
    return result.get("code") == "WAITING_FOR_A_PERSON"


def _book(tools: BoundTools, slot_id: str) -> list[str]:
    held = tools["hold_slot"](slot_id)
    if _held(held):
        return [HELD]
    if not held["ok"]:
        return ["That time has just been taken. Reply 2 to see other times."]
    moved = tools["reschedule"](slot_id)
    if not moved["ok"]:
        return [SORRY]
    replies = [
        f"Done. You are now booked for {moved['new_start_label']}.{_test_line(moved)}",
        *_prep(tools),
    ]
    tools["end_conversation"]("RESCHEDULED")
    return replies


def _test_line(result: dict[str, Any]) -> str:
    """One sentence about the breathing test that goes with a new patient's visit."""
    if result.get("paired_test_start_label"):
        return f" Your breathing test is on {result['paired_test_start_label']}."
    if result.get("test_to_arrange"):
        return " The clinic team will contact you to arrange your breathing test."
    return ""


def _prep(tools: BoundTools) -> list[str]:
    prep = tools["get_prep_instructions"]()
    return [prep["text"]] if prep.get("required") else []


def _backfill(tools: BoundTools, said: str, note: str) -> list[str]:
    offer = tools["get_offer"]()
    if not offer["ok"] or offer["status"] != "PENDING":
        return ["This offer is no longer open. You are still on the waitlist."]
    slot = offer["slot"]

    words = _words(said)
    if words & NO or note.startswith(EARLIER_NOTE):
        if _held(tools["decline_offer"]()):
            return [HELD]
        tools["end_conversation"]("OFFER_DECLINED")
        return ["No problem. You stay on the waitlist."]
    if words & YES and offer["warning"] and not ACCEPTED_NOTE.search(note):
        if tools["request_acknowledgement"](offer["warning"]).get("status") == "PENDING":
            return [CARD]
    if words & YES or ACCEPTED_NOTE.search(note):
        booked = tools["accept_offer"]()
        if _held(booked):
            return [HELD]
        if not booked["ok"]:
            return [SORRY]
        tools["end_conversation"]("OFFER_ACCEPTED")
        return [f"Done. You are booked for {booked['start_label']}.{_test_line(booked)}"]
    return [
        f"A {slot['type_label']} time has opened on {slot['start_label']}. "
        "Reply YES to take it or NO to pass."
    ]
