"""What the model is given for one turn.

This module decides it, and nothing else does. It uses the standard library
only, so it can be tested without a model or a framework.

A request is one system message, a note that opens the conversation, the
conversation so far, and one closing note:

* the system message holds the prompt and the conversation's context, cut down
  to the fields listed here;
* a patient's message becomes a user message, with square brackets replaced so
  that it cannot imitate a note from the clinic's system;
* a note from the clinic's system becomes a user message that starts with ``NOTE``;
* the agent's own messages and the clinic's fixed texts become assistant messages.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from hadir.agents.ports import AgentTurn

NOTE = "[CLINIC SYSTEM NOTE]"
OPENING = "This is the start of the conversation. Write your opening message to the patient."
NEXT = "Write your next message to the patient."

# The only fields of the conversation's context that are passed on to the model.
TOP_LEVEL = (
    "first_name",
    "clinic_name",
    "language",
    "identity",
    "purpose",
    "summary",
    "note",
    # Today's date at the clinic, given once the identity check has passed.
    "today",
    "today_label",
)
APPOINTMENT = (
    "type",
    "type_label",
    "start",
    "start_label",
    "duration_minutes",
    "modality",
    "status",
    "is_new_patient",
    "prep_required",
    "video_allowed",
    # The breathing test that goes with a new patient's visit: the patient's own.
    "paired_test_start_label",
    "test_to_arrange",
)
OFFERED = ("slot_id", "start", "start_label", "warning", "warning_accepted")

Rendered = list[tuple[str, str]]  # (role, text), with roles "system", "user" and "assistant"

# Square brackets, and the wide ones that look like them, become round ones.
_NO_SQUARE_BRACKETS = str.maketrans({"[": "(", "]": ")", "\uff3b": "(", "\uff3d": ")"})


def context_view(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the listed fields of the context and drop everything else."""
    view = _pick(raw, TOP_LEVEL)
    appointment = raw.get("appointment")
    if isinstance(appointment, Mapping):
        view["appointment"] = _pick(appointment, APPOINTMENT)
    if isinstance(raw.get("signals"), list):
        view["signals"] = [signal for signal in raw["signals"] if isinstance(signal, str)]
    if isinstance(raw.get("offered"), list):
        view["offered"] = [
            _pick(slot, OFFERED) for slot in raw["offered"] if isinstance(slot, Mapping)
        ]
    return view


def _pick(source: Mapping[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    """The named fields that hold a plain value. A nested value could carry anything."""
    plain = (str, int, float, bool, type(None))
    return {name: source[name] for name in names if isinstance(source.get(name, {}), plain)}


def patient_text(text: str) -> str:
    """A patient's message as the model sees it: it cannot carry the note marker."""
    return text.translate(_NO_SQUARE_BRACKETS)


def render(prompt: str, turn: AgentTurn, context: Mapping[str, Any]) -> Rendered:
    """Build the request for one turn. Nothing else reaches the model."""
    known = json.dumps(context_view(context), ensure_ascii=False, indent=2)
    system = (
        f"{prompt.strip()}\n\n"
        f"What the clinic's system knows about this conversation right now:\n{known}"
    )
    # Every request starts the same way. Some models refuse a conversation that opens
    # with their own message, and the agent's greeting is the first thing in the history.
    messages: Rendered = [("system", system), ("user", f"{NOTE} {OPENING}")]
    for message in turn.history:
        if message.role == "patient":
            _add(messages, "user", patient_text(message.text))
        elif message.role == "system":
            _add(messages, "user", f"{NOTE} {message.text}")
        else:  # the agent's own messages and the clinic's fixed texts
            _add(messages, "assistant", message.text)
    closing = ([turn.directive] if turn.directive else []) + ([NEXT] if turn.history else [])
    if closing:
        _add(messages, "user", f"{NOTE} {' '.join(closing)}")
    return messages


def _add(messages: Rendered, role: str, text: str) -> None:
    """Append, joining messages in a row from the same side: some models need turns to alternate."""
    last_role, last_text = messages[-1]
    if last_role == role:
        messages[-1] = (role, f"{last_text}\n\n{text}")
    else:
        messages.append((role, text))
