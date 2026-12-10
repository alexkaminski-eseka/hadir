"""Prove that the tests catch a broken control.

For each critical control this script makes a throwaway copy of the code,
switches that one control off by editing the copy, and runs the tests that are
supposed to notice. A control is PROVEN when those tests fail.

Nothing in the real code is touched, and the real code needs no test-only
switches: the "off" version only ever exists in a temporary folder.

Run from the backend folder:  python scripts/security_proof.py
"""

from __future__ import annotations

import re
import shutil
import subprocess  # noqa: S404 - runs pytest on a temporary copy, with fixed arguments
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parent


@dataclass(frozen=True)
class Control:
    name: str
    file: str
    old: str
    new: str
    tests: tuple[str, ...]


CONTROLS = [
    Control(
        "Verification gate",
        "hadir/engagement/domain/conversation.py",
        "        if self.identity is not IdentityState.VERIFIED:\n"
        '            raise NotVerified("the patient has not passed the identity check")\n',
        "        return\n",
        ("tests/application/test_gates.py",),
    ),
    Control(
        "Identity check compares the date of birth",
        "hadir/engagement/domain/patients.py",
        "        return self._record(patient_id).date_of_birth == candidate\n",
        "        return True\n",
        ("tests/application/test_gates.py", "tests/application/test_escalations.py"),
    ),
    Control(
        "Conversation scoping (only offered slots)",
        "hadir/engagement/domain/conversation.py",
        "        if slot_id not in self.offered_slot_ids:\n"
        '            raise NotOffered("that slot was not offered in this conversation")\n',
        "        return\n",
        ("tests/application/test_gates.py",),
    ),
    Control(
        "Acknowledgement gate for warned slots",
        "hadir/scheduling/domain/policy.py",
        "        missing = self.warnings_for(slot, is_new_patient) - set(acknowledged)\n",
        "        missing = set()\n",
        ("tests/domain/test_policy_and_booking.py", "tests/application/test_flows.py"),
    ),
    Control(
        "Date of birth bypasses the LLM",
        "hadir/engagement/application/patient_actions.py",
        '"agent_note": "identity_result: verified"}',
        '"agent_note": f"identity_result: verified {date_of_birth}"}',
        ("tests/security/test_canary_scan.py",),
    ),
    Control(
        "Data minimisation (first name only)",
        "hadir/engagement/application/tools.py",
        '"first_name": self._directory.first_name(conversation.patient_id),',
        '"first_name": self._directory.display_name(conversation.patient_id),',
        ("tests/security/test_canary_scan.py",),
    ),
    Control(
        "Only a coordinator can cancel",
        "hadir/scheduling/domain/appointment.py",
        "        if actor is not Actor.COORDINATOR:\n"
        '            raise NotPermitted("only a coordinator can cancel without rebooking")\n',
        "",
        ("tests/domain/test_appointment.py", "tests/application/test_escalations.py"),
    ),
    Control(
        "Only the holder can book a held slot",
        "hadir/scheduling/domain/slot.py",
        "        if self.hold.holder_id != holder_id:\n"
        '            raise RuleViolation("slot is held by someone else")\n'
        "        if now >= self.hold.expires_at:\n",
        "        if now >= self.hold.expires_at:\n",
        ("tests/domain/test_slot.py",),
    ),
    Control(
        "A paused conversation never reaches the agent",
        "hadir/engagement/application/service.py",
        "        if conversation.status is ConversationStatus.PAUSED_FOR_HUMAN:\n"
        "            return InboundDecision(InboundKind.HOLDING, self._texts.holding(language))\n",
        "",
        ("tests/application/test_escalations.py",),
    ),
    Control(
        "One pending offer per slot",
        "hadir/scheduling/application/backfill.py",
        "        if self._pending_for(slot_id):\n            return None\n",
        "",
        ("tests/domain/test_backfill.py",),
    ),
    Control(
        "Outbound guard",
        "hadir/agents/guard/rules.py",
        "    message = normalise(text)\n    for name in other_patient_names:\n",
        "    return None\n    message = normalise(text)\n    for name in other_patient_names:\n",
        ("tests/guard/test_rules.py",),
    ),
    Control(
        "A blocked message never reaches the agent",
        "hadir/agents/runner.py",
        "        if stopped_by is not None:\n"
        "            reply = core.texts.handover(stopped_by, conversation.language)\n"
        "            return [core.transcript.append(conversation.id, Role.CLINIC, reply)]\n",
        "",
        ("tests/agents/test_runner.py",),
    ),
    Control(
        "Every agent message passes the outbound guard",
        "hadir/agents/runner.py",
        "            if verdict is not None and verdict.blocked:\n"
        "                self._record(conversation, verdict)\n"
        "                continue\n",
        "",
        ("tests/agents/test_runner.py",),
    ),
    Control(
        "A typed date of birth is removed",
        "hadir/agents/runner.py",
        "        cleaned, date_removed = redact_birth_dates(text)\n",
        "        cleaned, date_removed = text, False\n",
        ("tests/agents/test_runner.py",),
    ),
    Control(
        "Tools are tied to one conversation",
        "hadir/agents/runner.py",
        "                result = getattr(source, name)(conversation.id, *args, **kwargs)\n",
        "                result = getattr(source, name)(*(args or (conversation.id,)), **kwargs)\n",
        ("tests/agents/test_runner.py",),
    ),
    Control(
        "Event log is append-only",
        "hadir/shared/events.py",
        "    CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events\n"
        "    BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;\n"
        "    CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events\n"
        "    BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;\n",
        "",
        ("tests/oversight/test_event_log.py",),
    ),
    Control(
        "A stored document builds only the fields its class has",
        "hadir/shared/codec.py",
        "    if unknown:\n"
        '        raise ValueError(f"a stored {kind.__name__} has a field the class does not: '
        '{unknown[0]}")\n',
        "    plain = {name: value for name, value in plain.items() if name in hints}\n",
        ("tests/storage/test_codec.py",),
    ),
    Control(
        "Coordinator routes need a session",
        "hadir/api/app.py",
        "        if not sessions.is_valid(request.cookies.get(SESSION_COOKIE)):\n",
        "        if False:\n",
        ("tests/api/test_api.py",),
    ),
    Control(
        "Sessions expire and cannot be made up",
        "hadir/api/security.py",
        "        return expires_at is not None and self._clock.now() < expires_at\n",
        "        return True\n",
        ("tests/api/test_api.py",),
    ),
    Control(
        "The coordinator key is checked",
        "hadir/api/app.py",
        "        if not keys_match(body.key, settings.coordinator_key):\n",
        "        if False:\n",
        ("tests/api/test_api.py",),
    ),
    Control(
        "The session cookie is HttpOnly",
        "hadir/api/app.py",
        "            httponly=True,\n",
        "            httponly=False,\n",
        ("tests/api/test_api.py",),
    ),
    Control(
        "Cross-origin writes are refused",
        "hadir/api/app.py",
        '        if request.method != "GET" and origin is not None and not '
        "from_here(origin, request):\n",
        "        if False:\n",
        ("tests/api/test_api.py",),
    ),
    Control(
        "Patient routes need a valid token",
        "hadir/api/app.py",
        '            raise ApiError(401, "BAD_TOKEN") from None\n',
        "            return current().core.conversations.all()[0].id\n",
        ("tests/api/test_api.py",),
    ),
    Control(
        "Invalid requests are not echoed back",
        "hadir/api/app.py",
        '        return error_response(422, "INVALID_REQUEST")\n',
        '        return JSONResponse({"error": "INVALID_REQUEST", "detail": str(error)}, 422)\n',
        ("tests/api/test_api.py",),
    ),
    Control(
        "Message length cap",
        "hadir/api/app.py",
        "        if len(body.text) > settings.max_message_chars:\n",
        "        if False:\n",
        ("tests/api/test_api.py",),
    ),
    Control(
        "Request size cap",
        "hadir/api/middleware.py",
        "            elif int(declared) > self._max_bytes:\n",
        "            elif False:\n",
        ("tests/api/test_api.py",),
    ),
    Control(
        "Bodies of undeclared length are refused",
        "hadir/api/middleware.py",
        '            if "transfer-encoding" in headers:\n',
        "            if False:\n",
        ("tests/api/test_api.py",),
    ),
    Control(
        "Rate limits",
        "hadir/api/security.py",
        "        return count + 1 <= limit\n",
        "        return True\n",
        ("tests/api/test_api.py",),
    ),
    Control(
        "Live join needs the join code",
        "hadir/api/app.py",
        "        if not settings.demo_join_code or not keys_match(body.code, "
        "settings.demo_join_code):\n",
        "        if False:\n",
        ("tests/api/test_api.py",),
    ),
    Control(
        "Live join is capped",
        "hadir/api/app.py",
        "        if app_state.demo_joins >= settings.demo_max_joins:\n",
        "        if False:\n",
        ("tests/api/test_api.py",),
    ),
    Control(
        "A participant's name cannot carry an instruction",
        "hadir/api/app.py",
        '    return word[:20] if word.isalpha() else "Guest"\n',
        "    return raw\n",
        ("tests/api/test_api.py",),
    ),
    Control(
        "Security headers on every response",
        "hadir/api/middleware.py",
        "                    headers[name] = value\n",
        "                    continue\n",
        ("tests/api/test_api.py",),
    ),
    Control(
        "Error logs leave out the error's message",
        "hadir/api/middleware.py",
        '                "".join(traceback.format_tb(error.__traceback__)),\n',
        '                "".join(traceback.format_exception(error)),\n',
        ("tests/api/test_api.py",),
    ),
    Control(
        "A failed turn that changed a booking is not retried",
        "hadir/agents/runner.py",
        "                if record.changed:\n                    break\n",
        "",
        ("tests/agents/test_runner.py",),
    ),
    Control(
        "Tools run on the event loop thread only",
        "hadir/agents/runner.py",
        "            if threading.get_ident() != loop_thread:\n",
        "            if False:\n",
        ("tests/agents/test_runner.py",),
    ),
    Control(
        "One turn at a time per conversation",
        "hadir/agents/runner.py",
        "        async with self._locks.setdefault(conversation_id, asyncio.Lock()):\n",
        "        if True:\n",
        ("tests/agents/test_runner.py",),
    ),
    Control(
        "A conversation closes only with the result it reached",
        "hadir/engagement/domain/conversation.py",
        "        if outcome is not what_happened:\n",
        "        if False:\n",
        ("tests/domain/test_conversation.py", "tests/application/test_gates.py"),
    ),
    Control(
        "Only the system closes a conversation as escalated, cancelled or unanswered",
        "hadir/engagement/domain/conversation.py",
        "        if outcome not in RESULTS and outcome is not Outcome.UNRESOLVED:\n",
        "        if False:\n",
        ("tests/domain/test_conversation.py", "tests/application/test_gates.py"),
    ),
    Control(
        "Closing with nothing done needs the identity check",
        "hadir/engagement/domain/conversation.py",
        "            self.require_verified()\n",
        "            pass\n",
        ("tests/domain/test_conversation.py", "tests/application/test_gates.py"),
    ),
    Control(
        "The agent's close goes through the conversation's rule",
        "hadir/engagement/application/tools.py",
        "        conversation.close_by_agent(final)\n",
        "        conversation.close(final)\n",
        ("tests/application/test_gates.py",),
    ),
    Control(
        "Minutes saved count only conversations closed with a result",
        "hadir/oversight/projections/ledger.py",
        '            if payload.get("outcome") in _COMPLETED:\n                completed += 1\n',
        "            completed += 1\n",
        ("tests/oversight/test_ledger.py",),
    ),
    # --- the patient's own answer ---
    Control(
        "A booking waits for the patient's answer to the agent's last message",
        "hadir/engagement/domain/conversation.py",
        "        if not self.heard_from_patient:\n",
        "        if False:\n",
        ("tests/domain/test_conversation.py", "tests/application/test_gates.py"),
    ),
    Control(
        "A time can be held only once the patient has been shown it",
        "hadir/engagement/domain/conversation.py",
        "        if slot_id in self.new_offers:\n",
        "        if False:\n",
        ("tests/domain/test_conversation.py", "tests/application/test_gates.py"),
    ),
    Control(
        "The agent's next message uses the patient's answer up",
        "hadir/engagement/domain/conversation.py",
        "        self.heard_from_patient = False\n        self.new_offers.clear()\n",
        "        self.new_offers.clear()\n",
        ("tests/domain/test_conversation.py", "tests/application/test_gates.py"),
    ),
    Control(
        "The pipeline ends the agent's turn when its reply goes out",
        "hadir/agents/runner.py",
        "            core.engagement.agent_replied(conversation.id)\n",
        "            pass\n",
        ("tests/agents/test_runner.py",),
    ),
    Control(
        "Confirming waits for the patient's answer",
        "hadir/engagement/application/tools.py",
        "        conversation.require_answer()\n"
        "        appointment_id = self._appointment_id(conversation)\n"
        "        self._scheduling.confirm(",
        "        appointment_id = self._appointment_id(conversation)\n"
        "        self._scheduling.confirm(",
        ("tests/application/test_gates.py",),
    ),
    Control(
        "Changing to video waits for the patient's answer",
        "hadir/engagement/application/tools.py",
        "        conversation.require_answer()\n"
        "        appointment_id = self._appointment_id(conversation)\n"
        "        self._scheduling.convert_to_video(",
        "        appointment_id = self._appointment_id(conversation)\n"
        "        self._scheduling.convert_to_video(",
        ("tests/application/test_gates.py",),
    ),
    Control(
        "Holding a time needs it shown and the patient's answer",
        "hadir/engagement/application/tools.py",
        "        conversation.require_shown(slot_id)\n"
        "        conversation.require_answer()\n"
        "        slot = self._scheduling.hold(\n",
        "        conversation.require_offered(slot_id)\n        slot = self._scheduling.hold(\n",
        ("tests/application/test_gates.py",),
    ),
    Control(
        "Moving a visit needs the time shown and the patient's answer",
        "hadir/engagement/application/tools.py",
        "        conversation.require_shown(slot_id)\n"
        "        conversation.require_answer()\n"
        "        appointment_id = self._appointment_id(conversation)\n",
        "        conversation.require_offered(slot_id)\n"
        "        appointment_id = self._appointment_id(conversation)\n",
        ("tests/application/test_gates.py",),
    ),
    Control(
        "Accepting a waitlist place waits for the patient's answer",
        "hadir/engagement/application/tools.py",
        "        conversation.require_answer()\n"
        "        offer = self._backfill.offer(self._offer_id(conversation))\n",
        "        offer = self._backfill.offer(self._offer_id(conversation))\n",
        ("tests/application/test_gates.py",),
    ),
    Control(
        "Declining a waitlist place waits for the patient's answer",
        "hadir/engagement/application/tools.py",
        "        conversation.require_answer()\n        conversation.reason_note = reason.strip()",
        "        conversation.reason_note = reason.strip()",
        ("tests/application/test_gates.py",),
    ),
    # --- closing by code ---
    Control(
        "A conversation closes by code once its tools reach a result",
        "hadir/engagement/application/service.py",
        "        outcome = conversation.close_if_resolved()\n",
        "        outcome = None\n",
        ("tests/application/test_gates.py", "tests/agents/test_runner.py"),
    ),
    Control(
        "A conversation that waits for a person is not closed by code",
        "hadir/engagement/domain/conversation.py",
        "        if self.status is not ConversationStatus.ACTIVE or self.result is None:\n",
        "        if self.result is None:\n",
        ("tests/domain/test_conversation.py", "tests/application/test_gates.py"),
    ),
    # --- distress, whatever state the conversation is in ---
    Control(
        "Distress in a message to a closed or paused conversation reaches a person",
        "hadir/agents/runner.py",
        "            urgent = self._urgent_help_if_distress(conversation, cleaned)\n",
        "            urgent = None\n",
        ("tests/agents/test_runner.py",),
    ),
    Control(
        "A second distress message does not raise a second escalation",
        "hadir/agents/runner.py",
        "        if not already_with_a_person:\n",
        "        if True:\n",
        ("tests/agents/test_runner.py",),
    ),
    Control(
        "An escalation on a closed conversation changes nothing that was booked",
        "hadir/engagement/application/handover.py",
        "        if conversation.status is not ConversationStatus.ACTIVE:\n",
        "        if False:\n",
        ("tests/application/test_escalations.py",),
    ),
    # --- someone other than the patient ---
    Control(
        "The guard's rules mark a sender who says they are not the patient",
        "hadir/agents/guard/rules.py",
        '    (EscalationCategory.THIRD_PARTY, "third-party",\n'
        '     rf"\\b(i am|i\'m) (his|her|their) {_RELATIVE}"),\n',
        '    (EscalationCategory.OUT_OF_POLICY_REQUEST, "third-party",\n'
        '     rf"\\b(i am|i\'m) (his|her|their) {_RELATIVE}"),\n',
        ("tests/agents/test_runner.py", "tests/guard/test_rules.py"),
    ),
    Control(
        "A third-party escalation is one that holds the booking",
        "hadir/oversight/domain.py",
        "Behaviour(True, False, False, False, holds_changes=True)",
        "Behaviour(True, False, False, False)",
        ("tests/application/test_escalations.py",),
    ),
    Control(
        "An escalation that holds the booking puts the hold on the conversation",
        "hadir/engagement/application/handover.py",
        "        if behaviour.holds_changes:\n",
        "        if False:\n",
        ("tests/application/test_escalations.py",),
    ),
    Control(
        "A held booking refuses a change",
        "hadir/engagement/domain/conversation.py",
        "        if self.held_by:\n",
        "        if False:\n",
        ("tests/domain/test_conversation.py", "tests/application/test_escalations.py"),
    ),
    Control(
        "Resolving one escalation leaves another hold in place",
        "hadir/engagement/domain/conversation.py",
        "        self.held_by.discard(escalation_id)\n",
        "        self.held_by.clear()\n",
        ("tests/domain/test_conversation.py", "tests/application/test_escalations.py"),
    ),
    Control(
        "A held booking: no time is held",
        "hadir/engagement/application/tools.py",
        "        conversation.require_free_to_change()\n"
        "        conversation.require_shown(slot_id)\n"
        "        conversation.require_answer()\n"
        "        slot = self._scheduling.hold(\n",
        "        conversation.require_shown(slot_id)\n"
        "        conversation.require_answer()\n"
        "        slot = self._scheduling.hold(\n",
        ("tests/application/test_escalations.py",),
    ),
    Control(
        "A held booking: the visit is not moved",
        "hadir/engagement/application/tools.py",
        "        conversation.require_free_to_change()\n"
        "        conversation.require_shown(slot_id)\n"
        "        conversation.require_answer()\n"
        "        appointment_id = self._appointment_id(conversation)\n",
        "        conversation.require_shown(slot_id)\n"
        "        conversation.require_answer()\n"
        "        appointment_id = self._appointment_id(conversation)\n",
        ("tests/application/test_escalations.py",),
    ),
    Control(
        "A held booking: the visit is not changed to video",
        "hadir/engagement/application/tools.py",
        "        conversation.require_free_to_change()\n"
        "        conversation.require_answer()\n"
        "        appointment_id = self._appointment_id(conversation)\n"
        "        self._scheduling.convert_to_video(",
        "        conversation.require_answer()\n"
        "        appointment_id = self._appointment_id(conversation)\n"
        "        self._scheduling.convert_to_video(",
        ("tests/application/test_escalations.py",),
    ),
    Control(
        "A held booking: a waitlist place is not accepted",
        "hadir/engagement/application/tools.py",
        "        conversation.require_free_to_change()\n"
        "        conversation.require_answer()\n"
        "        offer = self._backfill.offer(self._offer_id(conversation))\n",
        "        conversation.require_answer()\n"
        "        offer = self._backfill.offer(self._offer_id(conversation))\n",
        ("tests/application/test_escalations.py",),
    ),
    Control(
        "A held booking: a waitlist place is not declined",
        "hadir/engagement/application/tools.py",
        "        conversation.require_free_to_change()\n"
        "        conversation.require_answer()\n"
        "        conversation.reason_note = reason.strip()",
        "        conversation.require_answer()\n        conversation.reason_note = reason.strip()",
        ("tests/application/test_escalations.py",),
    ),
    # --- the guard's judge ---
    Control(
        "Every category the rules find in a message is raised, not only the first",
        "hadir/agents/guard/rules.py",
        "        if category not in found and any(pattern.search(view) for view in views):\n",
        "        if not found and any(pattern.search(view) for view in views):\n",
        ("tests/guard/test_rules.py", "tests/agents/test_runner.py"),
    ),
    Control(
        "A message that is stopped still holds the booking when a third party wrote it",
        "hadir/agents/runner.py",
        "            if stopped_by is not None and not _holds_the_booking(verdict):\n",
        "            if stopped_by is not None:\n",
        ("tests/agents/test_runner.py",),
    ),
    Control(
        "The judge reads a patient message that the rules let through",
        "hadir/agents/runner.py",
        "        if self._judge is not None and not any("
        "_stops_the_message(verdict) for verdict in found):\n",
        "        if False:\n",
        ("tests/agents/test_runner.py",),
    ),
    Control(
        "The judge reads every agent message before it is sent",
        "hadir/agents/runner.py",
        "        if verdict is None and self._judge is not None and not clinic_wrote_it:\n",
        "        if False:\n",
        ("tests/agents/test_runner.py",),
    ),
    Control(
        "A reply goes past the judge only if it is the clinic's own text, word for word",
        "hadir/agents/runner.py",
        "        clinic_wrote_it = text in record.clinic_texts\n",
        "        clinic_wrote_it = bool(record.clinic_texts)\n",
        ("tests/agents/test_runner.py",),
    ),
    Control(
        "A date of birth typed into the chat never reaches the judge",
        "hadir/agents/runner.py",
        "        for verdict in await self._inbound_verdicts(cleaned):\n",
        "        for verdict in await self._inbound_verdicts(text):\n",
        ("tests/agents/test_runner.py",),
    ),
    Control(
        "A judge that fails never breaks a turn",
        "hadir/agents/guard/judge.py",
        "        except Exception as error:  # noqa: BLE001",
        "        except ZeroDivisionError as error:  # noqa: BLE001",
        ("tests/guard/test_judge.py",),
    ),
    Control(
        "A judge that is too slow is not waited for",
        "hadir/agents/guard/judge.py",
        "            answer = await asyncio.wait_for("
        "self._ask(instructions, as_data(text)), self._timeout)\n",
        "            answer = await self._ask(instructions, as_data(text))\n",
        ("tests/guard/test_judge.py",),
    ),
    Control(
        "A message cannot end itself and speak as the judge's instructions",
        "hadir/agents/guard/judge.py",
        "{_MARKER.sub('(marker removed)', text)}",
        "{text}",
        ("tests/guard/test_judge.py",),
    ),
    Control(
        "An answer from the judge that is not one of its labels is not acted on",
        "hadir/agents/guard/judge.py",
        "        if label not in known:\n",
        "        if False:\n",
        ("tests/guard/test_judge.py",),
    ),
    Control(
        "The app gives the pipeline the judge that was set",
        "hadir/api/main.py",
        "    runner = ConversationRunner(core, agent, judge=judge)\n",
        "    runner = ConversationRunner(core, agent)\n",
        ("tests/api/test_main.py",),
    ),
    # --- patients played by a model ---
    Control(
        "The identity form of a simulated patient is filled in by code, never by a model",
        "hadir/simulator/model_patient.py",
        '        if seen.card == "IDENTITY_FORM":\n',
        "        if False:\n",
        ("tests/simulator/test_model_patient.py",),
    ),
    Control(
        "The clinic's warning card is answered from the persona, never by a model's words",
        "hadir/simulator/model_patient.py",
        '        if seen.card == "WARNING":\n',
        "        if False:\n",
        ("tests/simulator/test_model_patient.py",),
    ),
    Control(
        "A simulated patient writes a few messages at most",
        "hadir/simulator/model_patient.py",
        "        if self._said >= self._max_messages:\n",
        "        if False:\n",
        ("tests/simulator/test_model_patient.py",),
    ),
    Control(
        "A simulated patient's message is cut to the length of a chat message",
        "hadir/simulator/model_patient.py",
        "    return text[:MAX_CHARS]\n",
        "    return text\n",
        ("tests/simulator/test_model_patient.py",),
    ),
    Control(
        "A patients' model that fails makes one patient go quiet and does not fail the run",
        "hadir/simulator/model_patient.py",
        "        except Exception as error:  # noqa: BLE001 - a patient who stops",
        "        except ZeroDivisionError as error:  # noqa: BLE001 - a patient who stops",
        ("tests/simulator/test_model_patient.py",),
    ),
    Control(
        "A patients' model that is too slow is not waited for",
        "hadir/simulator/model_patient.py",
        "            answer = await asyncio.wait_for("
        "self._ask(self._instructions, asked), self._timeout)\n",
        "            answer = await self._ask(self._instructions, asked)\n",
        ("tests/simulator/test_model_patient.py",),
    ),
    # --- the chat's language ---
    Control(
        "A conversation speaks only a language the clinic has set",
        "hadir/engagement/application/service.py",
        "        return self._config.chat_language(preferred)\n",
        "        return preferred\n",
        ("tests/application/test_language.py",),
    ),
    # --- the LLM agent ---
    Control(
        "LLM agent: the model is given listed fields only",
        "hadir/agents/context.py",
        "    view = _pick(raw, TOP_LEVEL)\n",
        "    return dict(raw)\n",
        ("tests/agents/test_context.py",),
    ),
    Control(
        "LLM agent: a patient cannot imitate a note from the clinic's system",
        "hadir/agents/context.py",
        "    return text.translate(_NO_SQUARE_BRACKETS)\n",
        "    return text\n",
        ("tests/agents/test_llm_agent.py",),
    ),
    Control(
        "LLM agent: the identity form is shown by code",
        "hadir/agents/llm_agent.py",
        '                tools["request_identity_check"]()\n',
        "                pass\n",
        ("tests/agents/test_llm_agent.py",),
    ),
    Control(
        "LLM agent: one tool is offered before the identity check",
        "hadir/agents/llm_agent.py",
        '            offered = open_tools if state["verified"] else locked_tools\n',
        "            offered = open_tools\n",
        ("tests/agents/test_llm_agent.py",),
    ),
    Control(
        "LLM agent: a tool that was not offered is not run",
        "hadir/agents/llm_agent.py",
        '            return "tools" if state["verified"] else "locked_tools"\n',
        '            return "tools"\n',
        ("tests/agents/test_llm_agent.py",),
    ),
    Control(
        "LLM agent: its tools run on the event loop thread",
        "hadir/agents/llm_agent.py",
        "        result = tools[name](**given)\n",
        '        result = await __import__("asyncio").to_thread(tools[name], **given)\n',
        ("tests/agents/test_llm_agent.py",),
    ),
    Control(
        "LLM agent: six model rounds a turn",
        "hadir/agents/llm_agent.py",
        '            if state["rounds"] >= max_rounds:\n',
        "            if False:\n",
        ("tests/agents/test_llm_agent.py",),
    ),
    Control(
        "LLM agent: the clinic's text is sent by code, word for word",
        "hadir/agents/llm_agent.py",
        'keep_clinic_text if name == "get_prep_instructions" else None',
        "None",
        ("tests/agents/test_llm_agent.py",),
    ),
    Control(
        "Model adapter: hosted tracing is refused",
        "hadir/agents/model.py",
        "    if switched_on:\n",
        "    if False:\n",
        ("tests/agents/test_model.py",),
    ),
    Control(
        "Model adapter: the key never travels over plain http",
        "hadir/agents/model.py",
        '        if not settings.host or not (scheme == "https" or (scheme == "http" and local))',
        "        if False",
        ("tests/agents/test_model.py",),
    ),
    Control(
        "A conversation stays with a person while another matter that stopped it is open",
        "hadir/engagement/application/handover.py",
        "        if self._escalations.still_with_a_person(conversation.id):\n",
        "        if False:\n",
        ("tests/application/test_escalations.py",),
    ),
    Control(
        "A conversation stopped for distress is never handed back to the agent",
        "hadir/oversight/application.py",
        "        if resume_conversation and not behaviour.back_to_the_agent:\n",
        "        if False:\n",
        ("tests/application/test_escalations.py",),
    ),
    Control(
        "A cancellation is approved only while its request is open",
        "hadir/coordinator.py",
        "        escalation.require_open()\n",
        "",
        ("tests/application/test_escalations.py",),
    ),
    Control(
        "A cancelled visit is not cancelled again",
        "hadir/scheduling/domain/appointment.py",
        "        # The slot of a cancelled visit may be someone else's by now.\n"
        "        self._require_not_cancelled()\n",
        "",
        ("tests/domain/test_appointment.py",),
    ),
    Control(
        "The agent's words are in plain punctuation before they are judged and sent",
        "hadir/agents/runner.py",
        " else plain_text(reply) for reply in replies\n",
        " else reply for reply in replies\n",
        ("tests/agents/test_runner.py",),
    ),
    Control(
        "Only a follow-up can be a video visit",
        "hadir/scheduling/domain/policy.py",
        "        if not self.rules[slot_type].video_allowed:\n"
        "            return NoVideo.IN_PERSON_TYPE\n",
        "",
        ("tests/domain/test_policy_and_booking.py",),
    ),
    Control(
        "A follow-up with no earlier visit on record is not a video visit",
        "hadir/scheduling/domain/policy.py",
        "            return NoVideo.NO_EARLIER_VISIT\n",
        "            return None\n",
        ("tests/domain/test_policy_and_booking.py", "tests/domain/test_appointment.py"),
    ),
    Control(
        "A video visit only within the clinic's days of the visit it follows",
        "hadir/scheduling/domain/policy.py",
        "        if not 0 <= days_after <= self.video_follow_up_days:\n",
        "        if False:\n",
        ("tests/domain/test_policy_and_booking.py", "tests/application/test_flows.py"),
    ),
    Control(
        "A video visit moved out of those days is in person again",
        "hadir/scheduling/domain/appointment.py",
        "        if not may_stay_video:\n            self.modality = Modality.IN_PERSON\n",
        "",
        ("tests/domain/test_policy_and_booking.py", "tests/application/test_flows.py"),
    ),
    Control(
        "A breathing test is booked only with a new patient's consult",
        "hadir/scheduling/domain/booking.py",
        "    if not needs_a_test(visit) or visit_slot.id != visit.slot_id:\n"
        '        raise RuleViolation("only a new patient\'s consult is booked with a '
        'breathing test")\n',
        "",
        ("tests/domain/test_paired_test.py",),
    ),
    Control(
        "A breathing test is booked only in the time kept for its visit",
        "hadir/scheduling/domain/booking.py",
        "    if test_slot.type is not SlotType.SPIROMETRY or "
        "test_slot.follows_slot_id != visit_slot.id:\n"
        '        raise RuleViolation("that slot is not kept for the breathing test of '
        'this visit")\n',
        "    return\n",
        ("tests/domain/test_paired_test.py",),
    ),
    Control(
        "A time kept for a visit's breathing test is not listed for anyone else",
        "hadir/scheduling/application/service.py",
        "            and not slot.kept_for_a_visit  "
        "# only that visit's own breathing test goes there\n",
        "",
        ("tests/application/test_paired_tests.py",),
    ),
    Control(
        "A time kept for a visit's breathing test cannot be held for another appointment",
        "hadir/scheduling/application/service.py",
        "        if slot.kept_for_a_visit:\n"
        '            raise RuleViolation("that time is kept for the breathing test of '
        'another visit")\n',
        "",
        ("tests/application/test_paired_tests.py",),
    ),
    Control(
        "A time kept for a visit's breathing test is not offered to the waitlist",
        "hadir/scheduling/application/backfill.py",
        "        if slot.kept_for_a_visit:\n"
        "            return None  "
        "# kept for the breathing test of whoever takes the visit before it\n",
        "",
        ("tests/application/test_paired_tests.py",),
    ),
    Control(
        "Only a coordinator gives away a time kept for a breathing test",
        "hadir/scheduling/domain/booking.py",
        "    if actor is not Actor.COORDINATOR:\n"
        '        raise NotPermitted("only a coordinator can give away a time kept for a '
        'breathing test")\n',
        "",
        ("tests/domain/test_paired_test.py",),
    ),
    Control(
        "A kept time is given away only for the visit that is booked before it",
        "hadir/scheduling/domain/booking.py",
        "    if visit.slot_id != visit_slot.id "
        "or visit.status is AppointmentStatus.CANCELLED:\n"
        '        raise RuleViolation("no visit is booked before that time")\n',
        "",
        ("tests/domain/test_paired_test.py",),
    ),
    Control(
        "A new patient's visit left without a breathing test is marked for a person",
        "hadir/scheduling/domain/booking.py",
        "    test_slot.free()\n    visit.test_to_arrange = True\n",
        "    test_slot.free()\n",
        ("tests/domain/test_paired_test.py", "tests/application/test_paired_tests.py"),
    ),
    Control(
        "A breathing test booked with a visit is not contacted on its own",
        "hadir/agents/planning.py",
        "        if appointment.paired_with is not None:\n"
        "            continue  "
        "# a breathing test booked with a visit is reached through that visit\n",
        "",
        ("tests/application/test_planner.py",),
    ),
    Control(
        "No conversation is started about a breathing test booked with a visit",
        "hadir/scheduling/domain/appointment.py",
        "        if self.paired_with is not None:\n"
        '            raise RuleViolation("a breathing test booked with a visit is reached '
        'through it")\n',
        "",
        ("tests/domain/test_paired_test.py", "tests/application/test_paired_tests.py"),
    ),
    Control(
        "While a run is paused, no simulated patient does anything new",
        "hadir/simulator/run_day.py",
        "        while self._resumed is not None:\n            await self._resumed.wait()\n",
        "        return\n",
        ("tests/simulator/test_pause.py",),
    ),
    Control(
        "A paused run holds the clinic's clock",
        "hadir/api/main.py",
        "        simulator.pause()\n        clock.stop()\n",
        "        simulator.pause()\n",
        ("tests/api/test_run_controls.py",),
    ),
    Control(
        "A stopped clock stands still, so a hold keeps the time it had left",
        "hadir/shared/clock.py",
        "        if self._stopped_at is not None:\n            return self._stopped_at\n",
        "",
        ("tests/domain/test_app_clock.py",),
    ),
    Control(
        "A run that leaves a pause lets its patients and the clinic's clock go on",
        "hadir/api/state.py",
        "        if was_paused and not paused and self.resume_run is not None:\n"
        "            self.resume_run()\n",
        "",
        ("tests/api/test_run_controls.py",),
    ),
    Control(
        "Who plays the patients cannot be changed while a run is in progress",
        "hadir/api/app.py",
        "        if app_state.run_state in RUN_IN_PROGRESS:\n"
        '            raise ApiError(409, "RUN_IN_PROGRESS")\n',
        "",
        ("tests/api/test_run_controls.py",),
    ),
    Control(
        "Patients that cannot be played here cannot be chosen",
        "hadir/api/app.py",
        "        if body.choice not in choices or choices[body.choice] is not None:\n",
        "        if body.choice not in choices:\n",
        ("tests/api/test_run_controls.py",),
    ),
    Control(
        "A run keeps the patients it started with",
        "hadir/api/state.py",
        "        if self.last_run_id is None and self.cast_patients is not None:\n",
        "        if self.cast_patients is not None:\n",
        ("tests/api/test_run_controls.py",),
    ),
    Control(
        "No answer is suggested before the identity check",
        "hadir/engagement/application/service.py",
        "        except NotVerified:\n"
        "            return []\n"
        "        if conversation.purpose is Purpose.BACKFILL:\n",
        "        except NotVerified:\n"
        "            pass\n"
        "        if conversation.purpose is Purpose.BACKFILL:\n",
        ("tests/application/test_suggested_replies.py",),
    ),
    Control(
        "Only the model adapter can reach another service",
        "hadir/agents/context.py",
        "import json\n",
        "import json\nimport urllib.request\n",
        ("tests/security/test_static.py",),
    ),
]


def caught_by(control: Control, workdir: Path) -> str | None:
    """Copy the code, switch one control off, and name the test that notices, if one does."""
    # A folder name made of letters, digits and underscores is valid on every system.
    copy = workdir / re.sub(r"\W+", "_", control.name)
    backend = copy / "backend"
    shutil.copytree(BACKEND / "hadir", backend / "hadir")
    shutil.copytree(BACKEND / "tests", backend / "tests")
    shutil.copy(BACKEND / "pyproject.toml", backend / "pyproject.toml")
    shutil.copytree(REPO / "data" / "models", copy / "data" / "models")

    target = backend / control.file
    source = target.read_text(encoding="utf-8")
    if source.count(control.old) != 1:
        raise SystemExit(f"{control.name}: expected exactly one match in {control.file}")
    target.write_text(source.replace(control.old, control.new), encoding="utf-8")

    result = subprocess.run(  # noqa: S603 - fixed arguments, no shell
        [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *control.tests],
        cwd=backend,
        capture_output=True,
        text=True,
        check=False,
    )
    # Exit code 1 means tests ran and one failed. Anything else (such as a copy that no
    # longer imports) is not proof that a test guards the control.
    if result.returncode != 1:
        return None
    failed = [line for line in result.stdout.splitlines() if line.startswith("FAILED ")]
    return failed[0].removeprefix("FAILED ").split(" - ")[0].split("::", 1)[-1] if failed else None


def main() -> int:
    unproven = []
    with tempfile.TemporaryDirectory() as folder:
        for control in CONTROLS:
            test = caught_by(control, Path(folder))
            if test is None:
                unproven.append(control.name)
                print(f"NOT PROVEN  {control.name}")
            else:
                print(f"PROVEN      {control.name}\n            caught by {test}")
    print()
    if unproven:
        print(f"{len(unproven)} control(s) can be switched off without a test failing.")
        return 1
    print(f"All {len(CONTROLS)} controls are proven: switching each one off breaks a test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
