"""The HTTP API.

Three kinds of caller, three kinds of access:

* the coordinator, with a session cookie, under ``/api/coordinator``
* a patient, with the bearer token from their chat link, under ``/api/patient``
* anyone, for ``/healthz`` and for the demo join (which needs a join code)

Patient routes take no conversation id anywhere. The token decides which one
conversation a request can touch.

Every handler is ``async`` so that it runs on the event loop, where the core's
synchronous event bus and the event stream are safe to use together.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import secrets
from collections import Counter
from collections.abc import AsyncIterator
from dataclasses import asdict
from datetime import date
from typing import Annotated, Any
from urllib.parse import quote, urlsplit

from fastapi import Depends, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from hadir.agents.planning import RunPlan
from hadir.api.middleware import BodyLimit, CatchUnexpected, SecurityHeaders, error_response
from hadir.api.schemas import (
    AcknowledgeIn,
    IdentityIn,
    JoinIn,
    LoginIn,
    MessageIn,
    NoteIn,
    PatientsIn,
    ResolveIn,
)
from hadir.api.security import SESSION_COOKIE, CoordinatorSessions, RateLimiter, keys_match
from hadir.api.settings import Settings
from hadir.api.state import AppState
from hadir.api.static import SpaFiles
from hadir.api.stream import event_stream, event_view, message_view
from hadir.core import Core
from hadir.seeding import DEFAULT_SEED
from hadir.shared.clock import Clock, SystemClock
from hadir.shared.errors import (
    ConversationNotActive,
    DomainError,
    IdentityLocked,
    NotFound,
    NotPermitted,
)
from hadir.shared.events import SYSTEM
from hadir.shared.ids import new_id
from hadir.simulator.attendance import read_day, value_of

logger = logging.getLogger(__name__)

STATUS_FOR = {
    NotFound: 404,
    NotPermitted: 403,
    ConversationNotActive: 409,
    IdentityLocked: 423,
}
HTTP_CODES = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}
DEMO_ORDER = ("SPIROMETRY", "NEW_CONSULT", "FOLLOW_UP")
# A run in one of these states has patients who are in the middle of their conversations.
RUN_IN_PROGRESS = ("RUNNING", "PAUSED")
# What the console calls each way to play a run's patients.
PATIENTS_LABELS = {"scripted": "Scripted", "model": "Played by a model"}


class ApiError(Exception):
    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code


def run_housekeeping(core: Core) -> None:
    """Expire unanswered offers, passing each slot on, and release holds that ran out."""
    core.backfill.expire_due()
    core.scheduling.expire_due_holds(SYSTEM)


def stop_background_work(app_state: AppState) -> None:
    """Cancel the run and the simulated patients of a clinic that is being replaced."""
    # A task whose event loop has already gone cannot be cancelled, and need not be.
    with contextlib.suppress(RuntimeError):
        if app_state.run_task is not None:
            app_state.run_task.cancel()
        if app_state.shutdown is not None:
            app_state.shutdown()


def create_app(state: AppState, settings: Settings, *, wall_clock: Clock | None = None) -> FastAPI:
    """Build the API.

    ``wall_clock`` times sessions and rate limits. It is real time, separate from
    the clinic's clock, which a demo may start at any moment of the clinic's day.
    """
    holder = {"state": state}
    wall_clock = wall_clock or SystemClock()
    sessions = CoordinatorSessions(clock=wall_clock, ttl=settings.session_ttl)
    limiter = RateLimiter(wall_clock)

    def current() -> AppState:
        return holder["state"]

    async def housekeeping_loop(every: float) -> None:
        while True:
            await asyncio.sleep(every)
            try:
                run_housekeeping(current().core)
            except Exception as error:  # noqa: BLE001 - one bad pass must not stop the timer
                logger.error("housekeeping failed: %s", type(error).__name__)

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        every = settings.housekeeping_seconds
        timer = asyncio.create_task(housekeeping_loop(every)) if every else None
        try:
            yield
        finally:
            stop_background_work(current())
            for task in (timer, current().run_task):
                if task is not None:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
            current().core.close()  # a clinic kept in a file is saved as it stands

    app = FastAPI(title="Hadir", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    # The last one added is the outermost: headers go on everything, including refusals.
    app.add_middleware(BodyLimit, max_bytes=settings.max_body_bytes)
    app.add_middleware(CatchUnexpected)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.allowed_origin],
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "Last-Event-ID"],
    )
    app.add_middleware(SecurityHeaders, https_only=settings.cookie_secure)

    # --- errors ----------------------------------------------------------------

    @app.exception_handler(ApiError)
    async def on_api_error(request: Request, error: ApiError) -> JSONResponse:
        return error_response(error.status, error.code)

    @app.exception_handler(DomainError)
    async def on_domain_error(request: Request, error: DomainError) -> JSONResponse:
        return error_response(STATUS_FOR.get(type(error), 422), error.code)

    @app.exception_handler(RequestValidationError)
    async def on_invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        # The default handler echoes the input back. A mistyped date of birth must not be.
        return error_response(422, "INVALID_REQUEST")

    @app.exception_handler(StarletteHTTPException)
    async def on_http_error(request: Request, error: StarletteHTTPException) -> JSONResponse:
        return error_response(error.status_code, HTTP_CODES.get(error.status_code, "ERROR"))

    def address(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    def throttle(bucket: str, key: str, limit: int) -> None:
        if not limiter.allow(f"{bucket}:{key}", limit):
            raise ApiError(429, "TOO_MANY_REQUESTS")

    # --- who is calling --------------------------------------------------------

    async def coordinator(request: Request) -> None:
        if not sessions.is_valid(request.cookies.get(SESSION_COOKIE)):
            raise ApiError(401, "NOT_LOGGED_IN")
        origin = request.headers.get("origin")
        if request.method != "GET" and origin is not None and not from_here(origin, request):
            raise ApiError(403, "CROSS_ORIGIN")

    def from_here(origin: str, request: Request) -> bool:
        """A write must come from the app's own pages: the configured frontend origin, or
        the very host this request was sent to (the API serving its own frontend)."""
        same_host = urlsplit(origin).netloc == request.headers.get("host")
        return origin == settings.allowed_origin or same_host

    async def patient(request: Request) -> str:
        """Resolve the bearer token to the one conversation it opens."""
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise ApiError(401, "NO_TOKEN")
        try:
            return current().core.tokens.resolve(token)
        except NotPermitted:
            raise ApiError(401, "BAD_TOKEN") from None

    # --- public ----------------------------------------------------------------

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/demo/join")
    async def join(body: JoinIn, request: Request) -> dict[str, Any]:
        """A live participant claims a reserved demo appointment and gets a chat link token."""
        throttle("join", address(request), settings.joins_per_minute)
        app_state = current()
        core = app_state.core
        if not settings.demo_join_code or not keys_match(body.code, settings.demo_join_code):
            raise ApiError(403, "BAD_JOIN_CODE")
        if app_state.demo_joins >= settings.demo_max_joins:
            raise ApiError(409, "NO_PLACES_LEFT")
        reserved = sorted(
            (
                a
                for a in core.appointments.where(lambda a: a.reserved_for_demo)
                if core.engagement.for_appointment(a.id) is None
            ),
            key=lambda a: DEMO_ORDER.index(a.type.value),
        )
        if not reserved:
            raise ApiError(409, "NO_PLACES_LEFT")

        # Claim the place before the first await, so two people cannot get the same one.
        appointment = reserved[0]
        first_name = _clean_first_name(body.first_name)
        birthday = _synthetic_birthday()
        core.directory.assign_demo_identity(appointment.patient_id, first_name, birthday)
        app_state.note_guest(appointment.patient_id, first_name)
        conversation = core.engagement.start_outreach(
            appointment.id, app_state.last_run_id or "demo"
        )
        token = core.tokens.issue(conversation.id)
        app_state.demo_joins += 1
        await app_state.runner.open(conversation.id)
        # The participant is shown the synthetic birthday so they can pass the identity
        # check, or fail it on purpose. It was made up a moment ago and belongs to nobody.
        return {"token": token, "first_name": first_name, "date_of_birth": birthday.isoformat()}

    # --- coordinator -----------------------------------------------------------

    @app.post("/api/coordinator/session", status_code=204)
    async def login(body: LoginIn, request: Request, response: Response) -> None:
        throttle("login", address(request), settings.logins_per_minute)
        if not keys_match(body.key, settings.coordinator_key):
            raise ApiError(401, "BAD_KEY")
        response.set_cookie(
            SESSION_COOKIE,
            sessions.open(),
            httponly=True,
            secure=settings.cookie_secure,
            samesite="strict",
            path="/api/coordinator",
            max_age=int(settings.session_ttl.total_seconds()),
        )

    @app.delete("/api/coordinator/session", status_code=204, dependencies=[Depends(coordinator)])
    async def logout(request: Request, response: Response) -> None:
        sessions.close(request.cookies.get(SESSION_COOKIE))
        response.delete_cookie(SESSION_COOKIE, path="/api/coordinator")

    @app.get("/api/coordinator/status", dependencies=[Depends(coordinator)])
    async def status() -> dict[str, Any]:
        """What the console needs when it opens: the day, what is real, and where the run is."""
        app_state = current()
        core = app_state.core
        run = {"run_id": app_state.last_run_id, "state": app_state.run_state}
        return {
            "clinic_name": core.config.clinic_name,
            "date": app_state.clinic_date.isoformat(),
            "clinic_time": core.clock.now().isoformat(),
            "scored_by": core.risk.scorer_name,
            "answered_by": app_state.agent_name,
            "guarded_by": app_state.guard_name,
            "patients_played_by": app_state.patients_played_by,
            "patients": _patients(app_state),
            "run": run if app_state.last_run_id else None,
            "live_join": {
                "enabled": bool(settings.demo_join_code),
                "used": app_state.demo_joins,
                "max": settings.demo_max_joins,
            },
            "events": len(core.log.all()),  # open the stream after this to get only what is new
        }

    @app.post("/api/coordinator/patients", dependencies=[Depends(coordinator)])
    async def choose_patients(body: PatientsIn) -> dict[str, Any]:
        """Choose who plays the patients of a run: scripted, or a model.

        Not while a run is in progress. Before a run, the choice is for that run. After
        one, it is for the run that follows the next demo reset: a run keeps the
        patients it started with.
        """
        app_state = current()
        if app_state.run_state in RUN_IN_PROGRESS:
            raise ApiError(409, "RUN_IN_PROGRESS")
        choices = app_state.patients_choices
        if body.choice not in choices or choices[body.choice] is not None:
            raise ApiError(409, "PATIENTS_NOT_AVAILABLE")
        app_state.choose_patients(body.choice)
        return _patients(app_state)

    async def run_in_background(app_state: AppState, plan: RunPlan, run_id: str) -> None:
        assert app_state.start_run is not None
        try:
            await app_state.start_run(plan, run_id)
            app_state.run_is("FINISHED")
        except Exception as error:  # noqa: BLE001 - a failed run is reported, not raised
            app_state.run_is("FAILED")
            logger.error("run %s failed: %s", run_id, type(error).__name__)

    @app.post("/api/coordinator/runs", dependencies=[Depends(coordinator)])
    async def start_run() -> dict[str, Any]:
        """Score the day, flag who is at risk, and start the conversations in the background."""
        app_state = current()
        if app_state.last_run_id is not None:
            raise ApiError(409, "RUN_ALREADY_STARTED")  # one run per reset
        run_id = new_id("run")
        core = app_state.core
        app_state.day_before({a.id: a.slot_id for a in core.appointments.all()})
        plan = core.prepare_run(app_state.clinic_date, run_id)
        if plan.blocked_by_quiet_hours:
            app_state.run_is("BLOCKED_BY_QUIET_HOURS")
        else:
            app_state.last_run_id = run_id
            app_state.run_is("FINISHED")
            if app_state.start_run is not None:
                app_state.run_is("RUNNING")
                app_state.run_task = asyncio.create_task(run_in_background(app_state, plan, run_id))
        return {
            "run_id": run_id,
            "state": app_state.run_state,
            "date": app_state.clinic_date.isoformat(),
            "scored_by": app_state.core.risk.scorer_name,
            "answered_by": app_state.agent_name,
            "guarded_by": app_state.guard_name,
            "patients_played_by": app_state.patients_played_by,
            "at_risk": len(plan.at_risk) + len(plan.reserved_for_demo),
            "to_contact": len(plan.to_contact),
            "reserved_for_demo": len(plan.reserved_for_demo),
            "blocked_by_quiet_hours": plan.blocked_by_quiet_hours,
        }

    @app.get("/api/coordinator/runs/{run_id}", dependencies=[Depends(coordinator)])
    async def run_status(run_id: str) -> dict[str, Any]:
        app_state = current()
        if run_id != app_state.last_run_id:
            raise ApiError(404, "NOT_FOUND")
        return {
            "run_id": run_id,
            "state": app_state.run_state,
            "ledger": _ledger(app_state, run_id),
        }

    @app.post("/api/coordinator/runs/{run_id}/pause", dependencies=[Depends(coordinator)])
    async def pause_run(run_id: str) -> dict[str, str]:
        """Hold a run where it is. Its simulated patients do nothing new and the clinic's
        clock stands still, so a hold or an offer keeps the time it had left. A turn of
        the agent that has started still finishes. A live participant can join and chat.
        """
        app_state = current()
        if run_id != app_state.last_run_id:
            raise ApiError(404, "NOT_FOUND")
        # A run whose task is over has finished, whatever it was a moment ago.
        task = app_state.run_task
        if app_state.run_state != "RUNNING" or task is None or task.done():
            raise ApiError(409, "RUN_NOT_RUNNING")
        app_state.run_is("PAUSED")
        return {"run_id": run_id, "state": app_state.run_state}

    @app.post("/api/coordinator/runs/{run_id}/resume", dependencies=[Depends(coordinator)])
    async def resume_run(run_id: str) -> dict[str, str]:
        """Let a paused run go on. Its patients answer what they were shown, and what
        happened meanwhile: a waitlist offer made during the pause is answered now."""
        app_state = current()
        if run_id != app_state.last_run_id:
            raise ApiError(404, "NOT_FOUND")
        if app_state.run_state != "PAUSED":
            raise ApiError(409, "RUN_NOT_PAUSED")
        app_state.run_is("RUNNING")
        return {"run_id": run_id, "state": app_state.run_state}

    @app.get("/api/coordinator/grid", dependencies=[Depends(coordinator)])
    async def grid(day: Annotated[date | None, Query(alias="date")] = None) -> dict[str, Any]:
        app_state = current()
        day = day or app_state.clinic_date
        cards = [
            {**asdict(card), "start": card.start.isoformat(), "end": card.end.isoformat()}
            for card in app_state.core.grid(day)
        ]
        return {"date": day.isoformat(), "cards": cards}

    @app.get("/api/coordinator/ledger", dependencies=[Depends(coordinator)])
    async def ledger(run_id: str | None = None) -> dict[str, Any]:
        return _ledger(current(), run_id)

    @app.get("/api/coordinator/conversations", dependencies=[Depends(coordinator)])
    async def conversations() -> dict[str, Any]:
        """Every conversation, newest first, so the console can open a trace from a slot.

        ``persona`` is set when a simulated patient is answering, and null for a live one.
        ``open_escalations`` is how many of its escalations still wait for a coordinator.
        """
        app_state = current()
        core = app_state.core
        waiting = Counter(escalation.conversation_id for escalation in core.escalations.open())
        rows = [
            {
                "id": c.id,
                "purpose": c.purpose.value,
                "status": c.status.value,
                "identity": c.identity.value,
                "outcome": c.outcome.value if c.outcome else None,
                "open_escalations": waiting[c.id],
                "patient_name": core.directory.display_name(c.patient_id),
                "slot_id": _slot_id(core, c),
                "persona": app_state.personas.get(c.id),
            }
            for c in reversed(core.conversations.all())
        ]
        return {"conversations": rows}

    @app.get(
        "/api/coordinator/conversations/{conversation_id}", dependencies=[Depends(coordinator)]
    )
    async def trace(conversation_id: str) -> dict[str, Any]:
        """The trace drawer: the conversation, every message, and every event about it."""
        app_state = current()
        core = app_state.core
        conversation = core.conversations.get(conversation_id)
        return {
            "conversation": {
                "id": conversation.id,
                "purpose": conversation.purpose.value,
                "status": conversation.status.value,
                "identity": conversation.identity.value,
                "language": conversation.language,
                "outcome": conversation.outcome.value if conversation.outcome else None,
                "open_escalations": len(core.escalations.open_for(conversation.id)),
                "patient_name": core.directory.display_name(conversation.patient_id),
                "slot_id": _slot_id(core, conversation),
                "persona": app_state.personas.get(conversation.id),
            },
            "messages": [message_view(m) for m in core.transcript.all(conversation.id)],
            "events": [
                event_view(seq, event)
                for seq, event in enumerate(core.log.all(), start=1)
                if event.conversation_id == conversation.id
            ],
        }

    @app.get("/api/coordinator/escalations", dependencies=[Depends(coordinator)])
    async def escalations() -> dict[str, Any]:
        app_state = current()
        cards = [
            app_state.core.coordinator.escalation_card(escalation.id)
            for escalation in app_state.core.escalations.open()
        ]
        return {"escalations": cards}

    @app.post(
        "/api/coordinator/escalations/{escalation_id}/resolve",
        dependencies=[Depends(coordinator)],
    )
    async def resolve(escalation_id: str, body: ResolveIn) -> dict[str, str]:
        escalation = current().core.coordinator.resolve(
            escalation_id,
            body.decision,
            note=body.note,
            resume_conversation=body.resume_conversation,
        )
        return {"escalation_id": escalation.id, "status": escalation.status.value}

    @app.post(
        "/api/coordinator/escalations/{escalation_id}/approve-cancellation",
        dependencies=[Depends(coordinator)],
    )
    async def approve_cancellation(escalation_id: str, body: NoteIn) -> dict[str, str]:
        current().core.coordinator.approve_cancellation(escalation_id, note=body.note)
        return {"escalation_id": escalation_id, "status": "APPROVED"}

    @app.post(
        "/api/coordinator/slots/{slot_id}/release-test", dependencies=[Depends(coordinator)]
    )
    async def release_test(slot_id: str) -> dict[str, str]:
        """The doctor says the visit in this slot needs no breathing test. The test's slot
        is freed and the waitlist is offered it."""
        app_state = current()
        return app_state.core.coordinator.release_test(slot_id, run_id=app_state.last_run_id)

    @app.post("/api/coordinator/demo/reset", status_code=204, dependencies=[Depends(coordinator)])
    async def reset() -> None:
        """Swap in a fresh clinic. Patient links from before the reset stop working."""
        old = current()
        if old.rebuild is None:
            raise ApiError(409, "RESET_NOT_CONFIGURED")
        stop_background_work(old)
        if old.run_task is not None:  # let the run that was cancelled finish stopping
            with contextlib.suppress(asyncio.CancelledError):
                await old.run_task
        # A clinic kept in a file lets go of it here, and the new clinic starts the file
        # over. Whatever the old clinic still does stays in memory.
        old.core.close()
        holder["state"] = old.rebuild()
        for wake in list(old.stream_wakers):
            wake.set()  # each open stream tells its console to start again, then ends

    @app.get("/api/coordinator/demo/join-link", dependencies=[Depends(coordinator)])
    async def join_link() -> dict[str, Any]:
        """Where a live participant joins. The console draws it as a QR code.

        The join code is in the link, so only a signed-in coordinator is given it.
        """
        code = settings.demo_join_code
        return {
            "enabled": code is not None,
            "path": f"/join?code={quote(code, safe='')}" if code else None,
            "base_url": settings.app_base_url if code else None,
        }

    @app.get("/api/coordinator/events/stream", dependencies=[Depends(coordinator)])
    async def stream(request: Request, after: int = 0, limit: int | None = None) -> Response:
        last_seen = request.headers.get("last-event-id", "")
        if last_seen.isdigit():  # a browser reconnecting says where it got to
            after = int(last_seen)
        events = event_stream(
            current,
            after=after,
            limit=limit,
            heartbeat_seconds=settings.stream_heartbeat_seconds,
        )
        return StreamingResponse(
            events, media_type="text/event-stream", headers={"X-Accel-Buffering": "no"}
        )

    # --- patient ---------------------------------------------------------------

    def patient_view(conversation_id: str, after: int = 0) -> dict[str, Any]:
        core = current().core
        conversation = core.conversations.get(conversation_id)
        return {
            "status": conversation.status.value,
            "identity": conversation.identity.value,
            "language": conversation.language,
            "messages": [
                message_view(m) for m in core.transcript.for_patient(conversation.id, after)
            ],
            "pending_card": core.patient.pending_card(conversation.id),
            # The patient's own visit, for their own screen. Nothing until they are verified.
            "visit": core.engagement.visit_for_patient(conversation.id),
            # Short answers to offer as buttons. A tap is sent as an ordinary message.
            "suggestions": core.engagement.suggested_replies(conversation.id),
        }

    @app.get("/api/patient/conversation")
    async def conversation(conversation_id: str = Depends(patient)) -> dict[str, Any]:
        view = patient_view(conversation_id)
        view["clinic_name"] = current().core.config.clinic_name
        return view

    @app.get("/api/patient/messages")
    async def messages(after: int = 0, conversation_id: str = Depends(patient)) -> dict[str, Any]:
        return patient_view(conversation_id, after)

    @app.post("/api/patient/messages")
    async def send(body: MessageIn, conversation_id: str = Depends(patient)) -> dict[str, Any]:
        if len(body.text) > settings.max_message_chars:
            raise ApiError(413, "MESSAGE_TOO_LONG")
        if not body.text.strip():
            raise ApiError(422, "EMPTY_MESSAGE")
        throttle("messages", conversation_id, settings.messages_per_minute)
        app_state = current()
        before = _last_seq(app_state, conversation_id)
        await app_state.runner.on_patient_message(conversation_id, body.text)
        return patient_view(conversation_id, before)

    @app.post("/api/patient/identity")
    async def identity(
        body: IdentityIn, request: Request, conversation_id: str = Depends(patient)
    ) -> dict[str, Any]:
        throttle("identity", address(request), settings.identity_attempts_per_minute)
        app_state = current()
        before = _last_seq(app_state, conversation_id)
        await app_state.runner.on_identity_submitted(conversation_id, body.date_of_birth)
        return patient_view(conversation_id, before)

    @app.post("/api/patient/acknowledge")
    async def acknowledge(
        body: AcknowledgeIn, conversation_id: str = Depends(patient)
    ) -> dict[str, Any]:
        app_state = current()
        before = _last_seq(app_state, conversation_id)
        await app_state.runner.on_acknowledgement(conversation_id, body.choice)
        return patient_view(conversation_id, before)

    # The built frontend, when there is one, is served last so that it never shadows a route.
    if settings.static_dir is not None:
        if settings.static_dir.is_dir():
            app.mount("/", SpaFiles(settings.static_dir), name="frontend")
        else:
            logger.warning("STATIC_DIR is not a folder, so no screens are served: build them first")

    return app


# --- helpers ---------------------------------------------------------------------


def _ledger(app_state: AppState, run_id: str | None) -> dict[str, Any]:
    """The ledger from the event log, plus one figure the log cannot give.

    "AED protected" needs to know who would have attended. Only a simulation knows
    that, so the figure exists only while simulated patients answer a run, and it is
    None otherwise. A live participant's visit is never in it.
    """
    ledger = asdict(app_state.core.ledger(run_id))
    ledger["protected_aed_simulated"] = None
    if app_state.personas and app_state.slots_before:
        truth = read_day(
            app_state.core,
            app_state.clinic_date,
            app_state.slots_before,
            app_state.personas,
            DEFAULT_SEED,
        )
        ledger["protected_aed_simulated"] = value_of(truth).protected_aed
    return ledger


def _patients(app_state: AppState) -> dict[str, Any]:
    """Who plays a run's patients, and what the coordinator may choose instead.

    With no simulator there is no choice. A way that cannot be chosen here says why,
    naming the setting that is missing and never a setting's value.
    """
    choices = [
        {
            "value": value,
            "label": PATIENTS_LABELS[value],
            "available": why_not is None,
            "why_not": why_not,
        }
        for value, why_not in app_state.patients_choices.items()
    ]
    return {
        "choice": app_state.patients_choice,
        "can_change": bool(choices) and app_state.run_state not in RUN_IN_PROGRESS,
        "choices": choices,
    }


def _slot_id(core: Core, conversation: Any) -> str | None:
    """The slot a conversation is about: the appointment's, or the one on offer."""
    if conversation.appointment_id:
        return core.scheduling.appointment(conversation.appointment_id).slot_id
    if conversation.offer_id:
        return core.backfill.offer(conversation.offer_id).slot_id
    return None


def _last_seq(app_state: AppState, conversation_id: str) -> int:
    messages = app_state.core.transcript.all(conversation_id)
    return messages[-1].seq if messages else 0


def _clean_first_name(raw: str) -> str:
    """One word of letters, at most 20 long. Anything else becomes "Guest".

    The name is shown to the model, so it must not be able to carry an instruction.
    """
    word = raw.strip().split(" ")[0] if raw.strip() else ""
    return word[:20] if word.isalpha() else "Guest"


def _synthetic_birthday() -> date:
    """A made-up date of birth for a demo participant. Not derived from anything real."""
    return date(1970 + secrets.randbelow(30), 1 + secrets.randbelow(12), 1 + secrets.randbelow(28))
