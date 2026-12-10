"""Plain ASGI middleware: response headers, request size, unexpected errors.

Written as plain ASGI classes (not ``BaseHTTPMiddleware``) so that the long-lived
event stream passes through untouched.
"""

from __future__ import annotations

import logging
import traceback

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)

COMMON_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}
# API responses are data: nothing in them may be rendered or cached.
API_HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
}
# The built frontend: its own files only. No inline scripts, no other hosts.
FRONTEND_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
        "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    ),
}
HSTS = {"Strict-Transport-Security": "max-age=31536000"}


def error_response(status: int, code: str) -> JSONResponse:
    """Errors carry a code and nothing else: no message, no input, no stack trace."""
    return JSONResponse({"error": code}, status_code=status)


def is_api_path(path: str) -> bool:
    return path == "/healthz" or path == "/api" or path.startswith("/api/")


class SecurityHeaders:
    """Sets the security headers on every response, whatever produced it."""

    def __init__(self, app: ASGIApp, *, https_only: bool) -> None:
        self._app = app
        self._https_only = https_only

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        wanted = {
            **COMMON_HEADERS,
            **(API_HEADERS if is_api_path(scope["path"]) else FRONTEND_HEADERS),
            **(HSTS if self._https_only else {}),
        }

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in wanted.items():
                    headers[name] = value
            await send(message)

        await self._app(scope, receive, send_with_headers)


class BodyLimit:
    """Refuses a request body that is too large before any of it is read.

    A body with no declared length (chunked) is refused too, because its size
    could not be checked up front.
    """

    def __init__(self, app: ASGIApp, *, max_bytes: int) -> None:
        self._app = app
        self._max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = Headers(scope=scope)
            declared = headers.get("content-length", "0")
            refusal = None
            if "transfer-encoding" in headers:
                refusal = error_response(411, "LENGTH_REQUIRED")
            elif not declared.isdigit():
                refusal = error_response(400, "INVALID_REQUEST")
            elif int(declared) > self._max_bytes:
                refusal = error_response(413, "TOO_LARGE")
            if refusal is not None:
                await refusal(scope, receive, send)
                return
        await self._app(scope, receive, send)


class CatchUnexpected:
    """Answers an unexpected error with a bare 500.

    The log gets the error type and where it happened, but not the error's
    message: a message can quote the data that caused it.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        started = False

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self._app(scope, receive, tracking_send)
        except Exception as error:
            logger.error(
                "unhandled %s on %s %s\n%s",
                type(error).__name__,
                scope["method"],
                scope["path"],
                "".join(traceback.format_tb(error.__traceback__)),
            )
            if started:
                raise
            await error_response(500, "INTERNAL")(scope, receive, send)
