"""Serving the built frontend from the same origin as the API."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from starlette.exceptions import HTTPException
from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope


class SpaFiles(StaticFiles):
    """Static files, with ``index.html`` for unknown pages so client-side routes work.

    A missing file (anything with an extension) and anything under ``/api`` stay
    a 404: an API mistake must never be answered with a web page.
    """

    def __init__(self, directory: Path) -> None:
        super().__init__(directory=directory, html=True)

    async def get_response(self, path: str, scope: Scope) -> Response:
        route = PurePosixPath(path.replace("\\", "/"))
        if route.parts[:1] == ("api",):
            raise HTTPException(status_code=404)
        try:
            return await super().get_response(path, scope)
        except HTTPException as error:
            if error.status_code != 404 or route.suffix:
                raise
            return await super().get_response("index.html", scope)
