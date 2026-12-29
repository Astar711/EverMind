"""Standalone ASGI app for a user-provisioned VM. No database or model client."""

import base64
import hmac
import json
import os
from threading import BoundedSemaphore

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .remote import MAX_BODY, ROUTE, _credential
from .runtime import _execute


def create_app() -> Starlette:
    """Read a dedicated deployment secret once. A missing token prevents startup."""
    credential = _credential(os.environ.get("EVERMIND_WORKER_TOKEN", "")).encode("ascii")
    capacity = BoundedSemaphore(1)

    async def compute(request: Request) -> JSONResponse:
        if request.url.scheme != "https" or not hmac.compare_digest(
            request.headers.get("authorization", "").encode("latin-1"), credential
        ):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        if request.headers.get("content-type") != "application/json" or request.url.query:
            return JSONResponse({"error": "bad_request"}, status_code=400)
        data = bytearray()
        async for part in request.stream():
            if len(data) + len(part) > MAX_BODY:
                return JSONResponse({"error": "too_large"}, status_code=413)
            data.extend(part)
        if not capacity.acquire(blocking=False):
            return JSONResponse({"error": "busy"}, status_code=429)
        try:
            job = json.loads(data)
            if not isinstance(job, dict) or set(job) != {"module", "function", "args"}:
                raise ValueError
            binary = base64.b64decode(job["module"], validate=True)
            answer = await run_in_threadpool(_execute, binary, job["args"], job["function"])
        except (ValueError, TypeError, OverflowError, RecursionError):
            return JSONResponse({"error": "invalid_job"}, status_code=422)
        finally:
            capacity.release()
        return JSONResponse({"result": answer}, headers={"Cache-Control": "no-store"})

    return Starlette(routes=[Route(ROUTE, compute, methods=["POST"])])
