"""Vercel Python serverless adapter for the FastAPI app in ``app/main.py``.

Vercel invokes ``handler(request)`` for every request routed here. This adapter
reconstructs an ASGI scope from the Vercel request and runs the existing FastAPI
app so that routes, Pydantic validation, static UI, and lazy model loading all
keep working unchanged.

Adaptations for Vercel (already in the codebase):
- ``train_all.py`` writes model artifacts to ``/tmp/artifacts`` when the
  ``VERCEL`` env var is set (Vercel's filesystem is read-only except /tmp).
- Models load lazily on the first request (serverless hosts may not run
  startup/lifespan events).
- ``.vercelignore`` keeps tests, Docker and Render files out of the bundle.

Notes:
- Cold start: the first request after idle time trains the models into /tmp,
  so it is slower. Keep the bundle small; the Python deps are already near
  Vercel's ~500 MB limit.
- If Vercel's Python request/response shape changes, adjust ``_to_scope`` and
  the return value of ``handler`` accordingly.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.main import app  # noqa: E402


def _to_scope(request):
    """Best-effort: build an ASGI scope from a Vercel request object."""
    method = getattr(request, "method", "GET") or "GET"
    url = getattr(request, "url", "") or ""
    path = url.split("?", 1)[0] if url else "/"
    query = url.split("?", 1)[1] if "?" in url else ""

    headers = []
    raw_headers = getattr(request, "headers", {}) or {}
    for key, value in raw_headers.items():
        headers.append([str(key).lower().encode("latin-1"), str(value).encode("latin-1")])

    body = b""
    raw_body = getattr(request, "body", b"") or b""
    if isinstance(raw_body, str):
        body = raw_body.encode("utf-8")
    elif isinstance(raw_body, (bytes, bytearray)):
        body = bytes(raw_body)

    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "https",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": query.encode("utf-8"),
        "root_path": "",
        "headers": headers,
        "client": ["127.0.0.1", 0],
        "server": ["vercel", 443],
    }


async def _run_app(scope):
    """Run the ASGI app against a scope and capture the response."""
    messages = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        messages.append(message)

    await app(scope, receive, send)

    status = 200
    response_headers = []
    body = b""
    for message in messages:
        if message["type"] == "http.response.start":
            status = message.get("status", 200)
            response_headers = [
                (k.decode("latin-1"), v.decode("latin-1"))
                for k, v in message.get("headers", [])
            ]
        elif message["type"] == "http.response.body":
            body += message.get("body", b"")

    return status, response_headers, body


def handler(request):
    """Vercel entrypoint."""
    import anyio

    scope = _to_scope(request)
    status, headers, body = anyio.run(_run_app, scope)

    out_headers = {"content-type": "application/json"}
    for key, value in headers:
        out_headers[key] = value

    return {
        "statusCode": status,
        "headers": out_headers,
        "body": body.decode("utf-8", errors="replace"),
        "isBase64Encoded": False,
    }
