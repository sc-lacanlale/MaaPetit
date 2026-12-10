"""Bearer-token and Host checks in front of the streamable HTTP app.

The SDK's own DNS-rebinding guard only accepts the bind address, which would
reject requests forwarded by a Cloudflare quick tunnel. This middleware keeps
the guard (an explicit Host allow-list) and adds the token check.
"""
from __future__ import annotations

import hmac
import json
from urllib.parse import parse_qs

LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
DEFAULT_PUBLIC_SUFFIXES = (".trycloudflare.com",)
HEALTH_PATH = "/healthz"


def host_name(header: str) -> str:
    value = (header or "").strip().lower()
    if value.startswith("["):
        end = value.find("]")
        return value[1:end] if end > 0 else value
    if value.count(":") == 1:
        return value.split(":", 1)[0]
    return value


def host_allowed(header: str, public_hosts: tuple[str, ...] = ()) -> bool:
    name = host_name(header)
    if not name:
        return False
    if name in LOCAL_HOSTS:
        return True
    for suffix in DEFAULT_PUBLIC_SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix):
            return True
    for pattern in public_hosts:
        pattern = pattern.strip().lower()
        if not pattern:
            continue
        if pattern.startswith("*."):
            if name.endswith(pattern[1:]) and len(name) > len(pattern) - 1:
                return True
        elif name == pattern:
            return True
    return False


class BearerAuthMiddleware:
    def __init__(self, app, token: str, *, public_hosts: tuple[str, ...] = (), allow_query_token: bool = False,
                 no_get_stream_path: str | None = None):
        """``no_get_stream_path``: answer GET there with 405 (no standalone SSE stream), which
        streamable HTTP allows; Cloudflare quick tunnels buffer SSE, so such a stream would never deliver."""
        if not token:
            raise ValueError("A bearer token is required.")
        self.app = app
        self._token = token.encode("utf-8")
        self.public_hosts = tuple(public_hosts)
        self.allow_query_token = allow_query_token
        self.no_get_stream_path = no_get_stream_path

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers = {key.decode("latin-1").lower(): value.decode("latin-1") for key, value in scope.get("headers", [])}
        if not host_allowed(headers.get("host", ""), self.public_hosts):
            await _reply(send, 421, {"error": "host not allowed"})
            return
        if scope.get("path") == HEALTH_PATH and scope.get("method", "GET") == "GET":
            await _reply(send, 200, {"ok": True})
            return
        if not self._authorized(scope, headers):
            await _reply(send, 401, {"error": "missing or invalid bearer token"}, {"www-authenticate": "Bearer"})
            return
        if (self.no_get_stream_path and scope.get("method") == "GET"
                and scope.get("path", "").rstrip("/") == self.no_get_stream_path.rstrip("/")):
            await _reply(send, 405, {"error": "no standalone SSE stream; responses are JSON"}, {"allow": "POST, DELETE"})
            return
        await self.app(scope, receive, send)

    def _authorized(self, scope, headers: dict[str, str]) -> bool:
        presented = ""
        auth = headers.get("authorization", "")
        if auth[:7].lower() == "bearer ":
            presented = auth[7:].strip()
        elif self.allow_query_token:
            query = parse_qs((scope.get("query_string") or b"").decode("latin-1"))
            presented = (query.get("token") or [""])[0]
        return bool(presented) and hmac.compare_digest(presented.encode("utf-8"), self._token)


async def _reply(send, status: int, body: dict, extra: dict[str, str] | None = None) -> None:
    payload = json.dumps(body).encode("utf-8")
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(payload)).encode())]
    for key, value in (extra or {}).items():
        headers.append((key.encode("latin-1"), value.encode("latin-1")))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": payload})
