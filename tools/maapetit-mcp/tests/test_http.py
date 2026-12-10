"""End to end over streamable HTTP: uvicorn on a random loopback port, bearer token, real MCP client."""
from __future__ import annotations

import asyncio
import json
import shutil
import socket
import threading
import time
import unittest

from _support import make_app, make_root

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client
import uvicorn

from maapetit_mcp.server import MCP_PATH, http_app
from maapetit_mcp.settings import Settings

TOKEN = "e2e-" + "k" * 40


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


INITIALIZE = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}}
HEADERS = {"authorization": f"Bearer {TOKEN}", "accept": "application/json, text/event-stream"}


async def client_round_trip(url: str):
    http = create_mcp_http_client(headers={"Authorization": f"Bearer {TOKEN}"})
    async with http:
        async with Client(streamable_http_client(url, http_client=http)) as client:
            tools = {tool.name for tool in (await client.list_tools()).tools}
            tracker = await client.call_tool("read_quest_tracker", {})
            key = await client.call_tool("press_key", {"key": "F"})
            shot = await client.call_tool("screenshot", {"scale": 0.25})
            return tools, tracker, key, shot


class HttpEndToEndTests(unittest.TestCase):
    sse = False

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = make_root()
        cls.app, cls.server, cls.backend = make_app(cls.root)
        cls.port = free_port()
        asgi = http_app(cls.server, Settings(root=cls.root, port=cls.port, sse=cls.sse), TOKEN)
        cls.uvicorn = uvicorn.Server(uvicorn.Config(asgi, host="127.0.0.1", port=cls.port, log_level="warning"))
        cls.thread = threading.Thread(target=cls.uvicorn.run, daemon=True)
        cls.thread.start()
        deadline = time.monotonic() + 15
        while not cls.uvicorn.started and time.monotonic() < deadline:
            time.sleep(0.05)
        if not cls.uvicorn.started:
            raise RuntimeError("uvicorn did not start")
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.uvicorn.should_exit = True
        cls.thread.join(timeout=10)
        cls.app.close()
        shutil.rmtree(cls.root, ignore_errors=True)

    def test_health_and_auth_errors(self) -> None:
        self.assertEqual(httpx2.get(self.base + "/healthz").status_code, 200)
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        missing = httpx2.post(self.base + MCP_PATH, json=body)
        self.assertEqual(missing.status_code, 401)
        self.assertEqual(missing.headers["www-authenticate"], "Bearer")
        wrong = httpx2.post(self.base + MCP_PATH, json=body, headers={"authorization": "Bearer nope"})
        self.assertEqual(wrong.status_code, 401)
        rebound = httpx2.post(self.base + MCP_PATH, json=body,
                              headers={"authorization": f"Bearer {TOKEN}", "host": "attacker.example"})
        self.assertEqual(rebound.status_code, 421)

    def test_mcp_client_with_token(self) -> None:
        tools, tracker, key, shot = asyncio.run(client_round_trip(self.base + MCP_PATH))
        self.assertIn("get_state", tools)
        self.assertFalse(tracker.is_error)
        self.assertEqual(json.loads(tracker.content[0].text)["neighbor"], "Mobai")
        self.assertEqual(json.loads(key.content[0].text)["code"], 70)
        self.assertEqual(self.backend.sent[-1], ("key", 70, "tap"))
        self.assertEqual([block.type for block in shot.content], ["image", "text"])

    def test_tunnel_host_is_accepted(self) -> None:
        reply = httpx2.get(self.base + "/healthz", headers={"host": "quiet-river.trycloudflare.com"})
        self.assertEqual(reply.status_code, 200)

    def test_default_responses_avoid_sse(self) -> None:
        reply = httpx2.post(self.base + MCP_PATH, json=INITIALIZE, headers=HEADERS)
        self.assertEqual(reply.status_code, 200)
        self.assertTrue(reply.headers["content-type"].startswith("application/json"))
        self.assertEqual(reply.json()["result"]["serverInfo"]["name"], "maapetit")
        stream = httpx2.get(self.base + MCP_PATH, headers=HEADERS)
        self.assertEqual(stream.status_code, 405)
        self.assertEqual(stream.headers["allow"], "POST, DELETE")


class HttpSseTests(HttpEndToEndTests):
    """--sse: the SDK's default streaming responses still work for direct or named-tunnel use."""

    sse = True

    def test_default_responses_avoid_sse(self) -> None:
        reply = httpx2.post(self.base + MCP_PATH, json=INITIALIZE, headers=HEADERS)
        self.assertTrue(reply.headers["content-type"].startswith("text/event-stream"))


if __name__ == "__main__":
    unittest.main()
