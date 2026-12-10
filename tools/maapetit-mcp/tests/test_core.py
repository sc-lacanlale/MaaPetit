"""Auth, token, controller config, input log, logs, and recorder helpers."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace
import unittest

from _support import REPO, TOOL_DIR, fixture_frame

from maa.define import MaaWin32InputMethodEnum, MaaWin32ScreencapMethodEnum

from maapetit_mcp.__main__ import parse_args
from maapetit_mcp.auth import BearerAuthMiddleware, host_allowed, host_name
from maapetit_mcp.backend import BackendError, BackendManager, InputLog, ReplayBackend, controller_spec, load_interface, window_matches
from maapetit_mcp.logs import FileFollower, filter_lines, parse_maafw_event, safe_child, tail_lines
from maapetit_mcp.datamine import Datamine
from maapetit_mcp.settings import (
    DATAMINE_ENV,
    TOKEN_ENV,
    datamine_candidates,
    find_datamine,
    is_loopback,
    load_or_create_token,
)

TOKEN = "t" * 32


async def _inner_app(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"inner"})


def asgi(middleware, path="/mcp", headers=None, query=b"", scope_type="http", method="POST"):
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(message):
        sent.append(message)

    scope = {"type": scope_type, "path": path, "method": method, "query_string": query,
             "headers": [(key.encode(), value.encode()) for key, value in (headers or {}).items()]}
    asyncio.run(middleware(scope, receive, send))
    return sent


class AuthTests(unittest.TestCase):
    def setUp(self) -> None:
        self.middleware = BearerAuthMiddleware(_inner_app, TOKEN, public_hosts=("mcp.example.com", "*.tunnel.dev"))

    def status(self, **kwargs) -> int:
        return self.asgi(**kwargs)[0]["status"]

    def asgi(self, **kwargs):
        return asgi(self.middleware, **kwargs)

    def test_host_parsing_and_allow_list(self) -> None:
        self.assertEqual(host_name("127.0.0.1:8765"), "127.0.0.1")
        self.assertEqual(host_name("[::1]:8765"), "::1")
        self.assertEqual(host_name("Foo-Bar.TryCloudflare.com"), "foo-bar.trycloudflare.com")
        self.assertTrue(host_allowed("localhost:8765"))
        self.assertTrue(host_allowed("happy-cat.trycloudflare.com"))
        self.assertFalse(host_allowed("trycloudflare.com"))
        self.assertFalse(host_allowed("evil.com"))
        self.assertFalse(host_allowed("trycloudflare.com.evil.com"))
        self.assertFalse(host_allowed(""))
        self.assertTrue(host_allowed("a.tunnel.dev", ("*.tunnel.dev",)))
        self.assertFalse(host_allowed("tunnel.dev", ("*.tunnel.dev",)))
        self.assertTrue(host_allowed("mcp.example.com", ("mcp.example.com",)))

    def test_token_required(self) -> None:
        self.assertEqual(self.status(headers={"host": "127.0.0.1:8765"}), 401)
        self.assertEqual(self.status(headers={"host": "127.0.0.1:8765", "authorization": "Bearer wrong"}), 401)
        reply = self.asgi(headers={"host": "127.0.0.1", "authorization": "Basic " + TOKEN})
        self.assertEqual(reply[0]["status"], 401)
        self.assertIn((b"www-authenticate", b"Bearer"), reply[0]["headers"])
        ok = self.asgi(headers={"host": "x.trycloudflare.com", "authorization": "bearer " + TOKEN})
        self.assertEqual(ok[1]["body"], b"inner")

    def test_host_checked_before_token(self) -> None:
        self.assertEqual(self.status(headers={"host": "evil.com", "authorization": "Bearer " + TOKEN}), 421)
        self.assertEqual(self.status(headers={"host": "a.tunnel.dev", "authorization": "Bearer " + TOKEN}), 200)

    def test_health_needs_no_token_but_a_good_host(self) -> None:
        self.assertEqual(self.status(path="/healthz", method="GET", headers={"host": "localhost"}), 200)
        self.assertEqual(self.status(path="/healthz", method="GET", headers={"host": "evil.com"}), 421)

    def test_query_token_only_when_enabled(self) -> None:
        query = f"token={TOKEN}".encode()
        self.assertEqual(self.status(headers={"host": "localhost"}, query=query), 401)
        loose = BearerAuthMiddleware(_inner_app, TOKEN, allow_query_token=True)
        self.assertEqual(asgi(loose, headers={"host": "localhost"}, query=query)[0]["status"], 200)

    def test_get_stream_refused_only_when_configured(self) -> None:
        json_only = BearerAuthMiddleware(_inner_app, TOKEN, no_get_stream_path="/mcp")
        auth = {"host": "localhost", "authorization": "Bearer " + TOKEN}
        self.assertEqual(asgi(json_only, method="GET", headers=auth)[0]["status"], 405)
        self.assertEqual(asgi(json_only, method="POST", headers=auth)[0]["status"], 200)
        self.assertEqual(asgi(json_only, method="GET", headers={"host": "localhost"})[0]["status"], 401)
        self.assertEqual(self.status(method="GET", headers=auth), 200)

    def test_websocket_and_lifespan(self) -> None:
        self.assertEqual(self.asgi(scope_type="websocket")[0]["type"], "websocket.close")
        self.assertEqual(self.asgi(scope_type="lifespan")[1]["body"], b"inner")
        with self.assertRaises(ValueError):
            BearerAuthMiddleware(_inner_app, "")


class SettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_token_file_created_once_then_reused(self) -> None:
        path = self.dir / "debug" / "mcp" / "token.txt"
        token, source = load_or_create_token(path, environ={})
        self.assertEqual(source, "created")
        self.assertGreaterEqual(len(token), 32)
        self.assertEqual(load_or_create_token(path, environ={}), (token, "file"))
        if os.name != "nt":
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_env_token_wins_and_must_be_long(self) -> None:
        path = self.dir / "token.txt"
        self.assertEqual(load_or_create_token(path, environ={TOKEN_ENV: TOKEN}), (TOKEN, "env"))
        self.assertFalse(path.exists())
        with self.assertRaises(ValueError):
            load_or_create_token(path, environ={TOKEN_ENV: "short"})

    def test_token_file_with_bom_is_read(self) -> None:
        path = self.dir / "token.txt"
        path.write_bytes(b"\xef\xbb\xbf" + b"a" * 20 + b"\r\n")
        self.assertEqual(load_or_create_token(path, environ={}), ("a" * 20, "file"))

    def test_datamine_is_found_in_any_known_place(self) -> None:
        root = self.dir / "MaaPetit"
        candidates = datamine_candidates(root, None, environ={})
        self.assertEqual(candidates[0], root / "data" / "CozyGameData")
        self.assertIn(root / "CozyGameData", candidates)
        self.assertEqual(find_datamine(candidates), root / "data" / "CozyGameData")
        elsewhere = self.dir / "dump"
        (elsewhere / "TextMap").mkdir(parents=True)
        (elsewhere / "TextMap" / "TextMapEN.json").write_text("{}", encoding="utf-8")
        candidates = datamine_candidates(root, None, environ={DATAMINE_ENV: str(elsewhere)})
        self.assertEqual(find_datamine(candidates), elsewhere)
        override = self.dir / "override"
        self.assertEqual(datamine_candidates(root, override, environ={})[0], override)

    def test_missing_datamine_explains_itself(self) -> None:
        root = self.dir / "MaaPetit"
        candidates = datamine_candidates(root, None, environ={})
        mine = Datamine(find_datamine(candidates), root / "resource" / "data" / "neighbor_names.json", candidates)
        info = mine.info()
        self.assertFalse(info["available"])
        self.assertEqual(info["searched"][0], str(root / "data" / "CozyGameData"))
        self.assertIn("TextMap/TextMapEN.json", info["hint"])
        self.assertIn(DATAMINE_ENV, info["hint"])
        self.assertIn("looked in", mine.lookup_quest("Talk to Mobai")["error"])

    def test_loopback_only(self) -> None:
        self.assertTrue(is_loopback("127.0.0.1"))
        self.assertTrue(is_loopback("::1"))
        self.assertTrue(is_loopback("localhost"))
        self.assertFalse(is_loopback("0.0.0.0"))
        self.assertFalse(is_loopback("192.168.1.5"))

    def test_cli_arguments(self) -> None:
        settings, args = parse_args(["--root", str(REPO), "--port", "9000", "--game-dir", "D:/Games/Petit",
                                     "--public-host", "mcp.example.com", "--record", "--jpeg-every", "2"])
        self.assertEqual(settings.port, 9000)
        self.assertEqual(settings.game_dirs, [Path("D:/Games/Petit")])
        self.assertEqual(settings.public_hosts, ["mcp.example.com"])
        self.assertTrue(settings.record)
        self.assertEqual(settings.jpeg_every_s, 2.0)
        self.assertEqual(settings.paths.token_file, REPO / "debug" / "mcp" / "token.txt")
        self.assertFalse(args.print_token)


class RequirementsTests(unittest.TestCase):
    def test_runtime_pins_match_the_repository(self) -> None:
        def pins(path: Path) -> set[str]:
            lines = path.read_text(encoding="utf-8").splitlines()
            return {line.strip() for line in lines if "==" in line and not line.lstrip().startswith("#")}

        self.assertEqual(pins(TOOL_DIR / "requirements.txt"), pins(REPO / "requirements.txt"))


class BackendTests(unittest.TestCase):
    def test_controller_matches_interface_json(self) -> None:
        spec = controller_spec(load_interface(REPO / "interface.json"))
        expected = (MaaWin32ScreencapMethodEnum.FramePool | MaaWin32ScreencapMethodEnum.DXGI_DesktopDup_Window
                    | MaaWin32ScreencapMethodEnum.ScreenDC | MaaWin32ScreencapMethodEnum.PrintWindow)
        self.assertEqual(spec.screencap, int(expected))
        self.assertEqual(spec.mouse, int(MaaWin32InputMethodEnum.Seize))
        self.assertEqual(spec.keyboard, int(MaaWin32InputMethodEnum.Seize))
        self.assertEqual(spec.short_side, 720)
        self.assertEqual(spec.describe()["screencap"], "FramePool")
        with self.assertRaises(BackendError):
            controller_spec(load_interface(REPO / "interface.json"), "nope")

    def test_window_matching(self) -> None:
        spec = controller_spec(load_interface(REPO / "interface.json"))
        window = SimpleNamespace(class_name="UnityWndClass", window_name="Petit Planet")
        self.assertTrue(window_matches(window, spec))
        self.assertTrue(window_matches(SimpleNamespace(class_name="UnityWndClass", window_name="星布谷地"), spec))
        self.assertFalse(window_matches(SimpleNamespace(class_name="Chrome_WidgetWin_1", window_name="Petit Planet"), spec))
        self.assertFalse(window_matches(SimpleNamespace(class_name="UnityWndClass", window_name="Genshin Impact"), spec))

    def test_input_log_ring_and_since(self) -> None:
        log = InputLog(size=3)
        events = []
        for index in range(5):
            events.append(log.add("key", True, key=str(index)))
            time.sleep(0.002)
        self.assertEqual([item["key"] for item in log.recent(10)], ["2", "3", "4"])
        self.assertEqual([item["key"] for item in log.recent(10, since=events[2].t)], ["3", "4"])
        self.assertEqual(log.recent(0), [])

    def test_replay_backend_and_limits(self) -> None:
        backend = ReplayBackend([fixture_frame()[:360, :640]])
        self.assertEqual(backend.capture().shape[:2], (720, 1280))
        backend.turn_camera_px(0, 700)
        self.assertEqual(backend.sent, [("relative", 0, 300), ("relative", 0, 300), ("relative", 0, 100)])
        with self.assertRaises(ValueError):
            backend.press_key(70, action="smash")
        backend.press_key(70, action="hold", hold_ms=-50)
        self.assertEqual(backend.inputs.recent(1)[0]["hold_ms"], 0)
        backend.swipe(0, 0, 10, 10, duration_ms=10**9)
        self.assertEqual(backend.sent[-1][-1], 10000)

    def test_manager_is_lazy_and_reports_errors(self) -> None:
        calls = []

        def factory():
            calls.append(1)
            raise BackendError("Petit Planet window not found")

        manager = BackendManager(factory)
        self.assertEqual(calls, [])
        self.assertIsNone(manager.peek())
        with self.assertRaises(BackendError):
            manager.get()
        self.assertIn("not found", manager.status()["error"])


class LogHelperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_tail_reads_only_the_end(self) -> None:
        path = self.dir / "big.log"
        path.write_text("".join(f"line {index}\n" for index in range(20000)), encoding="utf-8")
        self.assertEqual(tail_lines(path, 3), ["line 19997", "line 19998", "line 19999"])
        self.assertEqual(tail_lines(self.dir / "missing.log", 3), [])

    def test_filters(self) -> None:
        lines = ["2026-12-10 10:00:00 DEBUG [a] x", "2026-12-10 10:00:00 INFO  [a] Map", "[ERR] boom",
                 '{"action":"log","message":"warn: tracker empty"}']
        self.assertEqual(filter_lines(lines, min_level="error"), ["[ERR] boom"])
        self.assertEqual(filter_lines(lines, contains="map"), ["2026-12-10 10:00:00 INFO  [a] Map"])
        self.assertEqual(filter_lines(lines, regex=r"^\["), ["[ERR] boom"])
        with self.assertRaises(ValueError):
            filter_lines(lines, regex="(")

    def test_follower_reads_increments_and_handles_rotation(self) -> None:
        path = self.dir / "maafw.log"
        path.write_text("a\nb\n", encoding="utf-8")
        follower = FileFollower(lambda: path, start_at_end=False)
        self.assertEqual(follower.poll(), ["a", "b"])
        self.assertEqual(follower.poll(), [])
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("c\npartial")
        self.assertEqual(follower.poll(), ["c"])
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(" line\n")
        self.assertEqual(follower.poll(), ["partial line"])
        path.write_text("new\n", encoding="utf-8")
        self.assertEqual(follower.poll(), ["new"])

    def test_maafw_event_parsing(self) -> None:
        line = ('[2026-12-10 10:00:00.000][INF][Px1][Tx1][a][L1][f] !!!OnEventNotify!!! [handle=true] '
                '[msg=Node.PipelineNode.Starting] [details={"name":"MaaPetit_FollowQuest","task_id":7}] ')
        msg, details, stamp = parse_maafw_event(line)
        self.assertEqual(msg, "Node.PipelineNode.Starting")
        self.assertEqual(details["name"], "MaaPetit_FollowQuest")
        self.assertTrue(stamp.startswith("2026-12-10 10:00:00"))
        self.assertIsNone(parse_maafw_event("[2026-12-10 10:00:00.000][INF] other"))

    def test_safe_child_blocks_traversal(self) -> None:
        (self.dir / "a").mkdir()
        self.assertEqual(safe_child(self.dir, "a/x.png"), (self.dir / "a" / "x.png").resolve())
        for bad in ("../x.png", "/etc/passwd", "a/../../x"):
            with self.assertRaises(ValueError):
                safe_child(self.dir, bad)


if __name__ == "__main__":
    unittest.main()
