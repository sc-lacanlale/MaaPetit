"""MCP tools against a replay backend (mocked controller) and preset OCR."""
from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
import shutil
import time
import unittest

from _support import DATAMINE, FakeOcr, fixture_frame, make_app, make_root

import cv2
from mcp import Client
import numpy as np

from maapetit_mcp.vision import MaaOcr, OcrHit


def call(server, name, args=None):
    async def run():
        async with Client(server) as client:
            return await client.call_tool(name, args or {})

    return asyncio.run(run())


def list_tool_names(server) -> set[str]:
    async def run():
        async with Client(server) as client:
            return {tool.name for tool in (await client.list_tools()).tools}

    return asyncio.run(run())


def payload(result) -> dict:
    assert not result.is_error, result.content[0].text if result.content else result
    if result.structured_content is not None:
        return result.structured_content
    text = next(block.text for block in result.content if block.type == "text")
    return json.loads(text)


def images(result) -> list[np.ndarray]:
    found = []
    for block in result.content:
        if block.type == "image":
            data = np.frombuffer(base64.b64decode(block.data), np.uint8)
            found.append(cv2.imdecode(data, cv2.IMREAD_UNCHANGED))
    return found


class ToolTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.root = make_root()
        self.app, self.server, self.backend = make_app(self.root)

    def tearDown(self) -> None:
        self.app.close()
        shutil.rmtree(self.root, ignore_errors=True)


class VisionToolTests(ToolTestCase):
    def test_all_documented_tools_are_registered(self) -> None:
        names = list_tool_names(self.server)
        for name in ("screenshot", "ocr", "detect_quest_marker", "read_quest_tracker", "classify_screen",
                     "press_key", "click", "swipe", "mouse_move", "turn_camera", "run_task", "stop_task",
                     "list_tasks", "start_recording", "stop_recording", "get_state", "get_recent_states",
                     "list_sessions", "read_session", "get_session_frame", "tail_log", "list_debug_frames",
                     "get_debug_frame", "lookup_npc", "lookup_quest", "game_log_tail", "game_files_info",
                     "get_position"):
            self.assertIn(name, names)

    def test_screenshot_roi_and_scale(self) -> None:
        result = call(self.server, "screenshot", {"roi": [100, 200, 300, 100], "scale": 0.5})
        self.assertFalse(result.is_error)
        [image] = images(result)
        self.assertEqual(image.shape[:2], (50, 150))
        full = images(call(self.server, "screenshot", {"format": "jpeg", "scale": 0.25}))[0]
        self.assertEqual(full.shape[:2], (180, 320))

    def test_ocr_by_roi(self) -> None:
        data = payload(call(self.server, "ocr", {"roi": [12, 24, 560, 250]}))
        self.assertEqual(data["roi"], [12, 24, 560, 250])
        self.assertIn("Talk to Mobai to start the dinner party", data["text"])
        self.assertNotIn("Backpack", data["text"])

    def test_quest_marker_returns_result_and_mask(self) -> None:
        result = call(self.server, "detect_quest_marker", {"include_overlay": True})
        data = json.loads(result.content[0].text)
        self.assertTrue(data["found"])
        self.assertLess(abs(data["marker"]["x"] - 218), 4)
        self.assertLess(abs(data["marker"]["y"] - 313), 4)
        self.assertGreater(data["marker"]["score"], 0.9)
        mask, overlay = images(result)
        self.assertEqual(mask.shape[:2], (720, 1280))
        self.assertGreater(int(mask[313, 229]), 0)
        self.assertEqual(overlay.shape[:2], (720, 1280))

    def test_tracker_names_mobai_without_ping(self) -> None:
        self.app.vision.ocr = FakeOcr([("134ms First-Day Dinner", (14, 40, 220, 24), 0.97),
                                       ("Talk to Mobai to start the dinner party", (40, 78, 300, 22), 0.99)])
        data = payload(call(self.server, "read_quest_tracker"))
        self.assertEqual(data["title"], "First-Day Dinner")
        self.assertEqual(data["steps"], ["Talk to Mobai to start the dinner party"])
        self.assertEqual(data["neighbor"], "Mobai")
        self.assertEqual(data["neighbor_id"], 1007)
        self.assertIn("Mobai 1.00", data["candidates"])
        self.assertNotIn("ms", data["title"])

    def test_classify_world_map_loading(self) -> None:
        world = payload(call(self.server, "classify_screen"))
        self.assertEqual(world["screen"], "world")
        self.app.vision.ocr = FakeOcr([("Area Load Display", (950, 30, 180, 30), 0.99),
                                       ("Neighbors", (80, 530, 90, 30), 0.99)])
        self.assertEqual(payload(call(self.server, "classify_screen"))["screen"], "map")
        self.backend.frames = [np.zeros((720, 1280, 3), np.uint8)]
        self.app.vision.ocr = FakeOcr([])
        self.assertEqual(payload(call(self.server, "classify_screen"))["screen"], "loading")

    def test_position_unavailable_in_world_view(self) -> None:
        data = payload(call(self.server, "get_position"))
        self.assertFalse(data["available"])
        self.assertIsNone(data["x"])
        self.assertEqual(data["screen"], "world")


class InputToolTests(ToolTestCase):
    def test_keys_resolve_names_and_game_actions(self) -> None:
        self.assertEqual(payload(call(self.server, "press_key", {"key": "F"}))["code"], 70)
        self.assertEqual(payload(call(self.server, "press_key", {"key": "Esc"}))["code"], 27)
        self.assertEqual(payload(call(self.server, "press_key", {"key": "interact"}))["code"], 70)
        self.assertEqual(payload(call(self.server, "press_key", {"key": "map"}))["code"], 77)
        held = payload(call(self.server, "press_key", {"key": "forward", "action": "hold", "hold_ms": 30}))
        self.assertTrue(held["ok"])
        self.assertEqual(self.backend.sent[-2:], [("key", 87, "down"), ("key", 87, "up")])
        self.assertTrue(call(self.server, "press_key", {"key": "sprint"}).is_error)
        combo = call(self.server, "press_key", {"key": "Ctrl+A"})
        self.assertTrue(combo.is_error)
        self.assertIn("Key combinations are not supported", combo.content[0].text)

    def test_saved_map_key_is_honored(self) -> None:
        (self.root / "config" / "mxu-MaaPetit.json").write_text(json.dumps({
            "lastActiveInstanceId": "b",
            "instances": [
                {"id": "a", "tasks": [{"taskName": "daily", "optionValues": {
                    "GameKey_Map": {"type": "select", "caseName": "m"}}}]},
                {"id": "b", "tasks": [{"taskName": "galactic_bazaar_daily", "optionValues": {
                    "GameKey_Map": {"type": "select", "caseName": "tab"}}}]},
            ],
        }), encoding="utf-8")
        self.assertEqual(payload(call(self.server, "press_key", {"key": "map"}))["code"], 9)
        self.assertEqual(self.app.catalog.game_key_values()["map"], "tab")

    def test_click_swipe_move_camera(self) -> None:
        self.assertTrue(payload(call(self.server, "click", {"x": 640, "y": 360}))["ok"])
        self.assertTrue(call(self.server, "click", {"x": 1400, "y": 10}).is_error)
        call(self.server, "swipe", {"x1": 10, "y1": 10, "x2": 200, "y2": 10, "duration_ms": 100})
        call(self.server, "mouse_move", {"x": 300, "y": 300})
        call(self.server, "mouse_move", {"dx": 40, "dy": -5})
        turn = payload(call(self.server, "turn_camera", {"yaw_deg": 45, "pitch_deg": 50}))
        self.assertEqual((turn["dx"], turn["dy"]), (360, 400))
        self.assertEqual(self.backend.sent[-2:], [("relative", 360, 300), ("relative", 0, 100)])
        kinds = [event["kind"] for event in self.backend.inputs.recent(20)]
        self.assertEqual(kinds, ["click", "swipe", "mouse_move", "mouse_move", "camera"])

    def test_inputs_refused_when_game_is_not_in_front(self) -> None:
        self.backend.foreground = False
        result = call(self.server, "press_key", {"key": "F"})
        self.assertTrue(result.is_error)
        self.assertIn("foreground", result.content[0].text)
        self.assertEqual(self.backend.sent, [])

    def test_look_around_turns_and_captures(self) -> None:
        result = call(self.server, "look_around", {"steps": 3, "step_deg": 30, "settle_ms": 0})
        self.assertEqual(len(images(result)), 3)
        self.assertEqual([item for item in self.backend.sent if item[0] == "relative"],
                         [("relative", 240, 0), ("relative", 240, 0)])


class TaskToolTests(ToolTestCase):
    def test_list_tasks_has_english_labels(self) -> None:
        data = payload(call(self.server, "list_tasks", {"include_options": True}))
        quest = next(task for task in data["tasks"] if task["name"] == "follow_quest")
        self.assertEqual(quest["entry"], "MaaPetit_FollowQuest")
        self.assertEqual(quest["label"], "Follow quest")
        self.assertEqual(quest["option_details"][0]["name"], "FollowQuest_DebugFrames")

    def test_overrides_follow_saved_settings_then_arguments(self) -> None:
        catalog = self.app.catalog
        task, entry = catalog.resolve("follow_quest")
        self.assertEqual(entry, "MaaPetit_FollowQuest")
        default = catalog.build_override(task)
        self.assertIs(default["MaaPetit_FollowQuest"]["custom_action_param"]["debug_frames"], False)
        self.assertEqual(default["MaaPetit_FocusLost"]["custom_action_param"]["mode"], "pause")
        on = catalog.build_override(task, {"FollowQuest_DebugFrames": True})
        self.assertIs(on["MaaPetit_FollowQuest"]["custom_action_param"]["debug_frames"], True)
        (self.root / "config" / "mxu-MaaPetit.json").write_text(json.dumps({
            "lastActiveInstanceId": "a",
            "instances": [{"id": "a", "tasks": [{"taskName": "follow_quest", "optionValues": {
                "FollowQuest_DebugFrames": {"type": "switch", "value": True}}}]}],
        }), encoding="utf-8")
        self.assertIs(catalog.build_override(task)["MaaPetit_FollowQuest"]["custom_action_param"]["debug_frames"], True)
        self.assertEqual(catalog.resolve("MaaPetit_AutoNavigate")[1], "MaaPetit_AutoNavigate")

    def test_resident_auto_sprint_goes_with_every_task(self) -> None:
        catalog = self.app.catalog
        task, _ = catalog.resolve("follow_quest")

        def sprint(override: dict) -> object:
            return override["MaaPetit_Assist_AutoSprint"]["custom_action_param"]["value"]

        self.assertIs(sprint(catalog.build_override(task)), False)
        (self.root / "config" / "mxu-MaaPetit.json").write_text(json.dumps({
            "settings": {"exploration": {"AssistAutoSprint": True}},
        }), encoding="utf-8")
        self.assertIs(sprint(catalog.build_override(task)), True)
        self.assertIs(sprint(catalog.build_override(None)), True)

    def test_input_options_fill_typed_placeholders(self) -> None:
        self.assertEqual(self.app.catalog.options["StartGameTimeout"]["type"], "input")
        out: list = []
        self.app.catalog._option_overrides("StartGameTimeout", {"StartGameTimeout": {"seconds": "120"}}, out)
        self.assertEqual(out[0]["MaaPetit_StartGame"]["custom_action_param"]["timeout"], 120)
        out = []
        self.app.catalog._option_overrides("StartGameTimeout", {}, out)
        self.assertEqual(out[0]["MaaPetit_StartGame"]["custom_action_param"]["timeout"], 900)

    def test_run_task_needs_the_live_backend(self) -> None:
        result = call(self.server, "run_task", {"name": "follow_quest"})
        self.assertTrue(result.is_error)
        self.assertIn("Win32", result.content[0].text)

    def test_stopped_task_is_not_reported_as_succeeded(self) -> None:
        class Job:
            done = False
            succeeded = False

            def wait(self):
                return self

        job = Job()

        class Tasker:
            def post_task(self, entry, pipeline):
                return job

            def post_stop(self):
                job.done = True
                job.succeeded = True
                return job

        runner = self.app.runner
        runner._ensure = lambda: runner._tasker or setattr(runner, "_tasker", Tasker()) or runner._tasker
        self.assertEqual(runner.run("follow_quest")["state"], "running")
        stopped = payload(call(self.server, "stop_task"))
        self.assertTrue(stopped["stopped"])
        self.assertEqual(stopped["state"], "stopped")
        self.assertEqual(payload(call(self.server, "task_status"))["mcp_task"]["history"][-1]["result"], "stopped")
        job.done, job.succeeded = False, False
        runner._job = None
        runner.run("follow_quest")
        job.done, job.succeeded = True, True
        self.assertEqual(runner.status()["state"], "succeeded")

    def test_agent_command_and_environment(self) -> None:
        runner = self.app.runner
        command = runner.agent_command("socket-id")
        self.assertEqual(command[-1], "socket-id")
        self.assertTrue(command[-2].endswith(str(Path("agent") / "main.py")))
        self.assertIn("-u", command)
        env = runner.agent_env()
        self.assertEqual(env["PI_CLIENT_LANGUAGE"], "en_us")
        self.assertEqual(json.loads(env["PI_CONTROLLER"])["name"], "petit_windows")


class RecorderToolTests(ToolTestCase):
    def test_get_state_snapshot(self) -> None:
        call(self.server, "press_key", {"key": "F"})
        state = payload(call(self.server, "get_state"))
        self.assertEqual(state["screen"], "world")
        self.assertEqual(state["tracker"]["neighbor"], "Mobai")
        self.assertTrue(state["marker_found"])
        self.assertTrue(state["focus"]["foreground"])
        self.assertEqual(state["inputs"][0]["key"], "F")
        self.assertIn("maapetit", state)
        self.assertFalse(state["position"]["available"])
        recent = payload(call(self.server, "get_recent_states", {"n": 5}))
        self.assertEqual(len(recent["states"]), 1)

    def test_recording_session_round_trip(self) -> None:
        started = payload(call(self.server, "start_recording", {"hz": 5, "jpeg_every_s": 0.01, "label": "unit test"}))
        self.assertTrue(started["recording"])
        session = started["session"]
        self.assertTrue(session.endswith("unit-test"))
        deadline = time.monotonic() + 15
        while self.app.recorder.status()["snapshots"] < 3 and time.monotonic() < deadline:
            time.sleep(0.05)
        stopped = payload(call(self.server, "stop_recording"))
        self.assertFalse(stopped["recording"])
        self.assertGreaterEqual(stopped["snapshots"], 3)
        state_file = self.root / "debug" / "mcp" / "sessions" / session / "state.jsonl"
        self.assertTrue(state_file.is_file())
        sessions = payload(call(self.server, "list_sessions"))["sessions"]
        self.assertEqual(sessions[0]["session"], session)
        rows = payload(call(self.server, "read_session", {"session": session, "limit": 2, "fields": ["screen"]}))
        self.assertEqual(len(rows["rows"]), 2)
        self.assertEqual(set(rows["rows"][0]), {"seq", "ts", "screen"})
        frame = call(self.server, "get_session_frame", {"session": session, "frame": "0"})
        [image] = images(frame)
        self.assertEqual(image.shape[1], 640)
        self.assertTrue(call(self.server, "read_session", {"session": "../../etc"}).is_error)
        self.assertTrue(call(self.server, "get_session_frame", {"session": session, "frame": "../meta.json"}).is_error)
        latest = payload(call(self.server, "get_recent_states", {"n": 2}))
        self.assertEqual(len(latest["states"]), 2)


class LogToolTests(ToolTestCase):
    def test_tail_log_with_filters(self) -> None:
        debug = self.root / "debug"
        (debug / "2026-12-10-1.log").write_text(
            "2026-12-10 10:00:00 INFO  [task] start follow_quest\n"
            "2026-12-10 10:00:01 WARN  [task] No neighbor name matched\n"
            "2026-12-10 10:00:02 ERROR [task] Could not open the map\n", encoding="utf-8")
        (debug / "maafw.log").write_text(
            "[2026-12-10 10:00:00.000][INF][Px1][Tx1][a][L1][f] !!!OnEventNotify!!! [handle=true] "
            "[msg=Tasker.Task.Starting] [details={\"entry\":\"MaaPetit_FollowQuest\",\"task_id\":7}] \n"
            "[2026-12-10 10:00:00.100][INF][Px1][Tx1][a][L1][f] !!!OnEventNotify!!! [handle=true] "
            "[msg=Node.PipelineNode.Starting] [details={\"name\":\"MaaPetit_FollowQuest\",\"task_id\":7}] \n"
            "[2026-12-10 10:00:05.000][ERR][Px1][Tx1][a][L1][f] something failed\n", encoding="utf-8")
        data = payload(call(self.server, "tail_log", {"source": "maapetit", "min_level": "warn"}))
        self.assertEqual(len(data["lines"]), 2)
        data = payload(call(self.server, "tail_log", {"source": "maapetit", "contains": "map"}))
        self.assertEqual(data["lines"], ["2026-12-10 10:00:02 ERROR [task] Could not open the map"])
        data = payload(call(self.server, "tail_log", {"source": "maafw", "regex": r"msg=Node\."}))
        self.assertEqual(len(data["lines"]), 1)
        self.assertTrue(call(self.server, "tail_log", {"source": "nope"}).is_error)
        self.assertTrue(call(self.server, "tail_log", {"source": "maapetit", "regex": "("}).is_error)
        status = payload(call(self.server, "task_status"))["maapetit"]
        self.assertEqual(status["task"], "MaaPetit_FollowQuest")
        self.assertEqual(status["node"], "MaaPetit_FollowQuest")
        self.assertEqual(status["task_status"], "running")
        with open(debug / "maafw.log", "a", encoding="utf-8") as handle:
            handle.write("[2026-12-10 10:00:09.000][INF][Px1][Tx1][a][L1][f] !!!OnEventNotify!!! [handle=true] "
                         "[msg=Tasker.Task.Failed] [details={\"entry\":\"MaaPetit_FollowQuest\",\"task_id\":7}] \n")
        self.assertEqual(payload(call(self.server, "task_status"))["maapetit"]["task_status"], "failed")

    def test_debug_frames(self) -> None:
        folder = self.root / "debug" / "quest"
        folder.mkdir(parents=True)
        cv2.imwrite(str(folder / "20261210-not-found.png"), fixture_frame())
        frames = payload(call(self.server, "list_debug_frames"))["frames"]
        self.assertEqual(frames[0]["path"], "20261210-not-found.png")
        [image] = images(call(self.server, "get_debug_frame", {"name": "20261210-not-found.png", "scale": 0.5}))
        self.assertEqual(image.shape[:2], (360, 640))
        self.assertTrue(call(self.server, "get_debug_frame", {"name": "../../interface.json"}).is_error)


class DatamineToolTests(ToolTestCase):
    def test_lookup_npc(self) -> None:
        data = payload(call(self.server, "lookup_npc", {"name": "Mobal"}))
        top = data["matches"][0]
        self.assertEqual((top["id"], top["en"], top["navigable"]), (1007, "Mobai", True))
        self.assertEqual(payload(call(self.server, "lookup_npc", {"name": "莫白"}))["matches"][0]["id"], 1007)
        self.assertEqual(payload(call(self.server, "lookup_npc", {"name": "1007"}))["matches"][0]["en"], "Mobai")

    @unittest.skipUnless((DATAMINE / "TextMap" / "TextMapEN.json").is_file(), "datamine not checked out")
    def test_lookup_quest_first_day_dinner(self) -> None:
        data = payload(call(self.server, "lookup_quest", {"text": "Talk to Mobai to start the dinner party"}))
        top = data["matches"][0]
        self.assertEqual(top["task"]["id"], 4077)
        self.assertEqual(top["task"]["name"], "First-Day Dinner")
        self.assertEqual(top["step"]["order"], 1)
        self.assertEqual(top["chapter"]["name"], "Planet Growth")
        self.assertIn(4346, [item["id"] for item in top["next_tasks"]])


class GameFileToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = make_root()
        self.profile = self.root / "profile"
        low = self.profile / "AppData" / "LocalLow"
        (low / "HoYoverse" / "Petit Planet").mkdir(parents=True)
        (low / "HoYoverse" / "Petit Planet" / "Player.log").write_text("line 1\nTimeout waiting for asset\nline 3\n", encoding="utf-8")
        (low / "miHoYo" / "Genshin Impact").mkdir(parents=True)
        (low / "miHoYo" / "Genshin Impact" / "Player.log").write_text("other game\n", encoding="utf-8")
        self.game = self.root / "Games" / "PetitPlanet"
        (self.game / "logs").mkdir(parents=True)
        (self.game / "PetitPlanet.exe").write_bytes(b"")
        (self.game / "logs" / "crash.log").write_text("crash\n", encoding="utf-8")
        (self.root / "config" / "mxu-MaaPetit.json").write_text(json.dumps({"instances": [{"savedDevice": {
            "connectedProgramPath": str(self.game / "PetitPlanet.exe")}}]}), encoding="utf-8")
        self.app, self.server, _ = make_app(self.root, environ={"USERPROFILE": str(self.profile)})

    def tearDown(self) -> None:
        self.app.close()
        shutil.rmtree(self.root, ignore_errors=True)

    def test_discovery_skips_other_games(self) -> None:
        data = payload(call(self.server, "game_files_info"))
        paths = [item["path"] for item in data["logs"]]
        self.assertTrue(any(path.endswith(str(Path("Petit Planet") / "Player.log")) for path in paths))
        self.assertFalse(any("Genshin" in path for path in paths))
        self.assertTrue(any(path.endswith("crash.log") for path in paths))
        self.assertTrue(any("Genshin" in path for path in data["other_publisher_dirs"]))
        self.assertEqual(data["game_dirs"][0]["executable"], "PetitPlanet.exe")

    def test_player_log_tail_is_read_only(self) -> None:
        player = self.profile / "AppData" / "LocalLow" / "HoYoverse" / "Petit Planet" / "Player.log"
        before = (player.stat().st_mtime_ns, player.read_bytes())
        data = payload(call(self.server, "game_log_tail", {"contains": "timeout"}))
        self.assertEqual(data["lines"], ["Timeout waiting for asset"])
        self.assertEqual((player.stat().st_mtime_ns, player.read_bytes()), before)
        self.assertEqual(payload(call(self.server, "game_log_tail", {"name": "crash.log"}))["lines"], ["crash"])


class RealOcrTests(unittest.TestCase):
    """MaaPetit's actual OCR model on the fixture (skipped if the model cannot load)."""

    def test_tracker_with_real_ocr(self) -> None:
        root = make_root()
        try:
            try:
                hits = MaaOcr(root / "resource")(fixture_frame(), (12, 24, 560, 250))
            except RuntimeError as error:
                self.skipTest(f"OCR model unavailable: {error}")
            self.assertTrue(all(isinstance(hit, OcrHit) for hit in hits))
            self.assertIn("Mobai", " ".join(hit.text for hit in hits))
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
