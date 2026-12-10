"""Auto Quest end to end with the game faked: re-talks, nav timeouts near the target, and tracker noise."""
from __future__ import annotations

from contextlib import ExitStack
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

try:
    from tests._support import ensure_runtime_stubs
except ImportError:
    from _support import ensure_runtime_stubs

ensure_runtime_stubs()

from action import follow_quest as fq_mod  # noqa: E402
import cv2  # noqa: E402
from game_keys import GameKeys  # noqa: E402
import navigation.beacon_nav as bn_mod  # noqa: E402
from navigation.beacon_nav import find_map_quest_pin, parse_beacon_meters  # noqa: E402
from quest.approach import TalkAttempt  # noqa: E402
from quest.dialogue import DialogueResult  # noqa: E402
from quest.objective import lines_from_hits, plausible_objective, tracker_from_lines  # noqa: E402


class _Waitable:
    def wait(self):
        return self


class _Controller:
    def post_key_down(self, _code):
        return _Waitable()

    def post_key_up(self, _code):
        return _Waitable()

    def post_click_key(self, _code):
        return _Waitable()


class _Runtime:
    def __init__(self, hud=None) -> None:
        self.controller = _Controller()
        self.logs: list[str] = []
        self.captures = 0
        self.hud = list(hud or [])
        self.ui = SimpleNamespace(is_main_hud=self._is_main_hud)

    @property
    def stopped(self) -> bool:
        return self.captures > 400

    def _is_main_hud(self, frame=None) -> bool:
        return self.hud.pop(0) if self.hud else True

    def capture(self):
        self.captures += 1
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    def sleep(self, _seconds: float) -> None:
        pass

    def ocr(self, **_kwargs):
        return []

    def log(self, text: str, **_kwargs) -> None:
        self.logs.append(text)


class _World:
    """Tracker lines per read, what map navigation returns, and what the beacon label says."""

    def __init__(self, trackers, *, nav_status="reached", beacon_before=None, beacon_after=None):
        self.trackers = list(trackers)
        self.reads = 0
        self.talks: list[str] = []
        self.navs: list[str] = []
        self.pins = 0
        self.nav_status = nav_status
        self.beacon_before = beacon_before
        self.beacon_after = beacon_after
        self.near_arrival: list[float | None] = []

    def tracker(self, _runtime, _frame):
        lines = self.trackers[min(self.reads, len(self.trackers) - 1)]
        self.reads += 1
        if callable(lines):
            lines = lines(self)
        return tracker_from_lines(list(lines))

    def approach(self, _runtime, target, _io, **_kwargs):
        self.talks.append(target)
        return TalkAttempt("talking")

    def navigate(self, _runtime, name, *, timeout_s, near_arrival_m=None, **_kwargs):
        self.navs.append(name)
        self.near_arrival.append(near_arrival_m)
        return self.nav_status

    def pin(self, *_args, **_kwargs):
        self.pins += 1
        return "map_track_failed"

    def beacon_meters(self, _frame, _beacon=None):
        return self.beacon_after if self.navs else self.beacon_before


def _run(world: _World, runtime: _Runtime | None = None, **param):
    runtime = runtime or _Runtime()
    nav = SimpleNamespace(beacon_meters=world.beacon_meters, detect_beacon=lambda _frame: None)
    with ExitStack() as stack:
        for target, value in (
            ("Runtime", lambda *_a, **_k: runtime),
            ("GameKeys", lambda _context: GameKeys()),
            ("DialogueDetector", lambda: SimpleNamespace(ready=True, detect=lambda *_a, **_k: None)),
            ("BeaconNavigator", lambda _runtime: nav),
            ("_read_tracker", world.tracker),
            ("read_interact_prompt", lambda *_a, **_k: None),
            ("approach_and_talk", world.approach),
            ("read_through", lambda *_a, **_k: DialogueResult("closed", 0, 0)),
            ("navigate_to_named_neighbor", world.navigate),
            ("follow_active_quest_beacon", world.pin),
            ("analyze_quest_marker", lambda _frame: (None, None)),
            ("relative_camera", lambda *_a, **_k: None),
        ):
            stack.enter_context(mock.patch.object(fq_mod, target, value))
        if hasattr(fq_mod, "auto_sprint_enabled"):
            stack.enter_context(mock.patch.object(fq_mod, "auto_sprint_enabled", lambda _context: False))
        options = {"max_objectives": 2, **param}
        ok = fq_mod.FollowQuestMarkerAction().run(
            object(), SimpleNamespace(custom_action_param=options, node_name="MaaPetit_FollowQuest"),
        )
    return ok, runtime


def _after_first_talk(first, then):
    return lambda world: then if world.talks else first


class FlowTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, {"PI_CLIENT_LANGUAGE": "en_us"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_same_neighbor_again_is_approached_without_the_map(self) -> None:
        """Live case: 'Talk to Yunguo (0/1)' became 'Talk to Yunguo' with Yunguo 0-1 m away."""
        step = _after_first_talk(
            ("First-Day Dinner", "Talk to Yunguo (0/1)", "Talk to Glenn (0/1)"),
            ("First-Day Dinner", "Talk to Yunguo", "Talk to Glenn (0/1)"),
        )
        world = _World([step])
        ok, runtime = _run(world)
        self.assertTrue(ok)
        self.assertEqual(world.navs, ["Yunguo"])
        self.assertEqual(world.talks, ["Yunguo", "Yunguo"])
        self.assertTrue(any("Just talked to Yunguo" in line for line in runtime.logs))

    def test_close_beacon_skips_the_map(self) -> None:
        world = _World([("Talk to Yunguo (0/1)",)], beacon_before=1.0)
        _run(world, max_objectives=1)
        self.assertEqual(world.navs, [])
        self.assertEqual(world.talks, ["Yunguo"])

    def test_far_beacon_uses_the_map_with_near_arrival(self) -> None:
        world = _World([("Talk to Yunguo (0/1)",)], beacon_before=12.0)
        _run(world, max_objectives=1)
        self.assertEqual(world.navs, ["Yunguo"])
        self.assertEqual(world.near_arrival, [fq_mod._NEAR_ARRIVAL_M])

    def test_nav_timeout_next_to_the_target_still_talks(self) -> None:
        world = _World([("Talk to Yunguo (0/1)",)], nav_status="timeout", beacon_after=1.0)
        ok, runtime = _run(world, max_objectives=1)
        self.assertTrue(ok)
        self.assertEqual(world.talks, ["Yunguo"])
        self.assertTrue(any("Map navigation ended (timeout), but Yunguo is close (beacon 1 m)" in line for line in runtime.logs))

    def test_nav_timeout_far_away_escalates_instead_of_ending(self) -> None:
        world = _World([("Talk to Yunguo (0/1)",)], nav_status="timeout")
        ok, runtime = _run(world, max_objectives=1)
        self.assertFalse(ok)
        self.assertEqual(world.navs, ["Yunguo", "Yunguo"])
        self.assertEqual(world.pins, 1)
        self.assertTrue(any("next: quest_pin" in line for line in runtime.logs))

    def test_tracker_scraps_are_read_again_not_acted_on(self) -> None:
        """Live case: '1', '一', '华', '中' between cutscene lines each opened the map."""
        world = _World([("1",), ("中",), ("Talk to Yunguo (0/1)",)])
        _, runtime = _run(world, max_objectives=1)
        self.assertEqual(world.pins, 0)
        self.assertEqual(world.navs, ["Yunguo"])
        self.assertTrue(any('Tracker text "中" is not a readable objective' in line for line in runtime.logs))
        self.assertFalse(any("Quest objective: 中" in line for line in runtime.logs))

    def test_crossfade_garble_needs_a_second_identical_read(self) -> None:
        world = _World([
            ("First-Day Dinner", "Join the get-togethrerrattttleeCampp"),
            ("First-Day Dinner", "Task complete!"),
            ("Talk to Yunguo (0/1)",),
        ])
        _, runtime = _run(world, max_objectives=1)
        self.assertEqual(world.pins, 0)
        self.assertFalse(any("get-togethrerr" in line for line in runtime.logs))
        self.assertEqual(world.talks, ["Yunguo"])

    def test_hidden_hud_waits_instead_of_sweeping(self) -> None:
        world = _World([(), (), ("Talk to Yunguo (0/1)",)])
        runtime = _Runtime(hud=[False, False])
        _run(world, runtime, max_objectives=1)
        self.assertEqual(sum("main HUD is hidden" in line for line in runtime.logs), 1)
        self.assertFalse(any("Quest marker" in line for line in runtime.logs))
        self.assertEqual(world.talks, ["Yunguo"])


class TrackerNoiseTests(unittest.TestCase):
    def test_plausible_objective(self) -> None:
        for scrap in ("1", "一", "中", "华", "Co", "1m", "Task complete!", ""):
            self.assertFalse(plausible_objective(scrap), scrap)
        for real in ("Talk to Yunguo", "Join the get-together at Rattle Camp", "和莫白聊天", "Yunguo"):
            self.assertTrue(plausible_objective(real), real)

    def test_overlapping_boxes_are_not_doubled(self) -> None:
        hits = [
            SimpleNamespace(text="Join the get-together", box=(40, 80, 200, 20), score=0.92),
            SimpleNamespace(text="Join the get-togethre", box=(44, 81, 196, 20), score=0.61),
            SimpleNamespace(text="at Rattle Camp", box=(250, 80, 120, 20), score=0.95),
            SimpleNamespace(text="First-Day Dinner", box=(40, 50, 150, 20), score=0.9),
        ]
        self.assertEqual(lines_from_hits(hits), ["First-Day Dinner", "Join the get-together at Rattle Camp"])


class BeaconAndPinTests(unittest.TestCase):
    def test_beacon_label(self) -> None:
        self.assertEqual([parse_beacon_meters(t) for t in ("0m", "1m", "Om", "12 m", "3米")], [0.0, 1.0, 0.0, 12.0, 3.0])
        self.assertIsNone(parse_beacon_meters("Yunguo"))
        self.assertIsNone(parse_beacon_meters("Room"))

    def test_beacon_meters_reads_under_the_bullseye(self) -> None:
        seen = []

        def ocr(roi, frame):
            seen.append(roi)
            return [SimpleNamespace(text="0m")]

        nav = bn_mod.BeaconNavigator(SimpleNamespace(ocr=ocr))
        self.assertEqual(nav.beacon_meters(np.zeros((720, 1280, 3), np.uint8), (766, 296, 0.9)), 0.0)
        x, y, w, h = seen[0]
        self.assertTrue(x <= 766 <= x + w and y > 296 and y <= 324 <= y + h)

    def test_quest_pin_beats_bigger_yellow_grass(self) -> None:
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[:] = (40, 200, 150)
        cv2.rectangle(frame, (500, 250), (720, 420), (170, 200, 225), -1)
        cv2.fillPoly(frame, [np.array([[200, 150], [330, 130], [360, 220], [260, 300], [180, 240]])], (40, 200, 200))
        cv2.circle(frame, (300, 450), 9, (40, 200, 240), -1)
        cv2.circle(frame, (610, 326), 12, (30, 190, 245), -1)
        cv2.circle(frame, (610, 326), 5, (20, 40, 60), -1)
        self.assertEqual(find_map_quest_pin(frame), (610, 326))

    def test_no_pin_on_plain_grass(self) -> None:
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[:] = (40, 200, 150)
        self.assertIsNone(find_map_quest_pin(frame))


if __name__ == "__main__":
    unittest.main()
