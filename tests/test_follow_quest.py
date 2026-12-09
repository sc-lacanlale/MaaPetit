"""Quest-marker steering, color detection, and English log selection."""
from __future__ import annotations

import os
import unittest

import numpy as np

try:
    from tests._support import ensure_runtime_stubs
except ImportError:
    from _support import ensure_runtime_stubs

ensure_runtime_stubs()

import cv2  # noqa: E402
from log_i18n import english_logs, localize_log  # noqa: E402
from quest.follow import StuckWatch, decide_follow  # noqa: E402
from quest.marker_vision import find_quest_marker, parse_distance_meters  # noqa: E402
from quest.track_steer import camera_nudge_px, hold_forward  # noqa: E402


class SteerTests(unittest.TestCase):
    def test_nudge_matches_bettergi_divisor_and_minimum(self) -> None:
        # 40 px right of center on a 1280-wide frame -> 40/8 = 5, raised to 10.
        self.assertEqual(camera_nudge_px(640 + 40, 1280), 10)
        self.assertEqual(camera_nudge_px(640 + 160, 1280), 20)
        self.assertEqual(camera_nudge_px(640, 1280), 0)
        self.assertTrue(hold_forward(0, 12))
        self.assertTrue(hold_forward(-10, 10))
        self.assertFalse(hold_forward(20, 10))


class MarkerTests(unittest.TestCase):
    def test_distance_labels(self) -> None:
        self.assertEqual(parse_distance_meters("5m"), 5.0)
        self.assertEqual(parse_distance_meters("12.5 m"), 12.5)
        self.assertIsNone(parse_distance_meters("Talk to Mobai"))
        self.assertIsNone(parse_distance_meters("0m"))

    def test_yellow_ring_with_black_center_is_found(self) -> None:
        frame = np.full((720, 1280, 3), (40, 90, 50), dtype=np.uint8)
        cv2.circle(frame, (700, 280), 16, (20, 220, 255), 4)
        cv2.circle(frame, (700, 280), 3, (8, 8, 8), -1)
        marker = find_quest_marker(frame)
        self.assertIsNotNone(marker)
        assert marker is not None
        self.assertLess(abs(marker.x - 700), 12)
        self.assertLess(abs(marker.y - 280), 12)

    def test_plain_yellow_disk_without_a_dark_center_is_ignored(self) -> None:
        frame = np.full((720, 1280, 3), (40, 90, 50), dtype=np.uint8)
        cv2.circle(frame, (700, 280), 16, (20, 220, 255), -1)
        self.assertIsNone(find_quest_marker(frame))


class DecisionTests(unittest.TestCase):
    def test_missing_marker_searches_then_stops(self) -> None:
        searching = decide_follow(
            frame_width=1280, frame_height=720, marker=None, distance_m=None,
            interact_ready=False, dialogue_kind="", previous_nudge=0,
            search_steps=0, max_search_steps=4, stuck=False, stuck_attempts=0,
            max_stuck_attempts=3, stop_meters=2.0,
        )
        self.assertEqual(searching.camera_dx, 160)
        self.assertFalse(searching.hold_forward)
        stopped = decide_follow(
            frame_width=1280, frame_height=720, marker=None, distance_m=None,
            interact_ready=False, dialogue_kind="", previous_nudge=0,
            search_steps=4, max_search_steps=4, stuck=False, stuck_attempts=0,
            max_stuck_attempts=3, stop_meters=2.0,
        )
        self.assertEqual(stopped.stop, "no_marker")

    def test_choice_stops_and_narration_advances(self) -> None:
        choice = decide_follow(
            frame_width=1280, frame_height=720, marker=None, distance_m=None,
            interact_ready=False, dialogue_kind="choice", previous_nudge=0,
            search_steps=0, max_search_steps=4, stuck=False, stuck_attempts=0,
            max_stuck_attempts=3, stop_meters=2.0,
        )
        self.assertEqual(choice.stop, "choice")
        line = decide_follow(
            frame_width=1280, frame_height=720, marker=None, distance_m=None,
            interact_ready=False, dialogue_kind="typing", previous_nudge=0,
            search_steps=0, max_search_steps=4, stuck=False, stuck_attempts=0,
            max_stuck_attempts=3, stop_meters=2.0,
        )
        self.assertTrue(line.advance_dialogue)

    def test_stuck_sidesteps_then_gives_up(self) -> None:
        watch = StuckWatch(window_s=4.0, min_drop_m=0.4)
        self.assertFalse(watch.stuck(0.0, 8.0))
        self.assertFalse(watch.stuck(2.0, 7.9))
        self.assertTrue(watch.stuck(4.0, 7.8))
        step = decide_follow(
            frame_width=1280, frame_height=720, marker=None, distance_m=7.8,
            interact_ready=False, dialogue_kind="", previous_nudge=0,
            search_steps=0, max_search_steps=4, stuck=True, stuck_attempts=0,
            max_stuck_attempts=3, stop_meters=2.0,
        )
        # No marker, so search wins over stuck. With a marker, stuck sidesteps.
        from quest.marker_vision import QuestMarker
        marker = QuestMarker(700, 280, 16, 0.8)
        step = decide_follow(
            frame_width=1280, frame_height=720, marker=marker, distance_m=7.8,
            interact_ready=False, dialogue_kind="", previous_nudge=0,
            search_steps=0, max_search_steps=4, stuck=True, stuck_attempts=0,
            max_stuck_attempts=3, stop_meters=2.0,
        )
        self.assertEqual(step.sidestep, "left")
        give_up = decide_follow(
            frame_width=1280, frame_height=720, marker=marker, distance_m=7.8,
            interact_ready=False, dialogue_kind="", previous_nudge=0,
            search_steps=0, max_search_steps=4, stuck=True, stuck_attempts=3,
            max_stuck_attempts=3, stop_meters=2.0,
        )
        self.assertEqual(give_up.stop, "stuck")


class LogLanguageTests(unittest.TestCase):
    def tearDown(self) -> None:
        os.environ.pop("PI_CLIENT_LANGUAGE", None)

    def test_chinese_ui_keeps_the_chinese_line(self) -> None:
        os.environ["PI_CLIENT_LANGUAGE"] = "zh_cn"
        self.assertFalse(english_logs())
        self.assertEqual(localize_log("已进入《星布谷地》游戏主页。"), "已进入《星布谷地》游戏主页。")

    def test_english_ui_translates_known_startup_lines(self) -> None:
        os.environ["PI_CLIENT_LANGUAGE"] = "en_us"
        self.assertTrue(english_logs())
        self.assertIn("home screen", localize_log("已进入《星布谷地》游戏主页。"))
        self.assertIn(
            "900",
            localize_log("正在检测《星布谷地》启动与主页状态（超时上限 900 秒）……"),
        )
