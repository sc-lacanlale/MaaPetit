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
from quest.follow import SEARCH_STEPS, SEARCH_YAW_PX, StuckWatch, decide_follow, sweep_index  # noqa: E402
from quest.objective import objective_from_lines  # noqa: E402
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


class NeighborNameTests(unittest.TestCase):
    def test_english_objective_names_mobai(self) -> None:
        from quest.npc_names import match_neighbor

        step = objective_from_lines([
            "133ms",
            "First-Day Dinner",
            "Talk to Mobai to start the dinner party",
        ])
        self.assertEqual(step, "Talk to Mobai to start the dinner party")
        self.assertEqual(objective_from_lines(["133ms First-Day Dinner"]), "First-Day Dinner")
        self.assertEqual(objective_from_lines(["302ms First-Day Dinner O"]), "First-Day Dinner O")
        self.assertIsNone(match_neighbor("133ms First-Day Dinner"))
        self.assertIsNone(match_neighbor("302ms First-Day Dinner O"))
        self.assertIsNone(match_neighbor("134ms First-Day Dinner HOME L"))
        hit = match_neighbor(step)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.name, "Mobai")
        self.assertEqual(hit.zh_cn, "莫白")
        slipped = match_neighbor("Talk to Mobal to start the dinner party")
        self.assertIsNotNone(slipped)
        assert slipped is not None
        self.assertEqual(slipped.en, "Mobai")
        self.assertEqual(match_neighbor("Find Yunguo").en, "Yunguo")
        self.assertEqual(match_neighbor("Visit Rebella later").en, "Rebella")
        self.assertEqual(match_neighbor("Give Glenn the soup").en, "Glenn")

    def test_chinese_and_unrelated_lines(self) -> None:
        from quest.npc_names import match_neighbor

        hit = match_neighbor("去找莫白问问晚饭")
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.zh_cn, "莫白")
        self.assertIsNone(match_neighbor("Go home and cook dinner"))
        self.assertIsNone(match_neighbor("The maximum score is 500"))

    def test_measured_yellow_is_not_the_cyan_beacon(self) -> None:
        # beacon_nav tracks a cyan bullseye template. Ocean/sky masks use hue 94–125.
        # The measured quest ring is hue 25 and must not satisfy that mask.
        pixel = np.uint8([[[114, 233, 255]]])  # BGR for RGB 255,233,114
        hue, saturation, value = (int(channel) for channel in cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0])
        self.assertFalse(94 <= hue <= 125 and saturation >= 40)
        self.assertTrue(20 <= hue <= 32 and 100 <= saturation <= 200 and value >= 220)


class MarkerTests(unittest.TestCase):
    def test_distance_labels(self) -> None:
        self.assertEqual(parse_distance_meters("5m"), 5.0)
        self.assertEqual(parse_distance_meters("12.5 m"), 12.5)
        self.assertIsNone(parse_distance_meters("Talk to Mobai"))
        self.assertIsNone(parse_distance_meters("0m"))

    def _measured_marker_frame(self) -> np.ndarray:
        """720p frame using the English-client colors from a native-scale crop."""
        frame = np.full((720, 1280, 3), (140, 170, 200), dtype=np.uint8)  # beige stone
        cv2.rectangle(frame, (80, 420), (520, 700), (40, 160, 90), -1)  # yellow-green ground
        cv2.circle(frame, (980, 160), 70, (50, 190, 120), -1)
        center = (700, 280)
        cv2.circle(frame, center, 20, (114, 233, 255), 6)  # ring RGB 255,233,114
        cv2.circle(frame, center, 11, (88, 146, 158), 4)  # dark band RGB 158,146,88
        cv2.circle(frame, center, 5, (214, 231, 234), -1)  # light center RGB 234,231,214
        arrow = np.array([[728, 280], [742, 274], [740, 280], [742, 286]], dtype=np.int32)
        cv2.fillPoly(frame, [arrow], (161, 241, 255))  # pale arrow RGB 255,241,161
        return frame

    def test_measured_english_client_ring_is_found(self) -> None:
        marker = find_quest_marker(self._measured_marker_frame())
        self.assertIsNotNone(marker)
        assert marker is not None
        self.assertLess(abs(marker.x - 700), 12)
        self.assertLess(abs(marker.y - 280), 12)
        self.assertGreaterEqual(marker.radius, 15)
        self.assertLessEqual(marker.radius, 30)
        self.assertGreater(marker.score, 0.5)
        self.assertIsNotNone(marker.arrow_angle_deg)
        assert marker.arrow_angle_deg is not None
        self.assertLess(abs(marker.arrow_angle_deg), 20.0)
        self.assertNotAlmostEqual(marker.score, 0.75, places=2)

    def test_hud_icons_are_ignored_and_world_ring_is_found(self) -> None:
        """The live miss: HUD yellow at the tracker and top-right, real ring near (219, 312)."""
        frame = np.full((720, 1280, 3), (90, 170, 140), dtype=np.uint8)
        for center in ((133, 173), (169, 175), (367, 179), (1225, 71)):
            cv2.circle(frame, center, 8, (114, 233, 255), -1)
        ring = (219, 312)
        cv2.circle(frame, ring, 12, (114, 233, 255), 4)
        cv2.circle(frame, ring, 5, (214, 231, 234), -1)
        arrow = np.array([[200, 312], [188, 306], [190, 312], [188, 318]], dtype=np.int32)
        cv2.fillPoly(frame, [arrow], (161, 241, 255))
        marker = find_quest_marker(frame)
        self.assertIsNotNone(marker)
        assert marker is not None
        self.assertLess(abs(marker.x - 219), 16)
        self.assertLess(abs(marker.y - 312), 16)
        self.assertGreater(marker.score, 0.3)
        self.assertNotAlmostEqual(marker.score, 0.75, places=2)
        self.assertIsNotNone(marker.arrow_angle_deg)
        assert marker.arrow_angle_deg is not None
        self.assertGreater(abs(marker.arrow_angle_deg), 90)

    def test_sweep_index_stops_at_the_last_step(self) -> None:
        self.assertEqual(sweep_index(0), 1)
        self.assertEqual(sweep_index(7), 8)
        self.assertEqual(sweep_index(8), 8)
        self.assertEqual(SEARCH_STEPS, 8)

    def test_beige_floor_and_solid_yellow_disk_are_ignored(self) -> None:
        frame = self._measured_marker_frame()
        # Paint over the real marker, leave the beige floor and grass, add a solid disk.
        cv2.circle(frame, (700, 280), 28, (140, 170, 200), -1)
        cv2.circle(frame, (400, 300), 18, (114, 233, 255), -1)
        self.assertIsNone(find_quest_marker(frame))

    def test_black_center_ring_is_not_the_quest_marker(self) -> None:
        frame = np.full((720, 1280, 3), (140, 170, 200), dtype=np.uint8)
        cv2.circle(frame, (700, 280), 16, (114, 233, 255), 4)
        cv2.circle(frame, (700, 280), 4, (8, 8, 8), -1)
        self.assertIsNone(find_quest_marker(frame))


class DecisionTests(unittest.TestCase):
    def test_missing_marker_searches_then_stops(self) -> None:
        searching = decide_follow(
            frame_width=1280, frame_height=720, marker=None, distance_m=None,
            interact_ready=False, dialogue_kind="", previous_nudge=0,
            search_steps=0, max_search_steps=4, stuck=False, stuck_attempts=0,
            max_stuck_attempts=3, stop_meters=2.0,
        )
        self.assertEqual(searching.camera_dx, SEARCH_YAW_PX)
        self.assertEqual(SEARCH_STEPS, 8)
        self.assertEqual(SEARCH_YAW_PX, 360)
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

    def test_arrow_and_screen_edge_steer_a_full_step(self) -> None:
        from quest.marker_vision import QuestMarker
        centered = QuestMarker(640, 360, 20, 0.8, arrow_angle_deg=0.0)
        turn = decide_follow(
            frame_width=1280, frame_height=720, marker=centered, distance_m=None,
            interact_ready=False, dialogue_kind="", previous_nudge=0,
            search_steps=0, max_search_steps=SEARCH_STEPS, stuck=False, stuck_attempts=0,
            max_stuck_attempts=3, stop_meters=2.0,
        )
        self.assertEqual(turn.camera_dx, SEARCH_YAW_PX)
        self.assertFalse(turn.hold_forward)
        ahead = QuestMarker(640, 360, 20, 0.8, arrow_angle_deg=-90.0)
        walk = decide_follow(
            frame_width=1280, frame_height=720, marker=ahead, distance_m=None,
            interact_ready=False, dialogue_kind="", previous_nudge=0,
            search_steps=0, max_search_steps=SEARCH_STEPS, stuck=False, stuck_attempts=0,
            max_stuck_attempts=3, stop_meters=2.0,
        )
        self.assertEqual(walk.camera_dx, 0)
        self.assertTrue(walk.hold_forward)
        clamped = QuestMarker(20, 360, 20, 0.8, arrow_angle_deg=0.0)
        edge = decide_follow(
            frame_width=1280, frame_height=720, marker=clamped, distance_m=None,
            interact_ready=False, dialogue_kind="", previous_nudge=0,
            search_steps=0, max_search_steps=SEARCH_STEPS, stuck=False, stuck_attempts=0,
            max_stuck_attempts=3, stop_meters=2.0,
        )
        self.assertEqual(edge.camera_dx, -SEARCH_YAW_PX)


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
        choice = localize_log("自动对话（推进键 F，选项：自动选第一项）")
        self.assertNotRegex(choice, r"[\u4e00-\u9fff]")
        self.assertIn("pick the first choice", choice)
