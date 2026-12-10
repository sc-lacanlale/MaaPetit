"""Quest-marker steering, color detection, and English log selection."""
from __future__ import annotations

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

try:
    from tests._support import ensure_runtime_stubs
except ImportError:
    from _support import ensure_runtime_stubs

ensure_runtime_stubs()

import cv2  # noqa: E402
from game_keys import Binding  # noqa: E402
from log_i18n import english_logs, localize_log  # noqa: E402
import navigation.beacon_nav as bn_mod  # noqa: E402
import quest.npc_names as npc_mod  # noqa: E402
from quest.follow import (  # noqa: E402
    SEARCH_STEPS,
    SEARCH_YAW_PX,
    MarkerTrack,
    PromptWatch,
    StuckWatch,
    decide_follow,
    sweep_index,
)
from quest.marker_vision import (  # noqa: E402
    QuestMarker,
    analyze_quest_marker,
    find_marker_candidates,
    find_quest_marker,
    parse_distance_meters,
)
from quest.npc_names import (  # noqa: E402
    format_candidates,
    match_neighbor,
    match_neighbor_lines,
    name_source,
    neighbor_names,
    rank_neighbors,
)
from quest.objective import lines_from_hits, objective_from_lines, tracker_from_hits  # noqa: E402
from quest.track_steer import camera_nudge_px, hold_forward  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "quest" / "first_day_dinner_720p.jpg"
RING_BGR = (114, 233, 255)  # RGB 255,233,114
BAND_BGR = (88, 146, 158)  # RGB 158,146,88
DOT_BGR = (214, 231, 234)  # RGB 234,231,214


def _hit(text: str, box: tuple[int, int, int, int]) -> SimpleNamespace:
    return SimpleNamespace(text=text, box=box, score=0.9)


def _paint_marker(frame: np.ndarray, center: tuple[int, int], arrow: int) -> None:
    """Quest ring at native 720p scale: dot, dark band, yellow ring, arrow 1.6–2.2 R out."""
    cv2.circle(frame, center, 16, RING_BGR, 8)  # yellow 12..20 px
    cv2.circle(frame, center, 8, BAND_BGR, 8)  # dark band 4..12 px
    cv2.circle(frame, center, 3, DOT_BGR, -1)
    x, y = center
    tip = np.array([[x + arrow * 32, y - 8], [x + arrow * 44, y], [x + arrow * 32, y + 8]], dtype=np.int32)
    cv2.fillPoly(frame, [tip], RING_BGR)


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
        step = objective_from_lines([
            "133ms",
            "First-Day Dinner",
            "Talk to Mobai to start the dinner party",
        ])
        self.assertEqual(step, "Talk to Mobai to start the dinner party")
        self.assertEqual(objective_from_lines(["133ms First-Day Dinner"]), "First-Day Dinner")
        self.assertEqual(objective_from_lines(["302ms First-Day Dinner O"]), "First-Day Dinner")
        self.assertIsNone(match_neighbor("133ms First-Day Dinner"))
        self.assertIsNone(match_neighbor("302ms First-Day Dinner O"))
        self.assertIsNone(match_neighbor("134ms First-Day Dinner HOME L"))
        hit = match_neighbor(step)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.name, "Mobai")
        self.assertEqual(hit.zh_cn, "莫白")
        self.assertEqual(hit.npc_id, 1007)
        slipped = match_neighbor("Talk to Mobal to start the dinner party")
        self.assertIsNotNone(slipped)
        assert slipped is not None
        self.assertEqual(slipped.en, "Mobai")
        self.assertEqual(match_neighbor("Find Yunguo").en, "Yunguo")
        self.assertEqual(match_neighbor("Visit Rebella later").en, "Rebella")
        self.assertEqual(match_neighbor("Give Glenn the soup").en, "Glenn")

    def test_live_ocr_line_resolves_mobai(self) -> None:
        """The exact line from the failed run, ping and title still attached."""
        line = "133ms First-Day Dinner Talk to Mobai to start the dinner party"
        self.assertEqual(match_neighbor(line).en, "Mobai")
        self.assertEqual(match_neighbor_lines(["134ms", "First-DayDinner", "Talk to Mobai to start"]).en, "Mobai")

    def test_shipped_table_works_without_the_datamine(self) -> None:
        """Release packages have no data/CozyGameData; the shipped table must carry the names."""
        npc_mod._loaded.cache_clear()
        try:
            with mock.patch.object(npc_mod, "_DATA", Path("/nonexistent/CozyGameData")):
                self.assertEqual(name_source(), "table")
                self.assertEqual(match_neighbor("Talk to Mobai to start the dinner party").en, "Mobai")
            npc_mod._loaded.cache_clear()
            with mock.patch.object(npc_mod, "_DATA", Path("/nonexistent/CozyGameData")), \
                    mock.patch.object(npc_mod, "_TABLE", Path("/nonexistent/neighbor_names.json")):
                self.assertEqual(name_source(), "missing")
                self.assertIsNone(match_neighbor("Talk to Mobai to start the dinner party"))
        finally:
            npc_mod._loaded.cache_clear()

    def test_only_navigable_neighbors_match_by_default(self) -> None:
        navigable = neighbor_names(navigable_only=True)
        self.assertGreaterEqual(len(navigable), 10)
        self.assertTrue(all(npc.navigable for npc in navigable))
        self.assertIn("Mobai", {npc.en for npc in navigable})
        shopkeepers = [npc for npc in neighbor_names() if not npc.navigable and npc.en]
        self.assertTrue(shopkeepers)
        for npc in shopkeepers:
            hit = match_neighbor(f"Talk to {npc.en}")
            if hit is not None:
                self.assertTrue(hit.navigable, npc.en)

    def test_candidates_are_ranked_with_scores(self) -> None:
        scores = rank_neighbors("Talk to Mobal to start the dinner party")
        self.assertTrue(scores)
        self.assertEqual(scores[0].name, "Mobai")
        self.assertGreaterEqual(scores[0].score, 0.8)
        self.assertEqual(scores, sorted(scores, key=lambda item: -item.score))
        text = format_candidates(scores)
        self.assertIn("Mobai", text)
        self.assertRegex(text, r"\d\.\d\d")

    def test_chinese_and_unrelated_lines(self) -> None:
        hit = match_neighbor("去找莫白问问晚饭")
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.zh_cn, "莫白")
        self.assertIsNone(match_neighbor("Go home and cook dinner"))
        self.assertIsNone(match_neighbor("The maximum score is 500"))

    def test_measured_yellow_is_not_the_cyan_beacon(self) -> None:
        # beacon_nav tracks a cyan bullseye template. Ocean/sky masks use hue 94–125.
        # The measured quest ring is hue 25 and must not satisfy that mask.
        pixel = np.uint8([[RING_BGR]])
        hue, saturation, value = (int(channel) for channel in cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0])
        self.assertFalse(94 <= hue <= 125 and saturation >= 40)
        self.assertTrue(20 <= hue <= 32 and 100 <= saturation <= 200 and value >= 220)


class TrackerTextTests(unittest.TestCase):
    def test_pieces_on_one_row_are_joined_left_to_right(self) -> None:
        hits = [
            _hit("Talk to Mobai to start the dinner party", (40, 78, 300, 22)),
            _hit("First-Day Dinner", (70, 40, 140, 24)),
            _hit("134ms", (14, 42, 46, 20)),
        ]
        self.assertEqual(
            lines_from_hits(hits),
            ["134ms First-Day Dinner", "Talk to Mobai to start the dinner party"],
        )
        tracker = tracker_from_hits(hits)
        self.assertEqual(tracker.title, "First-Day Dinner")
        self.assertEqual(tracker.steps, ("Talk to Mobai to start the dinner party",))
        self.assertEqual(tracker.objective, "Talk to Mobai to start the dinner party")

    def test_title_only_tracker(self) -> None:
        tracker = tracker_from_hits([_hit("88ms", (14, 42, 40, 20)), _hit("Harvest Festival", (64, 40, 150, 24))])
        self.assertEqual(tracker.title, "Harvest Festival")
        self.assertEqual(tracker.steps, ())


class MarkerTests(unittest.TestCase):
    def test_distance_labels(self) -> None:
        self.assertEqual(parse_distance_meters("5m"), 5.0)
        self.assertEqual(parse_distance_meters("12.5 m"), 12.5)
        self.assertIsNone(parse_distance_meters("Talk to Mobai"))
        self.assertIsNone(parse_distance_meters("0m"))

    def _measured_marker_frame(self) -> np.ndarray:
        """720p frame with the English-client ring structure measured from a native crop."""
        frame = np.full((720, 1280, 3), (140, 170, 200), dtype=np.uint8)  # beige stone
        cv2.rectangle(frame, (80, 420), (520, 700), (40, 160, 90), -1)  # yellow-green ground
        cv2.circle(frame, (980, 160), 70, (50, 190, 120), -1)
        _paint_marker(frame, (700, 280), arrow=1)
        return frame

    def test_measured_english_client_ring_is_found(self) -> None:
        marker = find_quest_marker(self._measured_marker_frame())
        self.assertIsNotNone(marker)
        assert marker is not None
        self.assertLess(abs(marker.x - 700), 4)
        self.assertLess(abs(marker.y - 280), 4)
        self.assertGreaterEqual(marker.radius, 15)
        self.assertLessEqual(marker.radius, 24)
        self.assertGreater(marker.score, 0.9)
        self.assertIsNotNone(marker.arrow_angle_deg)
        assert marker.arrow_angle_deg is not None
        self.assertLess(abs(marker.arrow_angle_deg), 15.0)

    def test_real_first_day_dinner_frame(self) -> None:
        """Live English-client frame: ring left of the tree at about (218, 313), arrow pointing left."""
        frame = cv2.imread(str(FIXTURE))
        self.assertIsNotNone(frame, FIXTURE)
        marker, mask = analyze_quest_marker(frame)
        self.assertIsNotNone(marker)
        assert marker is not None
        self.assertLess(abs(marker.x - 218), 4)
        self.assertLess(abs(marker.y - 313), 4)
        self.assertGreater(marker.score, 0.9)
        self.assertIsNotNone(marker.arrow_angle_deg)
        assert marker.arrow_angle_deg is not None
        self.assertGreater(abs(marker.arrow_angle_deg), 160.0)
        self.assertEqual(mask.shape, frame.shape[:2])
        self.assertGreater(int(mask[313, 218 + 11]), 0)
        candidates, _ = find_marker_candidates(frame)
        self.assertEqual(len(candidates), 1)

    def test_real_frame_without_the_ring_has_no_marker(self) -> None:
        frame = cv2.imread(str(FIXTURE))
        self.assertIsNotNone(frame, FIXTURE)
        fill = tuple(int(value) for value in frame[340, 260])
        cv2.circle(frame, (218, 313), 30, fill, -1)
        self.assertIsNone(find_quest_marker(frame))
        self.assertEqual(find_marker_candidates(frame)[0], [])

    def test_real_frame_survives_a_1024_round_trip(self) -> None:
        frame = cv2.imread(str(FIXTURE))
        small = cv2.resize(frame, (1024, 576), interpolation=cv2.INTER_AREA)
        restored = cv2.resize(small, (1280, 720), interpolation=cv2.INTER_LINEAR)
        marker = find_quest_marker(restored)
        self.assertIsNotNone(marker)
        assert marker is not None
        self.assertLess(abs(marker.x - 218), 6)
        self.assertLess(abs(marker.y - 313), 6)

    def test_hud_icons_are_ignored_and_world_ring_is_found(self) -> None:
        """The live miss: HUD yellow at the tracker and top-right, real ring near (219, 312)."""
        frame = np.full((720, 1280, 3), (90, 170, 140), dtype=np.uint8)
        for center in ((133, 173), (169, 175), (367, 179), (1225, 71)):
            cv2.circle(frame, center, 8, RING_BGR, -1)
        _paint_marker(frame, (219, 312), arrow=-1)
        marker = find_quest_marker(frame)
        self.assertIsNotNone(marker)
        assert marker is not None
        self.assertLess(abs(marker.x - 219), 4)
        self.assertLess(abs(marker.y - 312), 4)
        self.assertIsNotNone(marker.arrow_angle_deg)
        assert marker.arrow_angle_deg is not None
        self.assertGreater(abs(marker.arrow_angle_deg), 160)

    def test_sweep_index_stops_at_the_last_step(self) -> None:
        self.assertEqual(sweep_index(0), 1)
        self.assertEqual(sweep_index(7), 8)
        self.assertEqual(sweep_index(8), 8)
        self.assertEqual(SEARCH_STEPS, 8)

    def test_beige_floor_and_solid_yellow_disk_are_ignored(self) -> None:
        frame = self._measured_marker_frame()
        # Paint over the real marker, leave the beige floor and grass, add a solid disk.
        cv2.circle(frame, (700, 280), 48, (140, 170, 200), -1)
        cv2.circle(frame, (400, 300), 18, RING_BGR, -1)
        self.assertIsNone(find_quest_marker(frame))

    def test_plain_yellow_ring_without_band_and_dot_is_ignored(self) -> None:
        frame = np.full((720, 1280, 3), (140, 170, 200), dtype=np.uint8)
        cv2.circle(frame, (700, 280), 16, RING_BGR, 8)
        self.assertIsNone(find_quest_marker(frame))

    def test_black_center_ring_is_not_the_quest_marker(self) -> None:
        frame = np.full((720, 1280, 3), (140, 170, 200), dtype=np.uint8)
        cv2.circle(frame, (700, 280), 16, RING_BGR, 4)
        cv2.circle(frame, (700, 280), 4, (8, 8, 8), -1)
        self.assertIsNone(find_quest_marker(frame))


class TemporalGuardTests(unittest.TestCase):
    def test_marker_needs_two_frames_in_the_same_place(self) -> None:
        track = MarkerTrack()
        first = QuestMarker(400, 300, 14, 0.9)
        self.assertIsNone(track.update(first))
        self.assertEqual(track.hits, 1)
        self.assertIs(track.update(QuestMarker(410, 304, 14, 0.9)).x, 410)

    def test_jumping_hits_never_confirm(self) -> None:
        track = MarkerTrack()
        for x, y in ((200, 300), (900, 200), (300, 600), (1100, 500)):
            self.assertIsNone(track.update(QuestMarker(x, y, 14, 0.62)))
            self.assertEqual(track.hits, 1)

    def test_camera_turn_widens_the_allowed_jump(self) -> None:
        track = MarkerTrack()
        track.update(QuestMarker(400, 300, 14, 0.9))
        self.assertIsNotNone(track.update(QuestMarker(600, 300, 14, 0.9), camera_dx=-90))

    def test_two_misses_drop_the_anchor(self) -> None:
        track = MarkerTrack()
        track.update(QuestMarker(400, 300, 14, 0.9))
        track.update(None)
        self.assertEqual(track.hits, 1)
        track.update(None)
        self.assertEqual(track.hits, 0)
        self.assertIsNone(track.update(QuestMarker(400, 300, 14, 0.9)))

    def test_prompt_needs_consecutive_frames(self) -> None:
        watch = PromptWatch()
        self.assertFalse(watch.update(True))
        self.assertFalse(watch.update(False))
        self.assertFalse(watch.update(True))
        self.assertTrue(watch.update(True))


class DecisionTests(unittest.TestCase):
    def _decide(self, **overrides):
        args = dict(
            frame_width=1280, frame_height=720, marker=None, distance_m=None,
            interact_ready=False, dialogue_kind="", previous_nudge=0,
            search_steps=0, max_search_steps=SEARCH_STEPS, stuck=False, stuck_attempts=0,
            max_stuck_attempts=3, stop_meters=2.0,
        )
        args.update(overrides)
        return decide_follow(**args)

    def test_missing_marker_searches_then_stops(self) -> None:
        searching = self._decide(max_search_steps=4)
        self.assertEqual(searching.camera_dx, SEARCH_YAW_PX)
        self.assertEqual(SEARCH_STEPS, 8)
        self.assertEqual(SEARCH_YAW_PX, 360)
        self.assertFalse(searching.hold_forward)
        stopped = self._decide(search_steps=4, max_search_steps=4)
        self.assertEqual(stopped.stop, "no_marker")

    def test_unconfirmed_candidate_holds_still(self) -> None:
        waiting = self._decide(pending=True)
        self.assertEqual(waiting.camera_dx, 0)
        self.assertFalse(waiting.hold_forward)
        self.assertFalse(waiting.interact)
        self.assertEqual(waiting.note, "confirming")

    def test_distance_alone_never_presses_interact(self) -> None:
        ahead = QuestMarker(640, 360, 14, 0.9, arrow_angle_deg=-90.0)
        close = self._decide(marker=ahead, distance_m=1.0)
        self.assertFalse(close.interact)
        self.assertTrue(close.hold_forward)
        ready = self._decide(marker=ahead, distance_m=1.0, interact_ready=True)
        self.assertTrue(ready.interact)
        self.assertFalse(ready.hold_forward)

    def test_choice_and_narration_go_to_the_dialogue_reader(self) -> None:
        choice = self._decide(dialogue_kind="choice", max_search_steps=4)
        self.assertEqual((choice.stop, choice.advance_dialogue), ("", True))
        self.assertTrue(self._decide(dialogue_kind="typing", max_search_steps=4).advance_dialogue)

    def test_stuck_sidesteps_then_gives_up(self) -> None:
        watch = StuckWatch(window_s=4.0, min_drop_m=0.4)
        self.assertFalse(watch.stuck(0.0, 8.0))
        self.assertFalse(watch.stuck(2.0, 7.9))
        self.assertTrue(watch.stuck(4.0, 7.8))
        marker = QuestMarker(700, 280, 16, 0.8)
        step = self._decide(marker=marker, distance_m=7.8, stuck=True, max_search_steps=4)
        self.assertEqual(step.sidestep, "left")
        give_up = self._decide(marker=marker, distance_m=7.8, stuck=True, stuck_attempts=3, max_search_steps=4)
        self.assertEqual(give_up.stop, "stuck")

    def test_arrow_and_screen_edge_steer_a_full_step(self) -> None:
        turn = self._decide(marker=QuestMarker(640, 360, 20, 0.8, arrow_angle_deg=0.0))
        self.assertEqual(turn.camera_dx, SEARCH_YAW_PX)
        self.assertFalse(turn.hold_forward)
        walk = self._decide(marker=QuestMarker(640, 360, 20, 0.8, arrow_angle_deg=-90.0))
        self.assertEqual(walk.camera_dx, 0)
        self.assertTrue(walk.hold_forward)
        edge = self._decide(marker=QuestMarker(20, 360, 20, 0.8, arrow_angle_deg=0.0))
        self.assertEqual(edge.camera_dx, -SEARCH_YAW_PX)


class _MapRuntime:
    """The map finishes opening ``open_after`` captures after the first key press."""

    def __init__(self, open_after: int, game_keys=None) -> None:
        self.open_after = open_after
        self.pressed: list[int] = []
        self.captures_since_press = -1
        self.stopped = False
        self.logs: list[str] = []
        if game_keys is not None:
            self.game_keys = game_keys

    @property
    def map_open(self) -> bool:
        return 0 <= self.open_after <= self.captures_since_press

    def capture(self):
        if self.captures_since_press >= 0:
            self.captures_since_press += 1
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    def press_key(self, code: int, post_delay: float = 0.0) -> None:
        self.pressed.append(code)
        if self.captures_since_press < 0:
            self.captures_since_press = 0

    def click_text(self, *_args, **_kwargs):
        return None

    def sleep(self, _seconds: float) -> None:
        return None

    def ocr(self, **_kwargs):
        return [_hit("Backpack", (0, 0, 10, 10))]

    def log(self, message: str, **_kwargs) -> None:
        self.logs.append(message)


class OpenMapTests(unittest.TestCase):
    def _open(self, runtime: _MapRuntime) -> bool:
        with mock.patch.object(bn_mod, "_is_map_open", lambda rt, _frame: rt.map_open):
            return bn_mod.open_map(runtime)

    def test_slow_map_is_awaited_not_toggled_shut(self) -> None:
        runtime = _MapRuntime(open_after=5)
        self.assertTrue(self._open(runtime))
        self.assertEqual(runtime.pressed, [bn_mod.VK_M])

    def test_already_open_map_presses_nothing(self) -> None:
        runtime = _MapRuntime(open_after=0)
        runtime.captures_since_press = 0
        self.assertTrue(self._open(runtime))
        self.assertEqual(runtime.pressed, [])

    def test_configured_map_key_is_used(self) -> None:
        keys = SimpleNamespace(get=lambda name: Binding("key", 0x4E) if name == "map" else Binding("key", 0))
        runtime = _MapRuntime(open_after=2, game_keys=keys)
        self.assertTrue(self._open(runtime))
        self.assertEqual(runtime.pressed, [0x4E])

    def test_failure_logs_what_ocr_read(self) -> None:
        runtime = _MapRuntime(open_after=-1)
        with mock.patch.object(bn_mod, "MAP_OPEN_WAIT_S", 0.0):
            self.assertFalse(self._open(runtime))
        self.assertEqual(runtime.pressed[:2], [bn_mod.VK_M, bn_mod.VK_M])
        self.assertTrue(any("Backpack" in line for line in runtime.logs))

    def test_quest_tracking_uses_the_navigate_map_entry(self) -> None:
        runtime = _MapRuntime(open_after=-1)
        with mock.patch.object(bn_mod, "_enter_map_for_tracking", return_value="failed") as entry:
            self.assertFalse(bn_mod.start_active_quest_tracking(runtime))
        entry.assert_called_once_with(runtime, "")
        self.assertIn("未能打开地图界面，无法追踪当前任务。", runtime.logs)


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


if __name__ == "__main__":
    unittest.main()
