"""Auto Quest: confirmed talks, OCR-noise objectives, the tracking banner, and the retry ledger."""
from __future__ import annotations

import os
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

try:
    from tests._support import ensure_runtime_stubs
except ImportError:
    from _support import ensure_runtime_stubs

ensure_runtime_stubs()

import navigation.beacon_nav as bn_mod  # noqa: E402
from quest.approach import (  # noqa: E402
    SEARCH_MOVES,
    ApproachIO,
    approach_and_talk,
    approach_move,
    prompt_names_target,
)
from quest.follow import ObjectiveLedger  # noqa: E402
from quest.objective import (  # noqa: E402
    clean_tracker_line,
    objective_key,
    tracker_from_lines,
    tracking_target,
)


class PromptTests(unittest.TestCase):
    def test_target_name_with_ocr_slack(self) -> None:
        self.assertEqual(prompt_names_target("Mobai", "Mobai"), "target")
        self.assertEqual(prompt_names_target("Talk Mobal", "Mobai"), "target")
        self.assertEqual(prompt_names_target("[F]Mobai", "Mobai"), "target")

    def test_other_prompts_are_not_the_target(self) -> None:
        # Two-letter slices of "Mobai" used to match prompts like these.
        self.assertEqual(prompt_names_target("Chair", "Mobai"), "other")
        self.assertEqual(prompt_names_target("Move flowerpot", "Mobai"), "other")
        self.assertEqual(prompt_names_target("Yunguo", "Mobai"), "other")

    def test_unreadable_prompt(self) -> None:
        self.assertEqual(prompt_names_target("", "Mobai"), "unreadable")
        self.assertEqual(prompt_names_target(None, "Mobai"), "unreadable")
        self.assertEqual(prompt_names_target("·", "Mobai"), "unreadable")

    def test_chinese_names_keep_slice_tolerance(self) -> None:
        self.assertEqual(prompt_names_target("莎莎尼", "艾莎莎尼"), "target")
        self.assertEqual(prompt_names_target("莫白", "莫白"), "target")
        self.assertEqual(prompt_names_target("格连", "莫白"), "other")

    def test_quest_beacon_without_a_name_accepts_any_readable_prompt(self) -> None:
        self.assertEqual(prompt_names_target("Talk", ""), "target")


class MoveTests(unittest.TestCase):
    def test_bearing_ahead_steps_forward_without_turning(self) -> None:
        move = approach_move(0, 20)
        self.assertEqual((move.camera_dx, move.key), (0, "forward"))

    def test_bearing_to_the_left_turns_left_then_steps(self) -> None:
        move = approach_move(0, -400)
        self.assertLess(move.camera_dx, 0)
        self.assertEqual(move.key, "forward")
        self.assertLessEqual(abs(approach_move(0, 5000).camera_dx), 360)

    def test_search_pattern_without_bearing(self) -> None:
        self.assertEqual([approach_move(i, None) for i in range(len(SEARCH_MOVES))], list(SEARCH_MOVES))
        self.assertEqual(approach_move(len(SEARCH_MOVES), None), SEARCH_MOVES[0])
        self.assertEqual({move.key for move in SEARCH_MOVES}, {"forward", "back", "left", "right"})


class _Scene:
    """Scripted world: what the prompt shows after N moves, and when F opens a dialogue."""

    def __init__(self, prompts, opens_on_press=None, speaker=("unknown", ""), bearing=None, hud=False):
        self.prompts = list(prompts)
        self.opens_on_press = opens_on_press
        self.speaker_result = speaker
        self.bearing_value = bearing
        self.hud = hud
        self.moves = 0
        self.presses = 0
        self.dialogue = ""
        self.events: list[str] = []
        self.logs: list[str] = []
        self.stopped = False

    def capture(self):
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    def sleep(self, _seconds: float) -> None:
        return None

    def log(self, text: str, **_kwargs) -> None:
        self.logs.append(text)

    def io(self) -> ApproachIO:
        def read_prompt(_frame):
            return self.prompts[min(self.moves, len(self.prompts) - 1)]

        def tap(key, seconds):
            self.moves += 1
            self.events.append(f"tap:{key}")

        def press():
            self.presses += 1
            self.events.append("F")
            if self.opens_on_press is not None and self.presses >= self.opens_on_press:
                self.dialogue = "typing"

        return ApproachIO(
            read_prompt=read_prompt,
            dialogue_kind=lambda _frame: self.dialogue,
            bearing=lambda _frame: self.bearing_value,
            turn=lambda dx: self.events.append(f"turn:{dx}"),
            tap=tap,
            press_interact=press,
            speaker=lambda _frame: self.speaker_result,
            main_hud=lambda _frame: self.hud,
        )


def _run(scene: _Scene, target: str = "Mobai", **kwargs):
    return approach_and_talk(scene, target, scene.io(), deadline=time.monotonic() + 60, **kwargs)


class ApproachTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, {"PI_CLIENT_LANGUAGE": "en_us"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_no_prompt_never_presses_f(self) -> None:
        """The live failure: arrived next to Mobai, no prompt, F pressed anyway."""
        scene = _Scene([None])
        result = _run(scene)
        self.assertEqual(result.status, "no_prompt")
        self.assertEqual(scene.presses, 0)
        self.assertFalse(result.talked)
        self.assertEqual(result.moves, 8)
        self.assertTrue(any("Arrived but no interact prompt; adjusting" in line for line in scene.logs))

    def test_prompt_after_nudging_opens_the_talk(self) -> None:
        scene = _Scene([None, None, "Mobai"], opens_on_press=1)
        result = _run(scene)
        self.assertEqual(result.status, "talking")
        self.assertTrue(result.talked)
        self.assertEqual(result.presses, 1)
        self.assertEqual(result.moves, 2)
        self.assertEqual(scene.events[-1], "F")

    def test_prompt_for_something_else_is_not_pressed(self) -> None:
        scene = _Scene(["Chair", "Chair", "Mobai"], opens_on_press=1)
        result = _run(scene)
        self.assertTrue(result.talked)
        self.assertEqual(scene.presses, 1)
        self.assertTrue(any('the interact prompt is "Chair", not Mobai' in line for line in scene.logs))

    def test_press_without_dialogue_is_not_a_talk(self) -> None:
        scene = _Scene(["Mobai"], opens_on_press=None)
        result = _run(scene, max_moves=2)
        self.assertEqual(result.status, "no_dialogue")
        self.assertFalse(result.talked)
        self.assertEqual(result.presses, 3)
        self.assertTrue(any("no dialogue with Mobai opened" in line for line in scene.logs))

    def test_unreadable_prompt_is_pressed(self) -> None:
        scene = _Scene([""], opens_on_press=1)
        self.assertTrue(_run(scene).talked)

    def test_wrong_speaker_is_reported(self) -> None:
        scene = _Scene(["Mobai"], opens_on_press=1, speaker=("other", "Yunguo"))
        result = _run(scene)
        self.assertEqual(result.status, "wrong_dialogue")
        self.assertEqual(result.speaker, "Yunguo")
        self.assertFalse(result.talked)

    def test_bearing_turns_toward_the_target(self) -> None:
        scene = _Scene([None, "Mobai"], opens_on_press=1, bearing=-300)
        result = _run(scene)
        self.assertTrue(result.talked)
        self.assertLess(int(scene.events[0].split(":")[1]), 0)
        self.assertEqual(scene.events[1], "tap:forward")

    def test_open_dialogue_is_taken_over_without_pressing(self) -> None:
        scene = _Scene([None])
        scene.dialogue = "choice"
        result = _run(scene)
        self.assertEqual(result.status, "choice")
        self.assertEqual(scene.presses, 0)

    def test_stop_is_reported(self) -> None:
        scene = _Scene([None])
        scene.stopped = True
        self.assertEqual(_run(scene).status, "stopped")


class ObjectiveTextTests(unittest.TestCase):
    def test_ocr_variants_share_one_key(self) -> None:
        keys = {objective_key(text) for text in ("Searching for-Mobai", "Searching for Mobai O", "Searching for Mobai")}
        self.assertEqual(len(keys), 1)
        self.assertEqual(
            objective_key("O Talk to Mobai to start the dinner party o"),
            objective_key("Talk to Mobai to start the dinner party"),
        )

    def test_title_hyphen_is_kept(self) -> None:
        self.assertEqual(clean_tracker_line("First-Day Dinner"), "First-Day Dinner")
        self.assertEqual(clean_tracker_line("Searching for-Mobai"), "Searching for Mobai")
        self.assertEqual(clean_tracker_line("Collect wood 1/3"), "Collect wood 1/3")

    def test_tracking_banner_is_not_the_objective(self) -> None:
        self.assertEqual(tracking_target("Searching for-Mobai"), "Mobai")
        self.assertEqual(tracking_target("正在寻找莫白"), "莫白")
        self.assertEqual(tracking_target("Talk to Mobai"), "")
        tracker = tracker_from_lines(["134ms First-Day Dinner", "Talk to Mobai to start the dinner party", "Searching for Mobai O"])
        self.assertEqual(tracker.tracking, "Mobai")
        self.assertEqual(tracker.objective, "Talk to Mobai to start the dinner party")
        self.assertNotIn("Searching for Mobai", tracker.lines)
        banner_only = tracker_from_lines(["134ms First-Day Dinner", "Searching for-Mobai"])
        self.assertEqual(banner_only.tracking, "Mobai")
        self.assertEqual(banner_only.steps, ())


class LedgerTests(unittest.TestCase):
    def test_neighbor_then_quest_pin_then_ring_then_give_up(self) -> None:
        ledger = ObjectiveLedger(max_neighbor_navs=2, max_attempts=4)
        key = objective_key("Talk to Mobai to start the dinner party")
        self.assertEqual(ledger.route(key, names_neighbor=True).kind, "neighbor")
        ledger.get(key).neighbor_navs += 1
        self.assertEqual(ledger.route(key, names_neighbor=True).kind, "neighbor")
        ledger.get(key).neighbor_navs += 1
        route = ledger.route(key, names_neighbor=True)
        self.assertEqual(route.kind, "quest_pin")
        self.assertIn("2 tries", route.reason)
        ledger.get(key).quest_pin += 1
        self.assertEqual(ledger.route(key, names_neighbor=True).kind, "ring")
        ledger.get(key).ring += 1
        give_up = ledger.route(key, names_neighbor=True)
        self.assertEqual(give_up.kind, "give_up")
        self.assertTrue(give_up.reason)

    def test_real_talk_with_unchanged_objective_escalates_at_once(self) -> None:
        ledger = ObjectiveLedger()
        ledger.get("k").neighbor_navs += 1
        ledger.get("k").talks += 1
        route = ledger.route("k", names_neighbor=True)
        self.assertEqual(route.kind, "quest_pin")
        self.assertIn("did not change", route.reason)

    def test_objectives_without_a_neighbor_start_at_the_quest_pin(self) -> None:
        self.assertEqual(ObjectiveLedger().route("gather wood", names_neighbor=False).kind, "quest_pin")

    def test_attempt_cap(self) -> None:
        ledger = ObjectiveLedger(max_neighbor_navs=5, max_attempts=2)
        ledger.get("k").neighbor_navs = 2
        self.assertEqual(ledger.route("k", names_neighbor=True).kind, "give_up")


class _PillRuntime:
    def __init__(self, text: str) -> None:
        self.text = text
        self.logs: list[str] = []

    def ocr(self, **_kwargs):
        return [SimpleNamespace(text=self.text, box=(870, 400, 80, 20))]

    def find_text(self, keywords, **_kwargs):
        return SimpleNamespace(text=self.text) if any(k in self.text for k in keywords) else None

    def log(self, text: str, **_kwargs) -> None:
        self.logs.append(text)


class ArrivalTests(unittest.TestCase):
    def _detect(self, text: str, target: str) -> bool:
        nav = bn_mod.BeaconNavigator.__new__(bn_mod.BeaconNavigator)
        nav.runtime = _PillRuntime(text)
        nav._f_tpl = object()
        with mock.patch.object(bn_mod, "_match_template", return_value=(850, 420, 0.9)):
            return nav.detect_target_interact(np.zeros((720, 1280, 3), dtype=np.uint8), target)

    def test_latin_names_need_the_whole_name(self) -> None:
        self.assertTrue(self._detect("Mobai", "Mobai"))
        self.assertTrue(self._detect("Mobal", "Mobai"))
        self.assertFalse(self._detect("Chair", "Mobai"))
        self.assertFalse(self._detect("Move", "Mobai"))

    def test_chinese_names_keep_slices(self) -> None:
        self.assertTrue(self._detect("莎莎尼", "艾莎莎尼"))

    def test_speaker_plate(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertTrue(bn_mod.dialogue_speaker_compatible(_PillRuntime("Mobai"), frame, "Mobai"))
        self.assertTrue(bn_mod.dialogue_speaker_compatible(_PillRuntime(""), frame, "Mobai"))
        other = _PillRuntime("Yunguo")
        self.assertFalse(bn_mod.dialogue_speaker_compatible(other, frame, "Mobai"))
        self.assertTrue(other.logs)
        self.assertFalse(bn_mod.dialogue_speaker_compatible(_PillRuntime("格连"), frame, "莫白"))


if __name__ == "__main__":
    unittest.main()
