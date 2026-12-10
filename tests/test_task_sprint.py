"""Auto-Sprint in tasks: map navigation, Auto Quest's ring walk, and the shared movement mark."""
from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

try:
    from tests._support import ensure_paths
except ImportError:
    from _support import ensure_paths

ensure_paths()

from action import follow_quest as fq_mod
from game_keys import GameKeys
import mouse_guard as mg
from navigation import beacon_nav as bn_mod
from quest import approach as approach_mod
from quest.approach import TalkAttempt
from quest.dialogue import DialogueResult
from quest.objective import TrackerText
from quest.sprint import SPRINT_FAR_M, SPRINT_NEAR_M, RingSprint, sprint_step


class _FakeKernel:
    """Named events as CreateEventW / OpenEventW / CloseHandle see them."""

    def __init__(self) -> None:
        self.handles: dict[int, str] = {}
        self._next = 1

    def _open(self, name: str) -> int:
        handle = self._next
        self._next += 1
        self.handles[handle] = name
        return handle

    def CreateEventW(self, _attrs, _manual, _initial, name):
        return self._open(name)

    def OpenEventW(self, _access, _inherit, name):
        return self._open(name) if name in self.handles.values() else 0

    def CloseHandle(self, handle):
        self.handles.pop(handle, None)
        return 1


class _Clock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(0.0, float(seconds))


class _Done:
    def wait(self):
        return SimpleNamespace(succeeded=True)


class _Keys:
    def __init__(self, clock: _Clock | None = None) -> None:
        self.clock = clock
        self.events: list[tuple[str, int, float]] = []

    def _stamp(self) -> float:
        return self.clock.now if self.clock is not None else 0.0

    def post_key_down(self, code):
        self.events.append(("down", code, self._stamp()))
        return _Done()

    def post_key_up(self, code):
        self.events.append(("up", code, self._stamp()))
        return _Done()

    def post_click_key(self, code):
        self.events.append(("click", code, self._stamp()))
        return _Done()

    def shift_downs(self) -> list[float]:
        return [at for kind, code, at in self.events if kind == "down" and code == bn_mod.VK_LSHIFT]


class SprintStepTests(unittest.TestCase):
    def test_starts_only_after_walking_toward_a_far_ring(self) -> None:
        far = SPRINT_FAR_M + 5
        self.assertEqual(sprint_step(running=False, walking_s=2.0, distance_m=far, since_toggle_s=9.0), "start")
        self.assertEqual(sprint_step(running=False, walking_s=0.5, distance_m=far, since_toggle_s=9.0), "")
        self.assertEqual(sprint_step(running=False, walking_s=None, distance_m=far, since_toggle_s=9.0), "")
        self.assertEqual(sprint_step(running=False, walking_s=2.0, distance_m=None, since_toggle_s=9.0), "")
        self.assertEqual(sprint_step(running=False, walking_s=2.0, distance_m=SPRINT_NEAR_M + 1, since_toggle_s=9.0), "")
        self.assertEqual(sprint_step(running=False, walking_s=2.0, distance_m=far, since_toggle_s=0.5), "")

    def test_leaves_sprint_close_to_the_ring_and_ignores_a_hidden_icon(self) -> None:
        self.assertEqual(sprint_step(running=True, walking_s=3.0, distance_m=SPRINT_NEAR_M, since_toggle_s=2.0), "stop")
        self.assertEqual(sprint_step(running=True, walking_s=3.0, distance_m=SPRINT_FAR_M, since_toggle_s=2.0), "")
        self.assertEqual(sprint_step(running=True, walking_s=3.0, distance_m=None, since_toggle_s=2.0), "")
        self.assertEqual(sprint_step(running=None, walking_s=3.0, distance_m=SPRINT_FAR_M + 9, since_toggle_s=9.0), "")


class RingSprintTests(unittest.TestCase):
    def _sprint(self, enabled: bool, running):
        taps: list[str] = []
        return RingSprint(enabled, running=lambda _frame: running, toggle=lambda: taps.append("shift")), taps

    def test_disabled_never_taps(self) -> None:
        sprint, taps = self._sprint(False, False)
        sprint.walking(True, 0.0)
        sprint.walking(True, 5.0)
        self.assertEqual(sprint.update(object(), 40.0, 5.0), "")
        self.assertFalse(sprint.leave(object(), 5.0))
        self.assertEqual(taps, [])

    def test_enabled_walk_timer_starts_with_forward_held(self) -> None:
        sprint, taps = self._sprint(True, False)
        sprint.walking(True, 10.0)
        sprint.walking(False, 10.9)
        sprint.walking(True, 11.0)
        self.assertEqual(sprint.update(object(), 40.0, 11.5), "")
        self.assertEqual(sprint.update(object(), 40.0, 12.2), "start")
        self.assertEqual(taps, ["shift"])

    def test_leave_taps_only_while_running(self) -> None:
        walking, taps = self._sprint(True, False)
        self.assertFalse(walking.leave(object(), 1.0))
        hidden, _ = self._sprint(True, None)
        self.assertFalse(hidden.leave(object(), 1.0))
        running, taps = self._sprint(True, True)
        self.assertTrue(running.leave(object(), 1.0))
        self.assertEqual(taps, ["shift"])


class TaskMovementMarkTests(unittest.TestCase):
    def test_mark_lives_while_a_holder_keeps_it(self) -> None:
        kernel = _FakeKernel()
        with mock.patch.object(mg, "_apis", return_value=(None, kernel)):
            self.assertFalse(mg.task_drives_movement())
            with mg.task_movement():
                self.assertTrue(mg.task_drives_movement())
                with mg.task_movement():
                    self.assertTrue(mg.task_drives_movement())
                self.assertTrue(mg.task_drives_movement())
            self.assertFalse(mg.task_drives_movement())
        self.assertEqual(kernel.handles, {})

    def test_no_win32_means_no_mark(self) -> None:
        with mock.patch.object(mg, "_apis", return_value=None):
            with mg.task_movement():
                self.assertFalse(mg.task_drives_movement())


class _NavRuntime:
    def __init__(self, clock: _Clock, run_s: float, context=None) -> None:
        self.clock = clock
        self.end = clock.now + run_s
        self.controller = _Keys(clock)
        self.capture_vertical_scale = 1.0
        self.context = context
        self.marked: list[bool] = []

    @property
    def stopped(self) -> bool:
        return self.clock.now >= self.end

    def _foreground_guard(self, **_kwargs) -> None:
        pass

    def _foreground_input(self):
        return SimpleNamespace(foreground=lambda: True, _down=lambda _b: None, _up=lambda _b: None, release=lambda: None)

    def capture(self):
        self.marked.append(mg.task_drives_movement())
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    def log(self, *_args, **_kwargs) -> None:
        pass

    def find_text(self, *_args, **_kwargs):
        return None


class _Context:
    def __init__(self, value) -> None:
        self.value = value

    def get_node_data(self, name):
        if name != bn_mod.AUTO_SPRINT_NODE or self.value is None:
            return None
        return {"action": {"param": {"custom_action_param": {"value": self.value}}}}


class NavigatorSprintTests(unittest.TestCase):
    def _navigate(self, *, sprint=None, context=None, sprinting: bool = False, run_s: float = 3.0) -> _NavRuntime:
        clock = _Clock()
        runtime = _NavRuntime(clock, run_s, context)
        nav = bn_mod.BeaconNavigator(runtime, sprint=sprint)
        nav._beacon_tpl = np.zeros((8, 8, 3), dtype=np.uint8)
        nav.detect_beacon = lambda _frame: (640, 240, 0.95)
        nav.detect_target_interact = lambda _frame, _name: False
        timers = SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep)
        kernel = _FakeKernel()
        with ExitStack() as stack:
            for target, value in (
                ("wall_time", timers),
                ("task_time", timers),
                ("_is_dialogue_open", lambda _f: False),
                ("_has_jump_prompt", lambda *_a, **_k: False),
                ("_is_sprinting", lambda *_a, **_k: sprinting),
                ("relative_camera", lambda *_a, **_k: None),
                ("_compute_pitch_dy", lambda *_a, **_k: 0),
                ("_scene_motion", lambda *_a, **_k: 6.0),
                ("_shoreline_water_metrics", lambda *_a, **_k: (0.0, 0.0, 0.0)),
                ("_water_side_bias", lambda *_a, **_k: 0),
            ):
                stack.enter_context(mock.patch.object(bn_mod, target, value))
            stack.enter_context(mock.patch.object(mg, "_apis", return_value=(None, kernel)))
            self.assertFalse(nav.navigate_to("Mobai", timeout_s=30.0))
            self.assertFalse(mg.task_drives_movement())
        return runtime

    def test_option_off_never_starts_sprint(self) -> None:
        runtime = self._navigate(sprint=False)
        self.assertEqual(runtime.controller.shift_downs(), [])

    def test_option_on_sprints_after_the_minimum_walk(self) -> None:
        runtime = self._navigate(sprint=True)
        downs = runtime.controller.shift_downs()
        self.assertTrue(downs)
        self.assertGreaterEqual(downs[0] - 100.0, bn_mod.SPRINT_MIN_WALK_S)

    def test_already_sprinting_is_left_alone_on_an_open_run(self) -> None:
        runtime = self._navigate(sprint=True, sprinting=True)
        self.assertEqual(runtime.controller.shift_downs(), [])

    def test_navigation_holds_the_movement_mark(self) -> None:
        runtime = self._navigate(sprint=False, run_s=0.5)
        self.assertTrue(runtime.marked)
        self.assertTrue(all(runtime.marked))

    def test_default_reads_the_shared_option(self) -> None:
        self.assertTrue(self._navigate(context=_Context(True)).controller.shift_downs())
        self.assertEqual(self._navigate(context=_Context(False)).controller.shift_downs(), [])
        self.assertEqual(self._navigate(context=_Context(None)).controller.shift_downs(), [])
        self.assertFalse(bn_mod.auto_sprint_enabled(None))


class _QuestRuntime:
    def __init__(self) -> None:
        self.controller = _Keys()
        self.capture_vertical_scale = 1.0
        self.ui = None
        self.logs: list[str] = []

    @property
    def stopped(self) -> bool:
        return False

    def capture(self):
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    def sleep(self, _seconds: float) -> None:
        pass

    def ocr(self, **_kwargs):
        return []

    def log(self, text: str, **_kwargs) -> None:
        self.logs.append(text)


class FollowQuestSprintTests(unittest.TestCase):
    def _talk_to_nearby_neighbor(self, enabled: bool) -> tuple[_QuestRuntime, list[list[tuple[str, int, float]]]]:
        runtime = _QuestRuntime()
        seen_before_approach: list[list[tuple[str, int, float]]] = []

        def approach(_runtime, _target, _io, **_kwargs):
            seen_before_approach.append(list(runtime.controller.events))
            return TalkAttempt("choice")

        tracker = TrackerText(title="", steps=("Talk to Mobai",), lines=("Talk to Mobai",))
        with ExitStack() as stack:
            for target, value in (
                ("Runtime", lambda *_a, **_k: runtime),
                ("GameKeys", lambda _context: GameKeys()),
                ("DialogueDetector", lambda: SimpleNamespace(ready=True, detect=lambda *_a, **_k: None)),
                ("_read_tracker", lambda _rt, _frame: tracker),
                ("_log_name_match", lambda *_a, **_k: None),
                ("match_neighbor_lines", lambda _lines: SimpleNamespace(name="Mobai")),
                ("read_interact_prompt", lambda *_a, **_k: "Mobai"),
                ("auto_sprint_enabled", lambda _context: enabled),
                ("sprint_button_state", lambda *_a, **_k: True),
                ("approach_and_talk", approach),
                ("read_through", lambda *_a, **_k: DialogueResult("closed", 0, 0)),
            ):
                stack.enter_context(mock.patch.object(fq_mod, target, value))
            param = {"max_objectives": 1}
            ok = fq_mod.FollowQuestMarkerAction().run(object(), SimpleNamespace(custom_action_param=param, node_name="MaaPetit_FollowQuest"))
        self.assertTrue(ok)
        self.assertEqual(len(seen_before_approach), 1)
        return runtime, seen_before_approach

    def test_sprint_is_left_before_the_approach_taps(self) -> None:
        runtime, before = self._talk_to_nearby_neighbor(True)
        shift = [event[:2] for event in before[0] if event[1] == bn_mod.VK_LSHIFT]
        self.assertEqual(shift, [("down", bn_mod.VK_LSHIFT), ("up", bn_mod.VK_LSHIFT)])
        self.assertEqual(runtime.controller.shift_downs(), [0.0])

    def test_option_off_never_touches_shift(self) -> None:
        runtime, _ = self._talk_to_nearby_neighbor(False)
        self.assertEqual(runtime.controller.shift_downs(), [])

    def test_approach_taps_only_movement_keys(self) -> None:
        taps: list[str] = []
        io = approach_mod.ApproachIO(
            read_prompt=lambda _frame: None,
            dialogue_kind=lambda _frame: "",
            bearing=lambda _frame: None,
            turn=lambda _dx: None,
            tap=lambda key, _seconds: taps.append(key),
            press_interact=lambda: None,
        )
        runtime = SimpleNamespace(stopped=False, capture=lambda: object(), sleep=lambda _s: None, log=lambda *_a, **_k: None)
        approach_mod.approach_and_talk(runtime, "Mobai", io, deadline=float("inf"))
        self.assertTrue(taps)
        self.assertTrue(set(taps) <= {"forward", "back", "left", "right"})


if __name__ == "__main__":
    unittest.main()
