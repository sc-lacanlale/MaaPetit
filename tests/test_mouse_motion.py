from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from _support import ensure_runtime_stubs

ensure_runtime_stubs()

from navigation import controller as ctl


class _Session:
    def __init__(self, speed: str) -> None:
        self.speed = speed

    def mouse_motion_speed(self) -> str:
        return self.speed


class MouseMotionProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop(ctl._HUMANIZE_ENV_VAR, None)

    def test_default_is_single_shot(self) -> None:
        self.assertIsNone(ctl._resolve_motion_profile(None, None))
        self.assertIsNone(ctl._resolve_motion_profile(None, _Session("instant")))
        self.assertIsNone(ctl._resolve_motion_profile("unknown", None))

    def test_session_and_explicit_speeds_select_presets(self) -> None:
        self.assertIs(ctl._resolve_motion_profile(None, _Session("relaxed")), ctl._MOUSE_MOTION_PRESETS["relaxed"])
        self.assertIs(ctl._resolve_motion_profile(True, None), ctl._MOUSE_MOTION_PRESETS["natural"])
        self.assertIsNone(ctl._resolve_motion_profile(False, _Session("brisk")))

    def test_env_override_wins_over_session(self) -> None:
        os.environ[ctl._HUMANIZE_ENV_VAR] = "1"
        self.assertIs(ctl._resolve_motion_profile(None, _Session("instant")), ctl._MOUSE_MOTION_PRESETS["natural"])
        os.environ[ctl._HUMANIZE_ENV_VAR] = "0"
        self.assertIsNone(ctl._resolve_motion_profile(None, _Session("relaxed")))

    def test_humanized_steps_sum_to_requested_delta(self) -> None:
        for name in ("brisk", "natural", "relaxed"):
            profile = ctl._MOUSE_MOTION_PRESETS[name]
            for dx, dy in ((0, 0), (5, -3), (240, 0), (-317, 41), (12, 299)):
                steps = list(ctl._humanized_motion_steps(dx, dy, profile))
                self.assertEqual(sum(s[0] for s in steps), dx)
                self.assertEqual(sum(s[1] for s in steps), dy)
                self.assertEqual(steps[-1][2], 0.0)
                self.assertLessEqual(len(steps), profile["max_steps"])


if __name__ == "__main__":
    unittest.main()
