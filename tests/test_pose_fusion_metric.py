"""P1 正交双轴度规（`MetricField` + `PoseEstimator2D`）与 P3 锚点创新度门控、安全松键的回归测试。"""
from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

from action._woodcutting_io import bearing_deg, click_left, set_forward_hold, tap_binding
from action.woodcutting import WoodcuttingConfig, _WoodcuttingRunner
from game_keys import Binding
from navigation.island_cache import IslandCacheStore
from navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache
from navigation.metric_field import MetricField
from navigation.models import NavigationError
from navigation.motion_calibration import run_multi_speed_calibration, solve_axis_speeds
from navigation.pose_fusion import PlayerMapAnchor, PoseConfig, PoseEstimator2D
from navigation.weighted_grid import TERRAIN_FLAT, WeightedTraversableGrid

SY = 0.78
V_WALK = 58.0
DUR_S = 2.2


def _make_estimator(bearing_deg: float, *, sy: float = SY, v_walk: float = V_WALK) -> PoseEstimator2D:
    cfg = PoseConfig(v_walk_px_s=v_walk, sigma_xy_per_px=0.0, sigma_xy_per_sec=0.0)
    est = PoseEstimator2D(x=500.0, y=500.0, yaw_deg=bearing_deg, config=cfg, metric=MetricField(1.0, sy))
    est.apply_map_anchor(500.0, 500.0, bearing_deg, allow_online_cal=False)
    return est


def _walk_map_delta(bearing_deg: float, *, sy: float = SY, v_walk: float = V_WALK, dur: float = DUR_S) -> tuple[float, float]:
    est = _make_estimator(bearing_deg, sy=sy, v_walk=v_walk)
    dx, dy, _ = est.predict_motion(dur, move_forward=1.0)
    return (dx, dy)


class AnisotropicMetricTests(unittest.TestCase):
    def test_four_directions_and_45deg_recover_dual_axis_within_1_5pct(self) -> None:
        # 合成 diag(1.0, 0.78) 场：东西向 1px/单位，南北向 0.78px/单位。
        truth_x, truth_y = V_WALK, V_WALK * SY
        for bearing in (90.0, 180.0, 270.0, 0.0):
            dx, dy = _walk_map_delta(bearing)
            rad = math.radians(bearing)
            if abs(math.sin(rad)) >= 0.5:
                v_x = abs(dx) / (DUR_S * abs(math.sin(rad)))
                self.assertLess(abs(v_x - truth_x) / truth_x, 0.015, f"bearing={bearing} v_x={v_x}")
            if abs(math.cos(rad)) >= 0.5:
                v_y = abs(dy) / (DUR_S * abs(math.cos(rad)))
                self.assertLess(abs(v_y - truth_y) / truth_y, 0.015, f"bearing={bearing} v_y={v_y}")

        # 45° 斜向必须同时落在两轴上：dy/dx = -sy（旧 dir_scale 分支会保住方向而破坏这个比例）。
        dx45, dy45 = _walk_map_delta(45.0)
        self.assertAlmostEqual(dx45, V_WALK * DUR_S * math.sin(math.radians(45.0)), places=6)
        self.assertAlmostEqual(-dy45 / dx45, SY, places=6)

        # 用两条正交斜向 leg（20° / 110°）联立解，双轴速度恢复误差 < 1.5%。
        solved = solve_axis_speeds((*_walk_map_delta(20.0), DUR_S), (*_walk_map_delta(110.0), DUR_S))
        self.assertIsNotNone(solved)
        assert solved is not None
        self.assertLess(abs(solved[0] - truth_x) / truth_x, 0.015)
        self.assertLess(abs(solved[1] - truth_y) / truth_y, 0.015)
        # 45°/135° 虽然方向正交，但四项平方分量相同 -> 椭圆方程组奇异，必须拒绝而不是输出NaN/伪解。
        self.assertIsNone(solve_axis_speeds((*_walk_map_delta(45.0), DUR_S), (*_walk_map_delta(135.0), DUR_S)))

    def test_45deg_guidance_and_inferred_heading_error_below_0_5deg(self) -> None:
        field = MetricField(1.0, SY)
        est = _make_estimator(45.0)
        dx, dy, _ = est.predict_motion(DUR_S, move_forward=1.0)
        anchor = (500.0 + dx, 500.0 + dy)

        # 制导：目标方位角既走 `MetricField.bearing_deg` 也走 `_woodcutting_io.bearing_deg(metric_field=...)`。
        self.assertAlmostEqual(field.bearing_deg(500.0, 500.0, *anchor), 45.0, delta=0.5)
        self.assertAlmostEqual(bearing_deg(500.0, 500.0, *anchor, metric_field=field), 45.0, delta=0.5)
        # 裸图面 atan2 在这条各向异性图上偏 >5°，证明用例对旧公式敏感。
        raw = bearing_deg(500.0, 500.0, *anchor)
        self.assertGreater(abs(raw - 45.0), 5.0)

        # 反推航向：M 图锚点位移必须先 to_metric 再 atan2，否则 yaw_deg 被写入带 7° 偏角的假航向。
        est2 = _make_estimator(45.0)
        est2.apply_map_anchor(500.0, 500.0, 45.0, allow_online_cal=False, sigma_yaw_override=35.0, yaw_known=False)
        pdx, pdy, _ = est2.predict_motion(DUR_S, move_forward=1.0)
        snap = est2.apply_map_anchor(
            500.0 + pdx, 500.0 + pdy, 0.0, allow_online_cal=False, sigma_yaw_override=35.0, yaw_known=False,
        )
        self.assertTrue(est2.last_yaw_inferred)
        self.assertAlmostEqual(snap.yaw_deg, 45.0, delta=0.5)

    def test_online_calibration_splits_axes_by_heading_energy(self) -> None:
        # 东西向（w_x=1）：只更新 x 轴速度标量，度规场 sy 保持不动。
        est_e = _make_estimator(90.0)
        est_e.apply_map_anchor(0.0, 0.0, 90.0, allow_online_cal=False, now_sec=0.0)
        est_e.predict_motion(DUR_S, move_forward=1.0)  # 预测 58*2.2=127.6px 东
        est_e.apply_map_anchor(V_WALK * 1.2069 * DUR_S, 0.0, 90.0, allow_online_cal=True, now_sec=DUR_S)
        self.assertTrue(est_e.last_speed_cal_updated)
        self.assertAlmostEqual(est_e.config.v_walk_px_s, 61.0, delta=0.2)
        self.assertAlmostEqual(est_e.field.sy, SY, places=6)
        self.assertAlmostEqual(est_e.calibration_dict()["v_x"], est_e.config.v_walk_px_s, delta=1e-3)
        self.assertAlmostEqual(est_e.calibration_dict()["v_y"], est_e.config.v_walk_px_s * SY, delta=1e-3)

        # 南北向（w_x=0）：绝不拉扯 x 轴速度，只按 y 轴比例修正 `sy`。
        est_n = _make_estimator(0.0)
        est_n.apply_map_anchor(0.0, 0.0, 0.0, allow_online_cal=False, now_sec=0.0)
        est_n.predict_motion(DUR_S, move_forward=1.0)
        real_y = -SY * (V_WALK * 1.2069) * DUR_S
        est_n.apply_map_anchor(0.0, real_y, 0.0, allow_online_cal=True, now_sec=DUR_S)
        self.assertTrue(est_n.last_speed_cal_updated)
        self.assertAlmostEqual(est_n.config.v_walk_px_s, V_WALK, places=6)
        self.assertAlmostEqual(est_n.field.sy, 0.8204, delta=0.002)
        self.assertAlmostEqual(est_n.config.y_speed_scale, est_n.field.sy, places=9)

    def test_solve_axis_speeds_requires_orthogonal_and_valid_legs(self) -> None:
        self.assertEqual(solve_axis_speeds((50.0, 0.0, 1.0), (0.0, -40.0, 1.0)), (50.0, 40.0))
        solved = solve_axis_speeds((50.0, 0.0, 1.0), (0.0, -40.0, 1.0))
        assert solved is not None
        self.assertAlmostEqual(solved[0], 50.0, places=6)
        self.assertAlmostEqual(solved[1], 40.0, places=6)

        # 两段近平行（0°/72°）不可辨识 -> 返回 None，调用方保留旧标定。
        self.assertIsNone(solve_axis_speeds((0.0, -40.0, 1.0), (38.0, -12.4, 1.0)))
        self.assertIsNone(solve_axis_speeds((0.0, -40.0, 1.0), (0.0, -40.0, 1.0)))
        # 段太短 / 比例越界 / 速度越界同样拒绝。
        self.assertIsNone(solve_axis_speeds((5.0, 0.0, 1.0), (0.0, -40.0, 1.0)))
        self.assertIsNone(solve_axis_speeds((100.0, 0.0, 1.0), (0.0, -20.0, 1.0)))
        self.assertIsNone(solve_axis_speeds((500.0, 0.0, 1.0), (0.0, -400.0, 1.0)))


class _DummySession:
    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame

    @contextmanager
    def open(self, runtime):
        del runtime
        yield self._frame


class _FakeDriver:
    def __init__(self) -> None:
        self.turns: list[int] = []

    def turn(self, dx: int, dy: int = 0) -> None:
        del dy
        self.turns.append(int(dx))

    def move(self, fwd: float, strafe: float) -> None:
        del fwd, strafe

    def tap_key(self, vk: int) -> None:
        del vk

    def release_all(self) -> None:
        pass


class _FakeCalRuntime:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = frames
        self._idx = 0
        self.stopped = False
        self.logs: list[str] = []

    def capture(self) -> np.ndarray:
        fr = self._frames[self._idx % len(self._frames)]
        self._idx += 1
        return fr

    def sleep(self, sec: float) -> None:
        del sec

    def log(self, msg: str, *, detail: bool = False) -> None:
        del detail
        self.logs.append(str(msg))


def _flat_grid(gh: int = 120, gw: int = 120, res: int = 6) -> WeightedTraversableGrid:
    return WeightedTraversableGrid(
        cost=np.ones((gh, gw), dtype=np.float32),
        jump_mask=np.zeros((gh, gw), dtype=np.uint8),
        terrain_code=np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8),
        resolution_px=res,
    )


class MotionCalibrationAxisTests(unittest.TestCase):
    def test_orthogonal_legs_solve_dual_axis_and_keep_legacy_scalar(self) -> None:
        grid = _flat_grid()
        cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=1.0)
        cache.meta = {"grid_rows": 4, "grid_cols": 4}
        fr_sess = np.zeros((720, 1280, 3), dtype=np.uint8)
        rng = np.random.default_rng(5)
        frames = [rng.integers(20, 220, size=(720, 1280, 3), dtype=np.uint8) for _ in range(32)]
        # walk 北 60px/1.5s=40px/s；sprint 北 60px/1.0s=60；slow 北 24px/1.0s=24；
        # 转镜 450px@0.2=90° 后东 40px/0.8s=50px/s -> 联立解 v_x=50 / v_y=40。
        probes = iter([
            ((360.0, 500.0), 0.0, True),
            ((360.0, 500.0), 0.0, True),
            ((360.0, 440.0), 0.0, True),
            ((360.0, 380.0), 0.0, True),
            ((360.0, 356.0), 0.0, True),
            ((400.0, 356.0), 90.0, True),
        ])
        logs: list[str] = []
        cal = run_multi_speed_calibration(
            _FakeCalRuntime(frames), cache, grid, np.eye(3), map_session=_DummySession(fr_sess),
            motion_driver=_FakeDriver(), walk_sec=1.5, sprint_sec=1.0, slow_sec=1.0,
            turn_mouse_dx=450, turn_walk_sec=0.8, probe_fn=lambda **_kw: next(probes),
            debug_log=lambda m: logs.append(str(m)),
        )
        self.assertTrue(cal["calibrated"])
        self.assertAlmostEqual(cal["v_x"], 50.0, delta=1.0)
        self.assertAlmostEqual(cal["v_y"], 40.0, delta=1.0)
        self.assertAlmostEqual(cal["v_walk_px_s"], 50.0, delta=1.0)
        self.assertAlmostEqual(cal["y_speed_scale"], 0.80, delta=0.03)
        self.assertAlmostEqual(cal["v_sprint_px_s"], 60.0, delta=1.0)
        self.assertTrue(any("[cal][axis]" in m for m in logs), logs)


class _ProbeRecorder:
    def __init__(self, anchors: list[PlayerMapAnchor]) -> None:
        self._anchors = anchors
        self.calls = 0

    def __call__(self, *_a, **_k) -> PlayerMapAnchor:
        anc = self._anchors[min(self.calls, len(self._anchors) - 1)]
        self.calls += 1
        return anc


class ReprobeGateTests(unittest.TestCase):
    def _runner(self, est: PoseEstimator2D, logs: list[str]):
        rt = SimpleNamespace(
            stopped=False, controller=object(), capture=lambda: np.zeros((4, 4, 3), np.uint8),
            sleep=lambda _s: None, log=lambda m, **k: logs.append(str(m)), ocr=lambda **k: [],
            swipe=lambda *a, **k: None, click=lambda *a, **k: None,
        )
        runner = _WoodcuttingRunner(
            rt, WoodcuttingConfig(), store=SimpleNamespace(), adapter=SimpleNamespace(check=lambda: None),
            tool_vision=SimpleNamespace(), food_vision=SimpleNamespace(), pickup_detector=SimpleNamespace(),
            dialogue_detector=None, map_session=SimpleNamespace(), odometry=None, clock_fn=lambda: 100.0,
            init_map_fn=lambda *a, **k: None, eat_fn=lambda *a, **k: (False, 0, None),
            dismiss_popup_fn=lambda *a, **k: (False, None), cam_fn=lambda *_a: None,
            tree_species_ai=None, owns_tree_ai=False,
        )
        runner.est = est
        runner.pano_cache = SimpleNamespace(meta={"grid_rows": 4, "grid_cols": 4})
        runner.h_rect = np.eye(3)
        runner.island_id = "gate_island"
        runner.calibration = {"self_player_name": "Tester"}
        return runner

    def test_gate_rejects_177px_flying_anchor_and_keeps_old_pose(self) -> None:
        logs: list[str] = []
        est = PoseEstimator2D(x=100.0, y=100.0, yaw_deg=90.0, config=PoseConfig())
        est.apply_map_anchor(100.0, 100.0, 90.0, allow_online_cal=False)
        runner = self._runner(est, logs)
        # 首帧 177px 飞点 + 复核帧彼此相距 23px -> 判定伪匹配，丢弃且保留旧位姿。
        rec = _ProbeRecorder([
            PlayerMapAnchor(277.0, 100.0, 90.0, 0.9),
            PlayerMapAnchor(300.0, 100.0, 90.0, 0.9),
        ])
        with patch("action.woodcutting.reprobe_player_on_map", side_effect=rec):
            self.assertFalse(runner._reprobe(reason="startup_verify", allow_cal=False))
        self.assertEqual(rec.calls, 2)
        self.assertAlmostEqual(est.x, 100.0, places=6)
        self.assertAlmostEqual(est.y, 100.0, places=6)
        self.assertEqual(runner.counts["reprobes"], 0)
        self.assertTrue(any("伪匹配" in m for m in logs), logs)

    def test_gate_accepts_repeatable_large_drift(self) -> None:
        logs: list[str] = []
        est = PoseEstimator2D(x=100.0, y=100.0, yaw_deg=90.0, config=PoseConfig())
        est.apply_map_anchor(100.0, 100.0, 90.0, allow_online_cal=False)
        runner = self._runner(est, logs)
        rec = _ProbeRecorder([
            PlayerMapAnchor(277.0, 100.0, 90.0, 0.9),
            PlayerMapAnchor(279.0, 101.0, 90.0, 0.9),
        ])
        with patch("action.woodcutting.reprobe_player_on_map", side_effect=rec):
            self.assertTrue(runner._reprobe(reason="target_missing", allow_cal=False))
        self.assertEqual(rec.calls, 2)
        self.assertAlmostEqual(est.x, 279.0, places=6)
        self.assertEqual(runner.counts["reprobes"], 1)
        self.assertTrue(any("采信为真实大漂移" in m for m in logs), logs)

    def test_init_reason_bypasses_gate(self) -> None:
        est = PoseEstimator2D(x=100.0, y=100.0, yaw_deg=90.0, config=PoseConfig())
        est.apply_map_anchor(100.0, 100.0, 90.0, allow_online_cal=False)
        runner = self._runner(est, [])
        rec = _ProbeRecorder([PlayerMapAnchor(277.0, 100.0, 90.0, 0.9)])
        with patch("action.woodcutting.reprobe_player_on_map", side_effect=rec):
            self.assertTrue(runner._reprobe(reason="init", allow_cal=False))
        self.assertEqual(rec.calls, 1)
        self.assertAlmostEqual(est.x, 277.0, places=6)


class _Waitable:
    def __init__(self, ok: bool = True) -> None:
        self.succeeded = ok

    def wait(self) -> "_Waitable":
        return self


class _StoppedController:
    def __init__(self) -> None:
        self.key_ups: list[int] = []
        self.mouse_ups: list[int] = []

    def post_key_up(self, code: int) -> _Waitable:
        self.key_ups.append(int(code))
        return _Waitable()

    def post_mouse_up(self, code: int) -> _Waitable:
        self.mouse_ups.append(int(code))
        return _Waitable()


class _StoppedAdapter:
    """模拟停止态 `ForegroundInput`：`_up`/`mouse_up` 先 `check()` 抛 `NavigationError`。"""

    def __init__(self) -> None:
        self.controller = _StoppedController()
        self.held: set[int] = set()
        self.buttons: set[int] = set()

    def check(self) -> None:
        raise NavigationError("已停止导航。")

    def _down(self, binding: Binding) -> None:
        if binding.kind == "mouse":
            self.buttons.add(int(binding.code))
        else:
            self.held.add(int(binding.code))

    def _up(self, binding: Binding) -> None:
        self.check()
        self.held.discard(int(binding.code))

    def mouse_down(self, button: int = 0) -> None:
        self.buttons.add(int(button))

    def mouse_up(self, button: int = 0) -> None:
        self.check()
        self.buttons.discard(int(button))


class SafeReleaseTests(unittest.TestCase):
    def test_tap_binding_releases_key_when_stopped_without_raising(self) -> None:
        adapter = _StoppedAdapter()
        binding = Binding("key", 0x57)
        tap_binding(adapter, binding, 0.02, lambda _s: None)
        self.assertEqual(adapter.controller.key_ups, [0x57])
        self.assertEqual(adapter.held, set())

    def test_click_left_releases_mouse_when_stopped_without_raising(self) -> None:
        adapter = _StoppedAdapter()
        click_left(SimpleNamespace(sleep=lambda _s: None), adapter, hold_s=0.02)
        self.assertEqual(adapter.controller.mouse_ups, [0])
        self.assertEqual(adapter.buttons, set())

    def test_set_forward_hold_releases_on_stop_and_is_idempotent(self) -> None:
        adapter = _StoppedAdapter()
        binding = Binding("key", 0x57)
        state = [False]
        set_forward_hold(adapter, binding, True, state)
        self.assertEqual(adapter.held, {0x57})
        set_forward_hold(adapter, binding, False, state)
        self.assertFalse(state[0])
        self.assertEqual(adapter.held, set())
        self.assertEqual(adapter.controller.key_ups, [0x57])
        set_forward_hold(adapter, binding, False, state)
        self.assertEqual(adapter.controller.key_ups, [0x57])


if __name__ == "__main__":
    unittest.main()
