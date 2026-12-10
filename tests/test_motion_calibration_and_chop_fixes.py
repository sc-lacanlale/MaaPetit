"""三档移速宽走廊校准、冲刺防抖、夜间 3D 树干识别与近身探测挥斧单元测试。"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "agent")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from action.motion_calibrate_action import run_calibrate_motion
from action.woodcutting import WoodcuttingConfig, _WoodcuttingRunner, run_auto_woodcutting
from navigation.island_cache import IslandCacheStore
from navigation.map_objects import MapObjectResult, TreeObject
from navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache
from navigation.motion import SprintController, VK_LSHIFT
from navigation.motion_calibration import (
    VK_LCONTROL,
    find_nearest_calibration_spot,
    find_open_calibration_corridor,
    run_multi_speed_calibration,
    sanitize_calibration_dict,
)
from navigation.weighted_grid import (
    TERRAIN_BRIDGE,
    TERRAIN_CLIFF_1,
    TERRAIN_FLAT,
    WeightedTraversableGrid,
)
from woodcutting_vision import ChopFeedback, detect_3d_tree_trunk


def _flat_grid(gh: int = 70, gw: int = 70, res: int = 6) -> WeightedTraversableGrid:
    return WeightedTraversableGrid(
        cost=np.ones((gh, gw), dtype=np.float32),
        jump_mask=np.zeros((gh, gw), dtype=np.uint8),
        terrain_code=np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8),
        resolution_px=res,
    )


class _DummySession:
    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame

    @contextmanager
    def open(self, runtime):
        del runtime
        yield self._frame

    def ensure_open(self, runtime):
        del runtime
        return self._frame


class _FakeDriver:
    def __init__(self) -> None:
        self.turns: list[int] = []
        self.moves: list[tuple[float, float]] = []
        self.taps: list[int] = []
        self.released = 0

    def turn(self, dx: int, dy: int = 0) -> None:
        del dy
        self.turns.append(int(dx))

    def move(self, fwd: float, strafe: float) -> None:
        self.moves.append((float(fwd), float(strafe)))

    def tap_key(self, vk: int) -> None:
        self.taps.append(int(vk))

    def release_all(self) -> None:
        self.released += 1


class _FakeCalRuntime:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = frames
        self._idx = 0
        self.stopped = False
        self.logs: list[str] = []
        self.now = 0.0

    def capture(self) -> np.ndarray:
        fr = self._frames[self._idx % len(self._frames)]
        self._idx += 1
        return fr

    def sleep(self, sec: float) -> None:
        self.now += float(sec)

    def log(self, msg: str, *, detail: bool = False) -> None:
        del detail
        self.logs.append(str(msg))


def _moving_frames(seed: int = 7, count: int = 32, *, gold_sprint: bool = False) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = [rng.integers(20, 220, size=(720, 1280, 3), dtype=np.uint8) for _ in range(count)]
    if gold_sprint:
        for fr in out:
            fr[655:695, 1205:1248] = (20, 195, 240)
    return out


class MotionCalibrationTests(unittest.TestCase):
    def test_wide_corridor_rejects_graze_jump_high_cost_nonflat_and_trees(self) -> None:
        grid = _flat_grid(80, 80, res=6)
        start = (240.0, 240.0)  # cell (40, 40)
        # 仅开放正东 (90°) 一条足够宽的纯平通道，其余方向均设置障碍：
        # 1) 北侧 (0°) 留出中心格可走但右侧 +1 格放墙（1 格擦边，且不侵入正东 y∈[38..42] 宽通道）
        grid.cost[10:37, 41] = np.inf
        # 2) 南侧 (180°) 设 jump_mask=1
        grid.jump_mask[44, :] = 1
        # 3) 西侧 (270°) 设高代价 cost=2.0 或非平地 TERRAIN_BRIDGE
        grid.cost[:, 36] = 2.0
        grid.terrain_code[:, 37] = TERRAIN_BRIDGE
        # 4) 上下边界封堵斜向（保留正东 y∈[38..42], x>=40 全净）
        grid.cost[35, :] = np.inf
        grid.cost[45, :] = np.inf

        corr = find_open_calibration_corridor(grid, start, min_dist_px=90.0, clearance_cells=2)
        self.assertIsNotNone(corr)
        assert corr is not None
        self.assertAlmostEqual(corr[0], 90.0, delta=0.5)
        self.assertGreaterEqual(corr[1], 150.0)

        # 在正东通道内距离中心 15px 处放一棵树 -> 必须被避树半径 22px 拦截！
        blocked = find_open_calibration_corridor(
            grid, start, min_dist_px=90.0, clearance_cells=2, avoid_points=[(300.0, 255.0)],
        )
        self.assertIsNone(blocked)

    def test_nearest_calibration_spot_relocates_out_of_orchard_squeeze(self) -> None:
        grid = _flat_grid(90, 90, res=6)
        # 在左侧建一片被悬崖隔离的开阔地（绝不能跨崖选中），右侧同连通域放一片开阔平地
        grid.cost[:, 25] = np.inf
        grid.terrain_code[:, 25] = TERRAIN_CLIFF_1
        # 起点 (210, 240) 处于果园树阵夹缝，原地无 110px 洁净走廊
        orchard_trees = [
            (210.0, 200.0), (210.0, 280.0), (180.0, 240.0), (240.0, 222.0), (240.0, 258.0),
        ]
        self.assertIsNone(
            find_open_calibration_corridor(grid, (210.0, 240.0), min_dist_px=110.0, avoid_points=orchard_trees)
        )
        spot = find_nearest_calibration_spot(grid, (210.0, 240.0), min_corridor_px=110.0, avoid_points=orchard_trees)
        self.assertIsNotNone(spot)
        assert spot is not None
        (sx, sy), syaw, sdist = spot
        self.assertGreater(sx, 25 * 6)  # 必须位于同连通域右侧，未跨悬崖
        self.assertGreaterEqual(sdist, 110.0)
        self.assertGreaterEqual(syaw, 0.0)

    def test_sanitize_calibration_dict_cleans_poisoned_values_and_keeps_good_values(self) -> None:
        bad = sanitize_calibration_dict({
            "v_walk_px_s": 13.133,
            "v_sprint_px_s": 20.357,
            "deg_per_mouse_px": 0.0085,
            "self_player_name": "Tester",
        })
        self.assertAlmostEqual(bad["v_walk_px_s"], 77.97, places=2)
        self.assertAlmostEqual(bad["v_sprint_px_s"], 110.61, places=2)
        self.assertAlmostEqual(bad["v_slow_walk_px_s"], 22.85, places=2)
        self.assertAlmostEqual(bad["deg_per_mouse_px"], 0.046, places=4)
        self.assertEqual(bad["self_player_name"], "Tester")
        bad_slow = sanitize_calibration_dict({"v_walk_px_s": 58.0, "v_slow_walk_px_s": 60.0})
        self.assertAlmostEqual(bad_slow["v_slow_walk_px_s"], 17.0, places=2)

        good = sanitize_calibration_dict({
            "v_walk_px_s": 57.8,
            "v_sprint_px_s": 83.4,
            "v_slow_walk_px_s": 31.1,
            "deg_per_mouse_px": 0.0463,
        })
        self.assertAlmostEqual(good["v_walk_px_s"], 57.8, places=2)
        self.assertAlmostEqual(good["v_sprint_px_s"], 83.4, places=2)
        self.assertAlmostEqual(good["v_slow_walk_px_s"], 31.1, places=2)
        self.assertAlmostEqual(good["deg_per_mouse_px"], 0.0463, places=4)

    def test_multi_speed_calibration_normal_swaps_and_turn_clamping(self) -> None:
        grid = _flat_grid(120, 120, res=6)
        cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=1.0)
        cache.meta = {"grid_rows": 4, "grid_cols": 4}
        fr_sess = np.zeros((720, 1280, 3), dtype=np.uint8)

        # 1) 标准三档 + 大角度 360px 转镜（真实 0.20 deg/px -> 72° 偏转）
        # walk: 0° (北 -y) 走 60px/1.5s=40px/s; sprint: 0° 走 60px/1.0s=60px/s;
        # slow: 0° 走 24px/1.0s=24px/s; turn(+360px): 72° 方向走 40px -> brg=72°, dpp=72/360=0.20
        rad72 = np.deg2rad(72.0)
        probes_norm = iter([
            ((360.0, 500.0), 0.0, True),  # p0
            ((360.0, 500.0), 0.0, True),  # p_w0
            ((360.0, 440.0), 0.0, True),  # p_w1 (d=60, 1.5s -> 40px/s)
            ((360.0, 380.0), 0.0, True),  # p_s1 (d=60, 1.0s -> 60px/s)
            ((360.0, 356.0), 0.0, True),  # p_sl1 (d=24, 1.0s -> 24px/s)
            ((360.0 + 40.0 * float(np.sin(rad72)), 356.0 - 40.0 * float(np.cos(rad72))), 72.0, True),  # p_t1
        ])
        drv1 = _FakeDriver()
        rt1 = _FakeCalRuntime(_moving_frames(seed=1))
        cal1 = run_multi_speed_calibration(
            rt1, cache, grid, np.eye(3), map_session=_DummySession(fr_sess), motion_driver=drv1,
            walk_sec=1.5, sprint_sec=1.0, slow_sec=1.0, turn_mouse_dx=360, turn_walk_sec=0.8,
            probe_fn=lambda **_kw: next(probes_norm),
        )
        self.assertTrue(cal1["calibrated"])
        self.assertAlmostEqual(cal1["v_walk_px_s"], 40.0, delta=0.5)
        self.assertAlmostEqual(cal1["v_sprint_px_s"], 60.0, delta=0.5)
        self.assertAlmostEqual(cal1["v_slow_walk_px_s"], 24.0, delta=0.5)
        self.assertAlmostEqual(cal1["deg_per_mouse_px"], 0.20, delta=0.005)
        self.assertEqual(drv1.taps.count(VK_LSHIFT), 1)
        self.assertEqual(drv1.taps.count(VK_LCONTROL), 2)  # 进慢走 + 退慢走还原正常走速
        self.assertEqual(len(cal1["legs"]), 4)

        # 2) 起步前冲刺已开（walk 测出 60，按 LShift 后反而测出 40）-> 自动互换！
        probes_sp = iter([
            ((360.0, 500.0), 0.0, True),
            ((360.0, 500.0), 0.0, True),
            ((360.0, 410.0), 0.0, True),  # 90px/1.5s = 60 (实为冲刺)
            ((360.0, 370.0), 0.0, True),  # 40px/1.0s = 40 (实为正常走)
            ((360.0, 348.0), 0.0, True),  # 22px/1.0s = 22 (慢走)
            ((360.0 + 40.0 * float(np.sin(np.deg2rad(16.0))), 348.0 - 40.0 * float(np.cos(np.deg2rad(16.0)))), 16.0, True),  # 16/900=0.0178 < 0.02 -> 拒绝回退 0.046!
        ])
        drv2 = _FakeDriver()
        cal2 = run_multi_speed_calibration(
            _FakeCalRuntime(_moving_frames(seed=2)), cache, grid, np.eye(3),
            map_session=_DummySession(fr_sess), motion_driver=drv2,
            walk_sec=1.5, sprint_sec=1.0, slow_sec=1.0, turn_mouse_dx=900, turn_walk_sec=0.8,
            probe_fn=lambda **_kw: next(probes_sp),
        )
        self.assertTrue(cal2["calibrated"])
        self.assertAlmostEqual(cal2["v_walk_px_s"], 40.0, delta=0.5)
        self.assertAlmostEqual(cal2["v_sprint_px_s"], 60.0, delta=0.5)
        self.assertAlmostEqual(cal2["deg_per_mouse_px"], 0.046, delta=1e-4)  # 0.0178 被 [0.02, 0.45] 拦截

        # 3) 起步前慢走已开（walk 测出 20，按 LCtrl 后反而测出 40）-> 自动互换且只按 1 次 LCtrl 保持正常步速！
        probes_sl = iter([
            ((360.0, 500.0), 0.0, True),
            ((360.0, 500.0), 0.0, True),
            ((360.0, 470.0), 0.0, True),  # 30px/1.5s = 20 (实为慢走)
            ((360.0, 410.0), 0.0, True),  # 60px/1.0s = 60 (冲刺)
            ((360.0, 370.0), 0.0, True),  # 40px/1.0s = 40 (按 LCtrl 回到正常走)
            ((360.0 + 40.0 * float(np.sin(rad72)), 370.0 - 40.0 * float(np.cos(rad72))), 72.0, True),
        ])
        drv3 = _FakeDriver()
        cal3 = run_multi_speed_calibration(
            _FakeCalRuntime(_moving_frames(seed=3)), cache, grid, np.eye(3),
            map_session=_DummySession(fr_sess), motion_driver=drv3,
            walk_sec=1.5, sprint_sec=1.0, slow_sec=1.0, turn_mouse_dx=360, turn_walk_sec=0.8,
            probe_fn=lambda **_kw: next(probes_sl),
        )
        self.assertTrue(cal3["calibrated"])
        self.assertAlmostEqual(cal3["v_walk_px_s"], 40.0, delta=0.5)
        self.assertAlmostEqual(cal3["v_slow_walk_px_s"], 20.0, delta=0.5)
        self.assertEqual(drv3.taps.count(VK_LCONTROL), 1)  # 仅按 1 次退出原慢走并保持在正常速！


class SprintNightTrunkAndChopTests(unittest.TestCase):
    def test_sprint_controller_max_unconfirmed_toggles_prevents_repeated_lshift(self) -> None:
        downs: list[int] = []
        ad = SimpleNamespace(
            bindings={}, foreground=lambda: True,
            _down=lambda b: downs.append(int(b.code)), _up=lambda _b: None,
        )
        dark_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        ctrl = SprintController(min_interval_s=1.8, sleep_fn=lambda _s: None, max_unconfirmed_toggles=1)
        for t in (10.0, 12.0, 14.0, 16.0):
            ctrl.sync(ad, dark_frame, want=True, now=t)
        self.assertEqual(downs, [VK_LSHIFT])  # 连续前进期间绝不每 1.8s 重复切换！

        # 松开 W 复位未确认计数后，下一段可再次轻点一次 LShift
        ctrl.reset_unconfirmed()
        ctrl.sync(ad, dark_frame, want=True, now=18.0)
        self.assertEqual(downs, [VK_LSHIFT, VK_LSHIFT])

    def test_detect_3d_tree_trunk_daytime_night_040x_and_zero_fp(self) -> None:
        # 构造真实感暖色树干与中性暗树皮（日间 + 0.40x 夜间亮度）
        day = np.full((720, 1280, 3), (230, 224, 218), dtype=np.uint8)
        # 在画面中心偏左画一根高对比纵向树干柱体（BGR 暖棕 S≈108，带树皮纵向纹理）
        day[150:480, 595:645] = (72, 98, 128)
        day[150:480, 610:616] = (54, 76, 102)
        day[150:480, 630:635] = (84, 112, 144)
        tk_day = detect_3d_tree_trunk(day)
        self.assertIsNotNone(tk_day)

        night_040 = np.clip(day.astype(np.float32) * 0.40, 0, 255).astype(np.uint8)
        tk_night = detect_3d_tree_trunk(night_040)
        self.assertIsNotNone(tk_night)

        # 中性低饱和暗树皮（夜间背光灰黑树干，V≈36, S≈18，背景雪地 V≈92）
        neutral_night = np.full((720, 1280, 3), (95, 92, 88), dtype=np.uint8)
        neutral_night[170:460, 610:658] = (38, 36, 34)
        neutral_night[170:460, 624:630] = (26, 25, 24)
        tk_dark = detect_3d_tree_trunk(neutral_night)
        self.assertIsNotNone(tk_dark)

        # 负样本零误报：纯雪、夜间纯雪、沙滩、天空、夜间随机微噪、水平条纹
        rng = np.random.default_rng(123)
        negatives = [
            np.full((720, 1280, 3), (235, 230, 224), dtype=np.uint8),
            np.full((720, 1280, 3), (64, 58, 52), dtype=np.uint8),
            np.full((720, 1280, 3), (150, 195, 222), dtype=np.uint8),
            np.full((720, 1280, 3), (222, 180, 132), dtype=np.uint8),
            np.clip(52 + rng.normal(0, 5, (720, 1280, 3)), 0, 255).astype(np.uint8),
            np.tile(np.where((np.arange(720) // 18) % 2 == 0, 42, 92).astype(np.uint8)[:, None, None], (1, 1280, 3)),
        ]
        for neg in negatives:
            self.assertIsNone(detect_3d_tree_trunk(neg))

    def test_chop_tree_pitch_up_recheck_probe_hit_and_probe_miss(self) -> None:
        tree = TreeObject("tree_t1", 66.0, 60.0, 60.0, 60.0, "plain", False, 0.9, 0.0, (56, 50, 20, 20))
        pano = np.full((398, 1120, 3), 185, dtype=np.uint8)
        grid = _flat_grid(67, 187, res=6)
        fr_static = np.full((720, 1280, 3), 160, dtype=np.uint8)

        def _make_runner(td: str, *, before_frame: np.ndarray, after_click_frame: np.ndarray, toast: str = "", poisoned_cal: bool = False):
            store = IslandCacheStore(Path(td) / "islands")
            iid = "test_island_01"
            store.save_pano(iid, pano)
            store.save_meta(iid, {"planet_name": "测试星", "tile_px": 10.0, "scale": 1.0, "tile_w": 1120, "tile_h": 398, "H_rect": np.eye(3).tolist()})
            store.save_grid(iid, grid)
            store.save_objects(iid, MapObjectResult(trees=[tree]))
            if poisoned_cal:
                store.save_calibration(iid, {"v_walk_px_s": 13.133, "v_sprint_px_s": 20.357, "deg_per_mouse_px": 0.0085, "calibrated": True})
            cam_calls: list[tuple[int, int]] = []
            clicks = [0]
            swung = [False]

            def _capture():
                if swung[0]:
                    swung[0] = False
                    return after_click_frame
                return before_frame

            def _click(*_a, **_k):
                clicks[0] += 1
                swung[0] = True

            rt = SimpleNamespace(
                controller=SimpleNamespace(), stopped=False, game_keys=None, logs=[], now=0.0,
                capture=_capture,
                sleep=lambda s: setattr(rt, "now", rt.now + float(s)),
                ocr=lambda **k: [],
                find_text=lambda kws, **k: (SimpleNamespace(text=toast) if (toast and any(w in toast for w in kws)) else None),
                log=lambda m, **k: rt.logs.append(str(m)),
            )
            ad = SimpleNamespace(
                controller=SimpleNamespace(), bindings={}, check=lambda: None, release=lambda: None,
                _down=lambda _b: None, _up=lambda _b: None,
                click_mouse=_click,
            )
            runner = _WoodcuttingRunner(
                rt, WoodcuttingConfig(mode="all_chop", hits_per_tree=2, pickup_enabled=False),
                store=store, adapter=ad,
                tool_vision=SimpleNamespace(tool_tab_ready=False, specs={}, is_tool_visible=lambda *a: True),
                food_vision=SimpleNamespace(inspect=lambda _f: SimpleNamespace(should_eat=False)),
                pickup_detector=SimpleNamespace(detect=lambda *a: None),
                dialogue_detector=None, map_session=_DummySession(fr_static), odometry=None,
                clock_fn=lambda: rt.now, init_map_fn=lambda *a, **k: None, eat_fn=lambda *a, **k: (False, 0, None),
                dismiss_popup_fn=lambda _r, f: (False, f),
                cam_fn=lambda _c, dx, dy: cam_calls.append((int(dx), int(dy))),
            )
            return store, iid, rt, runner, cam_calls, clicks

        # 场景 A：抬头复检 + 近身探测挥斧命中（真树砍完并恢复俯视角 +180，同时清洗损坏的 calibration.json）
        with tempfile.TemporaryDirectory() as td:
            fr_before = np.full((720, 1280, 3), 100, dtype=np.uint8)
            fr_after = fr_before.copy()
            fr_after[120:420, 420:860] = 170  # 树干/树冠明显晃动触发 hit=True
            store, iid, _, runner, cam_calls, clicks = _make_runner(
                td, before_frame=fr_before, after_click_frame=fr_after, poisoned_cal=True,
            )
            with (
                patch("action.woodcutting.match_existing_island_id", return_value=iid),
                patch("action.woodcutting._zoom_out_to_min", side_effect=lambda _r, f, _s: f),
                patch("action.woodcutting.locate_player_on_pano_720p", return_value=((60.0, 60.0), 90.0)),
                patch("action.woodcutting.ensure_tool_equipped", return_value=True),
                patch("action.woodcutting.detect_3d_tree_trunk", return_value=None),
            ):
                ok, _ = runner._init_island_and_pose()
                self.assertTrue(ok)
                assert runner.est is not None
                # 损坏的 13.133 / 0.0085 已被清洗，未进入 PoseEstimator2D！
                self.assertAlmostEqual(runner.est.config.v_walk_px_s, 77.97, delta=0.1)
                self.assertAlmostEqual(runner.est.config.deg_per_mouse_px, 0.046, delta=1e-4)
                res_ok = runner._chop_tree(tree, [tree.id])
            self.assertTrue(res_ok)
            self.assertEqual(runner.counts["done"], 1)
            self.assertEqual(runner.counts["skipped"], 0)
            self.assertGreaterEqual(clicks[0], 2)
            # 确认触发了抬头 -180 与结束后下压回位 +180
            dys = [dy for _, dy in cam_calls if dy != 0]
            self.assertIn(-180, dys)
            self.assertIn(180, dys)

        # 场景 B：近身探测挥斧未命中（静态空图假树）-> 计 miss 并在 2 次后标 runtime_false_positives
        with tempfile.TemporaryDirectory() as td:
            store, iid, _, runner1, cam1, clicks1 = _make_runner(
                td, before_frame=fr_static, after_click_frame=fr_static,
            )
            with (
                patch("action.woodcutting.match_existing_island_id", return_value=iid),
                patch("action.woodcutting._zoom_out_to_min", side_effect=lambda _r, f, _s: f),
                patch("action.woodcutting.locate_player_on_pano_720p", return_value=((60.0, 60.0), 90.0)),
                patch("action.woodcutting.ensure_tool_equipped", return_value=True),
                patch("action.woodcutting.detect_3d_tree_trunk", return_value=None),
                patch("action.woodcutting.detect_chop_hit_feedback", return_value=ChopFeedback(False, 0.0, 0.0, False)),
            ):
                runner1._init_island_and_pose()
                runner1._chop_tree(tree, [tree.id])
                runner1._chop_tree(tree, [tree.id])
            self.assertEqual(runner1.counts["done"], 0)
            self.assertEqual(runner1.counts["skipped"], 2)
            self.assertEqual(clicks1[0], 2)
            self.assertIn(tree.id, store.load_overrides(iid)["runtime_false_positives"])

    def test_calibrate_motion_action_and_task_registration(self) -> None:
        # 校验流水线、任务与中英 i18n 注册完整
        pipe = json.loads((ROOT / "resource" / "pipeline" / "gathering.json").read_text(encoding="utf-8"))
        self.assertIn("MaaPetit_CalibrateMotion", pipe)
        self.assertEqual(pipe["MaaPetit_CalibrateMotion"]["custom_action"], "maapetit.calibrate_motion")
        tasks = json.loads((ROOT / "tasks" / "Gathering.json").read_text(encoding="utf-8"))["task"]
        self.assertTrue(any(t["entry"] == "MaaPetit_CalibrateMotion" and not t["default_check"] for t in tasks))
        for lang in ("zh_cn.json", "en_us.json"):
            i18n = json.loads((ROOT / "resource" / "i18n" / lang).read_text(encoding="utf-8"))
            self.assertIn("task.calibrate_motion.label", i18n)
            self.assertIn("task.calibrate_motion.description", i18n)

        # 离线调用 run_calibrate_motion 写回 calibration.json
        with tempfile.TemporaryDirectory() as td:
            store = IslandCacheStore(Path(td) / "islands")
            iid = "demo_island_1"
            store.save_pano(iid, np.full((398, 1120, 3), 180, dtype=np.uint8))
            store.save_meta(iid, {"planet_name": "测试星", "scale": 1.0, "tile_w": 1120, "tile_h": 398, "H_rect": np.eye(3).tolist()})
            store.save_grid(iid, _flat_grid(100, 100, res=6))
            store.save_objects(iid, MapObjectResult())
            rad72 = np.deg2rad(72.0)
            probes = iter([
                ((300.0, 420.0), 0.0, True),
                ((300.0, 420.0), 0.0, True),
                ((300.0, 360.0), 0.0, True),
                ((300.0, 300.0), 0.0, True),
                ((300.0, 276.0), 0.0, True),
                ((300.0 + 40.0 * float(np.sin(rad72)), 276.0 - 40.0 * float(np.cos(rad72))), 72.0, True),
            ])
            rt = _FakeCalRuntime(_moving_frames(seed=11))
            drv = _FakeDriver()
            res = run_calibrate_motion(
                rt, cache_root=store.root, island_id=iid, walk_sec=1.5, sprint_sec=1.0, slow_sec=1.0, turn_mouse_dx=360,
                motion_driver=drv, map_session=_DummySession(np.zeros((720, 1280, 3), dtype=np.uint8)),
                probe_fn=lambda **_k: next(probes),
            )
            self.assertTrue(res.succeeded)
            saved = store.load_calibration(iid)
            self.assertTrue(saved["calibrated"])
            self.assertAlmostEqual(saved["v_walk_px_s"], 40.0, delta=0.5)
            self.assertAlmostEqual(saved["v_sprint_px_s"], 60.0, delta=0.5)
            self.assertAlmostEqual(saved["v_slow_walk_px_s"], 24.0, delta=0.5)
            self.assertAlmostEqual(saved["deg_per_mouse_px"], 0.20, delta=0.005)


if __name__ == "__main__":
    unittest.main()
