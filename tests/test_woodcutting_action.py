"""离线端到端验证 `agent/action/woodcutting.py` 闭环与 `Gathering` 任务/选项/i18n 注册。"""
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
for p in (str(ROOT), str(ROOT / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

from action.woodcutting import WoodcuttingConfig, run_auto_woodcutting
from navigation.island_cache import IslandCacheStore
from navigation.map_objects import MapObjectResult, TreeObject
from navigation.map_rectify import build_trapezoid_homography
from navigation.weighted_grid import TERRAIN_FLAT, WeightedTraversableGrid
from woodcutting_vision import ChopFeedback, ShakePromptStatus, TrunkCandidate


class _DummySession:
    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame
        self.closed = 0

    @contextmanager
    def open(self, runtime):
        del runtime
        try:
            yield self._frame
        finally:
            self.closed += 1

    def ensure_open(self, runtime):
        del runtime
        return self._frame


class _DummyAdapter:
    def __init__(self) -> None:
        self.controller = SimpleNamespace()
        self.bindings = {}
        self.held: set[int] = set()
        self.released = False
        self.left_clicks = 0
        self.taps: list[int] = []

    def check(self) -> None:
        pass

    def _down(self, b) -> None:
        self.held.add(int(b.code))
        self.taps.append(int(b.code))

    def _up(self, b) -> None:
        self.held.discard(int(b.code))

    def click_mouse(self, button: str = "left", *, hold_s: float = 0.05) -> None:
        del button, hold_s
        self.left_clicks += 1

    def release(self) -> None:
        self.held.clear()
        self.released = True


class _DummyRuntime:
    def __init__(self, frame: np.ndarray, *, toast: str = "") -> None:
        self.controller = SimpleNamespace()
        self.stopped = False
        self.game_keys = None
        self._frame = frame
        self.toast = toast
        self.logs: list[str] = []
        self.now = 0.0

    def capture(self) -> np.ndarray:
        return self._frame

    def sleep(self, sec: float) -> None:
        self.now += float(sec)

    def log(self, msg: str, *, detail: bool = False) -> None:
        del detail
        self.logs.append(msg)

    def click(self, x: int, y: int, *, post_delay: float = 0.0) -> None:
        del x, y
        self.now += post_delay

    def ocr(self, *, roi=None, frame=None):
        del roi, frame
        return []

    def find_text(self, keywords, *, roi=None, frame=None):
        del roi, frame
        if self.toast and any(k in self.toast for k in keywords):
            return SimpleNamespace(text=self.toast, box=(400, 180, 120, 30))
        return None


class _DummyFoodVision:
    def __init__(self, should_eat_seq: list[bool] | None = None) -> None:
        self._seq = list(should_eat_seq or [False])

    def inspect(self, frame):
        del frame
        v = self._seq.pop(0) if len(self._seq) > 1 else self._seq[0]
        return SimpleNamespace(should_eat=v)


class _DummyPickup:
    def __init__(self, hits_left: int = 0) -> None:
        self.hits_left = hits_left

    def detect(self, frame, runtime=None):
        del frame, runtime
        if self.hits_left > 0:
            self.hits_left -= 1
            return SimpleNamespace(kind="pickup", label="拾取")
        return None


class _DummyToolVision:
    tool_tab_ready = False
    specs = {}

    def is_tool_visible(self, frame, *a, **kw) -> bool:
        del frame, a, kw
        return True


def _seed_island(root: Path, trees: list[TreeObject]) -> tuple[IslandCacheStore, str, np.ndarray]:
    islands_dir = root / "islands"
    store = IslandCacheStore(islands_dir)
    iid = "home_abcd1234"
    rng = np.random.default_rng(7)
    pano = rng.integers(80, 200, size=(240, 360, 3), dtype=np.uint8)
    grid = WeightedTraversableGrid(
        cost=np.ones((40, 60), dtype=np.float32),
        jump_mask=np.zeros((40, 60), dtype=np.uint8),
        terrain_code=np.full((40, 60), TERRAIN_FLAT, dtype=np.uint8),
        resolution_px=6, pano_w=360, pano_h=240,
    )
    h_eye = build_trapezoid_homography(1120, 398, top_width_ratio=1.0)
    store.save_pano(iid, pano)
    store.save_meta(iid, {
        "island_id": iid, "planet_name": "家园", "canvas_w": 360, "canvas_h": 240,
        "tile_w": 1120, "tile_h": 398, "tile_px": 10.0, "scale": 1.0, "H_rect": h_eye.tolist(),
    })
    store.save_grid(iid, grid)
    store.save_objects(iid, MapObjectResult(trees=trees))
    store.save_overrides(iid, {"revision": 1, "excluded_ids": []})
    store.save_calibration(iid, {"v_walk_px_s": 80.0, "v_sprint_px_s": 100.0, "deg_per_mouse_px": 0.2})
    return (store, iid, np.full((1080, 1920, 3), 140, dtype=np.uint8))


class WoodcuttingActionTests(unittest.TestCase):
    def test_config_clamping_and_registration_alignment(self) -> None:
        cfg = WoodcuttingConfig.from_params({"mode": "bad", "hits_per_tree": 99, "max_trees": -5, "trees_per_reprobe": 0, "auto_eat": "false"})
        self.assertEqual(cfg.mode, "shake_then_chop")
        self.assertEqual(cfg.hits_per_tree, 6)
        self.assertEqual(cfg.max_trees, 0)
        self.assertEqual(cfg.trees_per_reprobe, 1)
        self.assertFalse(cfg.auto_eat)

        pipe = json.loads((ROOT / "resource" / "pipeline" / "gathering.json").read_text(encoding="utf-8"))
        self.assertIn("MaaPetit_AutoWoodcutting", pipe)
        self.assertEqual(pipe["MaaPetit_AutoWoodcutting"]["custom_action"], "maapetit.auto_woodcutting")
        tasks = json.loads((ROOT / "tasks" / "Gathering.json").read_text(encoding="utf-8"))["task"]
        wt = next(t for t in tasks if t["name"] == "auto_woodcutting")
        opts = json.loads((ROOT / "options" / "Gathering.json").read_text(encoding="utf-8"))["option"]
        zh = json.loads((ROOT / "resource" / "i18n" / "zh_cn.json").read_text(encoding="utf-8"))
        en = json.loads((ROOT / "resource" / "i18n" / "en_us.json").read_text(encoding="utf-8"))
        self.assertEqual(set(zh.keys()), set(en.keys()))
        for opt_name in wt["option"]:
            self.assertIn(opt_name, opts)
            self.assertIn(f"option.{opt_name}.label", zh)

    def test_shake_then_chop_hot_replan_and_state_cleanup(self) -> None:
        trees = [
            TreeObject(id="tree_f1", x=66, y=60, approach_x=60, approach_y=60, species="fruit", has_fruit_now=True, confidence=0.95, dot_score=8.0, bbox=(56, 50, 20, 20)),
            TreeObject(id="tree_p2", x=120, y=60, approach_x=114, approach_y=60, species="plain", has_fruit_now=False, confidence=0.90, dot_score=0.2, bbox=(110, 50, 20, 20)),
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, iid, fr1080 = _seed_island(root, trees)
            rt = _DummyRuntime(fr1080)
            adapter = _DummyAdapter()
            equipped_seq: list[str] = []

            def _fake_equip(_rt, _ad, _tv, tool_id, **_kw):
                equipped_seq.append(tool_id)
                # 砍第一棵树切斧时模拟用户在悬浮小地图实时排除 tree_p2（触发热重规划跳过）！
                if tool_id == "axe":
                    store.save_overrides(iid, {"revision": 2, "excluded_ids": ["tree_p2"]})
                return True

            trunk = TrunkCandidate(960, 420, 620, 48, 220, 5.0, 0.0, "warm_bark", (936, 310, 48, 220))
            with (
                patch("action.woodcutting.match_existing_island_id", return_value=iid),
                patch("action.woodcutting._zoom_out_to_min", side_effect=lambda _r, f, _s: f),
                patch("action.woodcutting.locate_player_on_pano_720p", return_value=((60.0, 60.0), 90.0)),
                patch("action.woodcutting.ensure_tool_equipped", side_effect=_fake_equip),
                patch("action.woodcutting.detect_shake_tree_prompt", return_value=ShakePromptStatus(True, False, 0.92, 0.0, 0.0)),
                patch("action.woodcutting.detect_3d_tree_trunk", return_value=trunk),
                patch("action.woodcutting.detect_chop_hit_feedback", return_value=ChopFeedback(True, 0.12, 0.04, False)),
            ):
                res = run_auto_woodcutting(
                    rt, WoodcuttingConfig(mode="shake_then_chop", hits_per_tree=2),
                    cache_root=store.root, adapter=adapter, tool_vision=_DummyToolVision(),
                    food_vision=_DummyFoodVision([False]), pickup_detector=_DummyPickup(hits_left=2),
                    dialogue_detector=None, map_session=_DummySession(fr1080), odometry=None,
                    clock_fn=lambda: rt.now, relative_camera_fn=lambda _c, _dx, _dy: None,
                )
            self.assertTrue(res.succeeded)
            self.assertEqual(equipped_seq, ["hand", "axe"])
            self.assertEqual(res.shaken, 1)
            self.assertEqual(res.done, 1)
            self.assertEqual(res.fruit_done, 1)
            self.assertEqual(res.pickups, 2)
            self.assertTrue(adapter.released)
            prog = store.load_daily_progress(iid)
            self.assertEqual(prog["shaken_ids"], ["tree_f1"])
            self.assertEqual(prog["done_ids"], ["tree_f1"])
            state = json.loads((root / "runtime" / "minimap_state.json").read_text(encoding="utf-8"))
            self.assertFalse(state["active"])

    def test_locked_shake_eats_then_skips_if_still_locked_and_fp_after_two_misses(self) -> None:
        trees = [TreeObject(id="tree_ghost", x=66, y=60, approach_x=60, approach_y=60, species="fruit", has_fruit_now=True, confidence=0.9, dot_score=6.0, bbox=(56, 50, 20, 20))]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, iid, fr1080 = _seed_island(root, trees)
            eat_calls = [0]

            def _eat(_rt, _fv, ref, **_kw):
                eat_calls[0] += 1
                return (True, 1, ref)

            for run_idx in range(2):
                rt = _DummyRuntime(fr1080)
                ad = _DummyAdapter()
                with (
                    patch("action.woodcutting.match_existing_island_id", return_value=iid),
                    patch("action.woodcutting._zoom_out_to_min", side_effect=lambda _r, f, _s: f),
                    patch("action.woodcutting.locate_player_on_pano_720p", return_value=((60.0, 60.0), 90.0)),
                    patch("action.woodcutting.ensure_tool_equipped", return_value=True),
                    patch("action.woodcutting.detect_shake_tree_prompt", return_value=ShakePromptStatus(True, True, 0.90, 0.70, 0.50)),
                    patch("action.woodcutting.detect_3d_tree_trunk", return_value=None),
                ):
                    res = run_auto_woodcutting(
                        rt, WoodcuttingConfig(mode="shake_then_chop", auto_eat=True),
                        cache_root=store.root, adapter=ad, tool_vision=_DummyToolVision(),
                        food_vision=_DummyFoodVision([run_idx == 0, False]), pickup_detector=_DummyPickup(0),
                        dialogue_detector=None, map_session=_DummySession(fr1080), odometry=None,
                        clock_fn=lambda: rt.now, eat_fn=_eat, relative_camera_fn=lambda _c, _dx, _dy: None,
                    )
                self.assertEqual(res.shaken, 0)
                self.assertEqual(res.skipped, 1)
            self.assertEqual(eat_calls[0], 1)
            ov = store.load_overrides(iid)
            self.assertIn("tree_ghost", ov["runtime_false_positives"])

    def test_bag_full_stops_safely_and_shake_only_never_equips_axe(self) -> None:
        trees = [
            TreeObject(id="f1", x=66, y=60, approach_x=60, approach_y=60, species="fruit", has_fruit_now=True, confidence=0.95, dot_score=7.5, bbox=(56, 50, 20, 20)),
            TreeObject(id="p1", x=80, y=60, approach_x=74, approach_y=60, species="plain", has_fruit_now=False, confidence=0.9, dot_score=0.1, bbox=(70, 50, 20, 20)),
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store, iid, fr1080 = _seed_island(root, trees)
            rt_bag = _DummyRuntime(fr1080, toast="背包已满")
            trunk = TrunkCandidate(960, 420, 620, 48, 220, 5.0, 0.0, "warm_bark", (936, 310, 48, 220))
            with (
                patch("action.woodcutting.match_existing_island_id", return_value=iid),
                patch("action.woodcutting._zoom_out_to_min", side_effect=lambda _r, f, _s: f),
                patch("action.woodcutting.locate_player_on_pano_720p", return_value=((60.0, 60.0), 90.0)),
                patch("action.woodcutting.ensure_tool_equipped", return_value=True),
                patch("action.woodcutting.detect_3d_tree_trunk", return_value=trunk),
            ):
                res_bag = run_auto_woodcutting(
                    rt_bag, WoodcuttingConfig(mode="all_chop"),
                    cache_root=store.root, adapter=_DummyAdapter(), tool_vision=_DummyToolVision(),
                    food_vision=_DummyFoodVision([False]), pickup_detector=_DummyPickup(0),
                    dialogue_detector=None, map_session=_DummySession(fr1080), odometry=None,
                    clock_fn=lambda: rt_bag.now, relative_camera_fn=lambda _c, _dx, _dy: None,
                )
            self.assertTrue(res_bag.succeeded)
            self.assertEqual(res_bag.reason, "bag_full")
            self.assertEqual(res_bag.done, 0)

            eq_tools: list[str] = []
            rt_shk = _DummyRuntime(fr1080)
            with (
                patch("action.woodcutting.match_existing_island_id", return_value=iid),
                patch("action.woodcutting._zoom_out_to_min", side_effect=lambda _r, f, _s: f),
                patch("action.woodcutting.locate_player_on_pano_720p", return_value=((60.0, 60.0), 90.0)),
                patch("action.woodcutting.ensure_tool_equipped", side_effect=lambda _r, _a, _tv, tid, **_k: (eq_tools.append(tid) or True)),
                patch("action.woodcutting.detect_shake_tree_prompt", return_value=ShakePromptStatus(True, False, 0.91, 0.0, 0.0)),
                patch("action.woodcutting.detect_3d_tree_trunk", return_value=trunk),
            ):
                res_shk = run_auto_woodcutting(
                    rt_shk, WoodcuttingConfig(mode="shake_only"),
                    cache_root=store.root, adapter=_DummyAdapter(), tool_vision=_DummyToolVision(),
                    food_vision=_DummyFoodVision([False]), pickup_detector=_DummyPickup(0),
                    dialogue_detector=None, map_session=_DummySession(fr1080), odometry=None,
                    clock_fn=lambda: rt_shk.now, relative_camera_fn=lambda _c, _dx, _dy: None,
                )
            self.assertEqual(eq_tools, ["hand"])
            self.assertEqual(res_shk.shaken, 1)
            self.assertEqual(res_shk.done, 1)

    def test_click_left_prefers_warpless_mouse_down_up(self) -> None:
        from action._woodcutting_io import click_left

        events: list[str] = []

        class _FgLikeAdapter:
            def mouse_down(self, button: int = 0) -> None:
                events.append(f"down:{button}")

            def mouse_up(self, button: int = 0) -> None:
                events.append(f"up:{button}")

        rt_clicks: list[tuple[int, int]] = []
        rt = SimpleNamespace(sleep=lambda s: events.append(f"sleep:{s}"), click=lambda x, y, **k: rt_clicks.append((x, y)))
        click_left(rt, _FgLikeAdapter(), hold_s=0.05)
        self.assertEqual(events, ["down:0", "sleep:0.05", "up:0"])
        self.assertEqual(rt_clicks, [])

        # sleep 抛异常时 finally 必释放 mouse_up(0)。
        events.clear()

        def _boom(_s: float) -> None:
            raise RuntimeError("stop")

        with self.assertRaises(RuntimeError):
            click_left(SimpleNamespace(sleep=_boom), _FgLikeAdapter(), hold_s=0.05)
        self.assertEqual(events, ["down:0", "up:0"])

    def test_jump_block_edges_actually_reroutes_astar_and_vo_reset(self) -> None:
        from action._woodcutting_io import block_jump_cell_edges
        from navigation.odometry import VisualOdometry2D
        from navigation.pose_fusion import PoseConfig, PoseEstimator2D
        from navigation.weighted_grid import TERRAIN_BRIDGE, TERRAIN_CLIFF_1, TERRAIN_CLIFF_HIGH, weighted_astar_plan

        # 竖向悬崖 x=5：y=2 为 1 层矮崖跳点（近），y=8 为平地木桥（远）。
        cost = np.ones((11, 11), dtype=np.float32)
        jump = np.zeros((11, 11), dtype=np.uint8)
        terr = np.full((11, 11), TERRAIN_FLAT, dtype=np.uint8)
        cost[:, 5] = np.inf
        terr[:, 5] = TERRAIN_CLIFF_HIGH
        cost[2, 5], jump[2, 5], terr[2, 5] = 2.0, 1, TERRAIN_CLIFF_1
        cost[8, 5], terr[8, 5] = 1.0, TERRAIN_BRIDGE
        grid = WeightedTraversableGrid(cost=cost, jump_mask=jump, terrain_code=terr, resolution_px=6)

        start_xy, goal_xy = (15.0, 15.0), (51.0, 15.0)
        p1 = weighted_astar_plan(grid, start_xy, goal_xy, simplify=True)
        self.assertTrue(p1.reachable and any(wp.jump for wp in p1.waypoints))
        # 从相距 >2 格处触发封边（此前单条跨格边为 100% 空操作）。
        blocked = block_jump_cell_edges(grid, (15.0, 15.0), (33.0, 15.0))
        self.assertTrue(all(max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1 for a, b in blocked))
        p2 = weighted_astar_plan(grid, start_xy, goal_xy, blocked_edges=blocked, simplify=True)
        self.assertTrue(p2.reachable and not any(wp.jump for wp in p2.waypoints))
        self.assertTrue(any(wp.y >= 45.0 for wp in p2.waypoints))

        # VO 参考帧与 _win_pred 窗口在 soft_anchor / map_anchor / reset_visual_tracking 后清零。
        rng = np.random.default_rng(1)
        tex = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
        odom = VisualOdometry2D(min_dt=0.05)
        est = PoseEstimator2D(x=50.0, y=50.0, yaw_deg=0.0, config=PoseConfig(v_walk_px_s=22.0, sigma_xy_init=5.0), odometry=odom)
        odom.step(tex, 0.1)
        odom.step(tex, 0.1)  # 静止制造 stall_tick 与非空 _prev_gray
        est.predict_motion(0.5, move_forward=1.0, dx_mouse=120.0)
        self.assertTrue(est._win_has_pred)
        self.assertTrue(est.apply_tree_soft_anchor((50.0, 42.0), min_neighbor_dist=60.0))
        self.assertFalse(est._win_has_pred)
        est.predict_motion(0.2, move_forward=1.0)
        est.reset_visual_tracking()
        self.assertFalse(est._win_has_pred)
        self.assertIsNone(odom._prev_gray)
        self.assertEqual(odom.stall_ticks, 0)
        self.assertAlmostEqual(odom.pose[0], est.x, places=4)
        self.assertAlmostEqual(odom.pose[1], est.y, places=4)

    def test_hot_enable_tree_updates_total_planned_and_jump_window_no_early_jump(self) -> None:
        from action.woodcutting import _WoodcuttingRunner
        from navigation.pose_fusion import PoseConfig, PoseEstimator2D
        from navigation.tsp_planner import PlannedSegment
        from navigation.weighted_grid import WeightedPath, WeightedWaypoint

        # 远距 (dist=42px > jump_win=21px) 走近 wp.jump=True 时绝不提前空跳；近距卡住 2 次必封边 replan。
        grid = WeightedTraversableGrid(np.ones((20, 20), np.float32), np.zeros((20, 20), np.uint8), np.zeros((20, 20), np.uint8), resolution_px=6)
        grid.jump_mask[5, 12] = 1
        fr = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = _DummyRuntime(fr)
        ad = _DummyAdapter()
        with tempfile.TemporaryDirectory() as td:
            runner = _WoodcuttingRunner(
                rt, WoodcuttingConfig(), store=IslandCacheStore(td), adapter=ad,
                tool_vision=_DummyToolVision(), food_vision=_DummyFoodVision(), pickup_detector=_DummyPickup(),
                dialogue_detector=None, map_session=_DummySession(fr), odometry=None,
                clock_fn=lambda: rt.now, init_map_fn=lambda *a, **k: None, eat_fn=lambda *a, **k: (True, 0, fr),
                dismiss_popup_fn=lambda *a, **k: (False, fr), cam_fn=lambda *a: None,
            )
            runner.grid = grid
            runner.est = PoseEstimator2D(x=30.0, y=33.0, yaw_deg=90.0, config=PoseConfig(v_walk_px_s=0.0))
            runner.jumper.cooldown_s = 0.0
            # dist = 75 - 30 = 45px > 21px -> 设短超时验证 0 次跳跃。
            seg_far = PlannedSegment("t1", WeightedPath((WeightedWaypoint(75.0, 33.0, jump=True),), 1.0, True))
            res_far = runner._navigate_segment(seg_far, ["t1"])
            self.assertEqual(res_far, "timeout")
            self.assertNotIn(0x20, ad.taps)

            # 移入起跳窗口 (dist = 15px <= 21px)，静止连跳 2 次 -> 封锁 8 邻接边并返回 replan。
            runner.est.x = 60.0
            res_near = runner._navigate_segment(seg_far, ["t1"])
            self.assertEqual(res_near, "replan")
            self.assertGreaterEqual(ad.taps.count(0x20), 2)
            self.assertTrue(len(runner.blocked_edges) >= 16)
            self.assertTrue(all(max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1 for a, b in runner.blocked_edges))


if __name__ == "__main__":
    unittest.main()
