"""回归验证实机首测（`#129` `星海星` @ `1920×1080`）暴露的 5 项纯 Python 修复。"""
from __future__ import annotations

from contextlib import contextmanager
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

from action.island_map import _parse_grid_dim, _read_self_name, run_island_map_init
from action.woodcutting import WoodcuttingConfig, run_auto_woodcutting
from navigation.island_cache import IslandCacheStore
from navigation.map_objects import ClassicalVoxelObjectDetector, MapObjectResult, TreeObject
from navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache, MAP_ZOOM_IN_PT, MAP_ZOOM_OUT_PT
from navigation.map_rectify import build_trapezoid_homography
from navigation.player_locator import PlayerArrowPose
from navigation.pose_fusion import _step_grid_swipe, reprobe_player_on_map
from navigation.weighted_grid import TERRAIN_FLAT, WeightedTraversableGrid


def _make_rich_world(w: int = 1900, h: int = 900, seed: int = 23) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(90, 210, size=(h, w, 3), dtype=np.uint8)
    world = cv2.GaussianBlur(base, (5, 5), 1.0)
    for y in range(40, h - 40, 75):
        for x in range(40, w - 40, 95):
            color = (int(rng.integers(30, 220)), int(rng.integers(30, 220)), int(rng.integers(30, 220)))
            if (x + y) % 2 == 0:
                cv2.rectangle(world, (x, y), (x + 34, y + 26), color, -1)
            else:
                cv2.circle(world, (x + 16, y + 14), 16, color, -1)
    return world


def _wrap_720(strip_1120x398: np.ndarray) -> np.ndarray:
    fr = np.full((720, 1280, 3), (58, 63, 65), dtype=np.uint8)
    fr[72 : 72 + 398, 90 : 90 + 1120] = strip_1120x398
    return fr


class _DummySession:
    def __init__(self, open_frame: np.ndarray | None) -> None:
        self._fr = open_frame

    @contextmanager
    def open(self, runtime):
        del runtime
        yield None if self._fr is None else self._fr.copy()

    def is_visible(self, frame, *, runtime=None) -> bool:
        del runtime
        return frame is not None


class LiveFirstTestRegressionTests(unittest.TestCase):
    def test_2d_graph_stitch_survives_isolated_tile0_and_builds_8_of_9(self) -> None:
        world = _make_rich_world(1900, 880)
        cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=0.5)
        # 3x3 蛇形采集顺序：(0,0),(0,1),(0,2),(1,2),(1,1),(1,0),(2,0),(2,1),(2,2)，步长 dx=260, dy=150。
        grid_coords = [(0, 0), (0, 1), (0, 2), (1, 2), (1, 1), (1, 0), (2, 0), (2, 1), (2, 2)]
        signs = [(1, 0), (1, 0), (0, 1), (-1, 0), (-1, 0), (0, 1), (1, 0), (1, 0)]
        frames = []
        for idx, (r, c) in enumerate(grid_coords):
            if idx == 0:
                # 模拟西北角纯海/纯雪孤立瓦片（与邻块零重叠），旧单链逻辑会卡死在 0 导致 9 进 1！
                blank = np.full((398, 1120, 3), (226, 214, 196), dtype=np.uint8)
                frames.append(_wrap_720(blank))
            else:
                ox, oy = 40 + c * 260, 40 + r * 150
                frames.append(_wrap_720(world[oy : oy + 398, ox : ox + 1120]))

        pano, meta = cache.stitch_tiles(frames, expected_signs=signs, grid_coords=grid_coords)
        self.assertEqual(meta["raw_tile_count"], 9)
        self.assertEqual(meta["tile_count"], 8)
        self.assertEqual(meta["rejected_count"], 1)
        self.assertEqual(meta["rejections"][0][0], 0)
        self.assertFalse(cache.is_collapsed(meta))
        self.assertGreater(pano.shape[1], meta["tile_w"] + 150)
        self.assertGreater(pano.shape[0], meta["tile_h"] + 100)
        self.assertEqual(len(cache.last_raw_tiles), 9)

    def test_is_collapsed_rejects_9_to_1_and_9_to_2_and_exports_debug_tiles(self) -> None:
        cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=1.0)
        self.assertTrue(cache.is_collapsed({"tile_count": 1, "raw_tile_count": 9, "tile_w": 1120, "tile_h": 398, "canvas_w": 1120, "canvas_h": 398, "scale": 1.0}))
        self.assertTrue(cache.is_collapsed({"tile_count": 2, "raw_tile_count": 9, "tile_w": 1120, "tile_h": 398, "canvas_w": 1300, "canvas_h": 398, "scale": 1.0}))
        self.assertFalse(cache.is_collapsed({"tile_count": 3, "raw_tile_count": 9, "tile_w": 1120, "tile_h": 398, "canvas_w": 1500, "canvas_h": 500, "scale": 1.0}))
        # 无 raw_tile_count 的旧 meta 保持兼容不误判。
        self.assertFalse(cache.is_collapsed({"tile_count": 1, "tile_w": 1120, "tile_h": 398, "canvas_w": 1120, "canvas_h": 398, "scale": 1.0}))

        # 9 块互不重叠噪声图 -> 9 进 1 被拦截，不覆盖旧缓存且导出 _failed_*/debug_tiles/。
        rng = np.random.default_rng(99)
        disjoint = [_wrap_720(rng.integers(40, 220, size=(398, 1120, 3), dtype=np.uint8)) for _ in range(10)]
        logs: list[str] = []
        swipes: list[tuple[int, int, int, int]] = []
        idx_box = [0]

        class _Rt:
            stopped = False

            def capture(self):
                fr = disjoint[min(idx_box[0], len(disjoint) - 1)]
                idx_box[0] += 1
                return fr.copy()

            def swipe(self, x1, y1, x2, y2, **kw):
                del kw
                swipes.append((x1, y1, x2, y2))

            def click(self, *a, **kw):
                del a, kw

            def ocr(self, **kw):
                del kw
                return [SimpleNamespace(text="星海星", score=0.95)]

            def log(self, msg, **kw):
                del kw
                logs.append(str(msg))

        with tempfile.TemporaryDirectory() as td:
            res = run_island_map_init(
                _Rt(), grid_rows=3, grid_cols=3, run_calibration=False,
                export_diagnostic=True, cache_root=td, map_session=_DummySession(disjoint[0]),
            )
            self.assertFalse(res.succeeded)
            self.assertEqual(res.reason, "stitch_failed")
            self.assertTrue(any("全景拼接失败" in m and "仅成功挂接" in m for m in logs))
            # 确认默认步长已收敛为 340px (810->470) / 160px (370->210)。
            self.assertIn((810, 290, 470, 290), swipes)
            self.assertIn((640, 370, 640, 210), swipes)
            failed_dirs = list(Path(td).glob("_failed_*/debug_tiles/tile_00.png"))
            self.assertTrue(len(failed_dirs) == 1)
            # 正式岛屿缓存未被写入。
            self.assertEqual(IslandCacheStore(td).list_island_ids(), [])

    def test_read_self_name_filters_ocr_noise_and_keeps_valid_names(self) -> None:
        pose = PlayerArrowPose((640.0, 300.0), (640.0, 310.0), 0.0, 200.0, 1.0, (630, 290, 20, 20), (600, 240, 80, 30))
        fr = np.zeros((720, 1280, 3), dtype=np.uint8)

        def _rt(hits):
            return SimpleNamespace(ocr=lambda **kw: hits)

        for bad in (
            [SimpleNamespace(text="1", score=0.4379)],
            [SimpleNamespace(text="1", score=0.99)],
            [SimpleNamespace(text="12345", score=0.95)],
            [SimpleNamespace(text="_", score=0.95)],
            [SimpleNamespace(text="...--!", score=0.95)],
            [SimpleNamespace(text="a", score=0.95)],
            [SimpleNamespace(text="幻歆", score=0.45)],
            [SimpleNamespace(text="地图", score=0.95)],
        ):
            self.assertEqual(_read_self_name(_rt(bad), fr, pose), "", f"should reject {bad}")

        self.assertEqual(_read_self_name(_rt([SimpleNamespace(text="幻歆", score=0.88)]), fr, pose), "幻歆")
        self.assertEqual(_read_self_name(_rt([SimpleNamespace(text="星", score=0.82)]), fr, pose), "星")
        self.assertEqual(_read_self_name(_rt([SimpleNamespace(text="Nova_1", score=0.90)]), fr, pose), "Nova1")
        self.assertEqual(_read_self_name(_rt([SimpleNamespace(text="微风")]), fr, pose), "微风")
        self.assertEqual(_parse_grid_dim(6, 4), 6)
        self.assertEqual(_parse_grid_dim(9, 4), 9)
        self.assertEqual(_parse_grid_dim(19, 4), 12)

    def test_woodcutting_logs_every_failure_and_auto_rescans_single_tile_cache(self) -> None:
        fr = np.full((720, 1280, 3), 120, dtype=np.uint8)

        def _mk_rt():
            rt = SimpleNamespace(
                controller=SimpleNamespace(), stopped=False, game_keys=None, logs=[],
                capture=lambda: fr, sleep=lambda _s: None, ocr=lambda **k: [],
                find_text=lambda *a, **k: None, click=lambda *a, **k: None,
            )
            rt.log = lambda msg, **k: rt.logs.append(str(msg))
            return rt

        ad = SimpleNamespace(controller=SimpleNamespace(), bindings={}, check=lambda: None, release=lambda: None)
        tv = SimpleNamespace(tool_tab_ready=False, specs={}, is_tool_visible=lambda *a, **k: True)
        fv = SimpleNamespace(inspect=lambda _f: SimpleNamespace(should_eat=False))
        pk = SimpleNamespace(detect=lambda *a, **k: None)

        with tempfile.TemporaryDirectory() as td:
            # 1) map_open_failed 必写日志。
            rt1 = _mk_rt()
            r1 = run_auto_woodcutting(rt1, cache_root=td, adapter=ad, tool_vision=tv, food_vision=fv, pickup_detector=pk, dialogue_detector=None, map_session=_DummySession(None), odometry=None, relative_camera_fn=lambda *a: None)
            self.assertEqual((r1.succeeded, r1.reason), (False, "map_open_failed"))
            self.assertTrue(any("未能打开" in m for m in rt1.logs))

            # 2) 单屏残图缓存 (tile_count=1, trees=0, 1120x398) 触发自动重扫；重扫后 0 树有效图清晰日志返回 True。
            store = IslandCacheStore(td)
            iid = "星海星_d46464a8"
            small = np.full((398, 1120, 3), 180, dtype=np.uint8)
            grid_ok = WeightedTraversableGrid(np.ones((20, 30), np.float32), np.zeros((20, 30), np.uint8), np.full((20, 30), TERRAIN_FLAT, np.uint8), resolution_px=6)
            h_eye = build_trapezoid_homography(1120, 398, top_width_ratio=1.0).tolist()
            store.save_pano(iid, small)
            store.save_meta(iid, {"island_id": iid, "planet_name": "星海星", "tile_count": 1, "raw_tile_count": 9, "tile_w": 1120, "tile_h": 398, "canvas_w": 1120, "canvas_h": 398, "H_rect": h_eye})
            store.save_grid(iid, grid_ok)
            store.save_objects(iid, MapObjectResult(trees=[]))

            rescan_calls = [0]

            def _fake_init(_rt, **kw):
                del kw
                rescan_calls[0] += 1
                big = np.full((620, 1560, 3), 180, dtype=np.uint8)
                store.save_pano(iid, big)
                store.save_meta(iid, {"island_id": iid, "planet_name": "星海星", "tile_count": 6, "raw_tile_count": 9, "tile_w": 1120, "tile_h": 398, "canvas_w": 1560, "canvas_h": 620, "H_rect": h_eye})
                store.save_objects(iid, MapObjectResult(trees=[TreeObject("t1", 60, 60, 60, 60, "plain", False, 0.9, 0.1, (50, 50, 20, 20))]))
                return SimpleNamespace(succeeded=True, island_id=iid, reason="ok")

            rt2 = _mk_rt()
            with (
                patch("action.woodcutting.match_existing_island_id", return_value=iid),
                patch("action.woodcutting._zoom_out_to_min", side_effect=lambda _r, f, _s: f),
                patch("action.woodcutting.reprobe_player_on_map", return_value=None),
            ):
                # 自动重扫后若定位仍失败 -> initial_locate_failed 且必写中文日志！
                r2 = run_auto_woodcutting(rt2, WoodcuttingConfig(auto_init_if_missing=True), cache_root=td, adapter=ad, tool_vision=tv, food_vision=fv, pickup_detector=pk, dialogue_detector=None, map_session=_DummySession(fr), odometry=None, init_map_fn=_fake_init, relative_camera_fn=lambda *a: None)
            self.assertEqual(rescan_calls[0], 1)
            self.assertEqual((r2.succeeded, r2.reason), (False, "initial_locate_failed"))
            self.assertTrue(any("单屏残图" in m for m in rt2.logs))
            self.assertTrue(any("定位到玩家" in m for m in rt2.logs))

            # 3) 有效图但当日模式 0 棵待处理树（fruit_only 遇 1 棵 plain）-> 打日志并返回 True。
            rt3 = _mk_rt()
            with (
                patch("action.woodcutting.match_existing_island_id", return_value=iid),
                patch("action.woodcutting._zoom_out_to_min", side_effect=lambda _r, f, _s: f),
                patch("action.woodcutting.locate_player_on_pano_720p", return_value=((60.0, 60.0), 0.0, 0.9, (640.0, 300.0))),
            ):
                r3 = run_auto_woodcutting(rt3, WoodcuttingConfig(mode="fruit_only"), cache_root=td, adapter=ad, tool_vision=tv, food_vision=fv, pickup_detector=pk, dialogue_detector=None, map_session=_DummySession(fr), odometry=None, relative_camera_fn=lambda *a: None)
            self.assertTrue(r3.succeeded)
            self.assertTrue(any("无待处理目标树" in m for m in rt3.logs))

    def test_reprobe_normalizes_zoom_and_uses_340_160_step(self) -> None:
        self.assertEqual(_step_grid_swipe(1, 0), (810, 290, 470, 290))
        self.assertEqual(_step_grid_swipe(0, 1), (640, 370, 640, 210))
        clicks: list[tuple[int, int]] = []
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)
        rt = SimpleNamespace(
            stopped=False,
            click=lambda x, y, **k: clicks.append((x, y)),
            capture=lambda: blank,
            swipe=lambda *a, **k: None,
            ocr=lambda **k: [],
        )
        cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=1.0)
        cache._set_pano_images(np.zeros((398, 1120, 3), dtype=np.uint8))
        cache.meta = {"west_x": 0.0, "east_x": 1120.0, "tile_w": 1120, "tile_h": 398, "canvas_w": 1120, "canvas_h": 398}
        h_eye = build_trapezoid_homography(1120, 398, top_width_ratio=1.0)
        reprobe_player_on_map(rt, cache, h_eye, grid_rows=1, grid_cols=1, map_session=_DummySession(blank))
        # 默认 zoom_mode="max"：先点 8 次放大按钮再定位。
        # 放大后一屏是局部平面，每像素对应的地面距离最稳定，球面拱曲的畸变最小。
        self.assertEqual(clicks, [MAP_ZOOM_IN_PT] * 8)

    def test_cold_blue_snow_shadow_filtered_while_cyan_house_kept(self) -> None:
        # 冬季雪地背景 (HSV ≈ 108, 16, 240)。
        pano = np.full((340, 620, 3), (242, 234, 226), dtype=np.uint8)
        # 1) 实机 bldg_0001：低饱和空心雪面 + 深紫蓝悬崖阴面 (H=125, S=144, V=105)。
        s1 = cv2.cvtColor(np.uint8([[[125, 144, 105]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        cv2.rectangle(pano, (35, 90), (100, 128), s1, 5)
        # 2) 实机 bldg_0002：冷蓝雪崖坡面 (H=108, S=127, V=207, ar=2.65)。
        s2 = cv2.cvtColor(np.uint8([[[108, 127, 207]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        cv2.rectangle(pano, (140, 95), (222, 126), s2, -1)
        # 3) 明亮冷蓝雪影 (H=106, S=117, V=230)。
        s3 = cv2.cvtColor(np.uint8([[[106, 117, 230]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        cv2.rectangle(pano, (260, 95), (335, 130), s3, -1)
        # 4) 真实河东青色屋 (42x58, HSV=[88, 106, 197], LAB_a≈103, 与中值背景核尺度匹配)。
        cyan = cv2.cvtColor(np.uint8([[[88, 106, 197]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        cv2.rectangle(pano, (430, 85), (472, 143), cyan, -1)

        res = ClassicalVoxelObjectDetector().detect(pano, meta={"canopy_px": 22.0})
        self.assertEqual(len(res.buildings), 1)
        self.assertGreater(res.buildings[0].x, 420.0)

    def test_defaults_4x4_auto_driver_dirty_name_scrub_and_unreachable_log(self) -> None:
        import inspect
        from action.island_map import run_island_map_update

        for fn in (run_island_map_init, run_island_map_update):
            sig = inspect.signature(fn)
            self.assertEqual(sig.parameters["grid_rows"].default, 4)
            self.assertEqual(sig.parameters["grid_cols"].default, 4)

        with tempfile.TemporaryDirectory() as td:
            store = IslandCacheStore(td)
            iid = "星海星_dirty001"
            world = _make_rich_world(1600, 620, seed=5)
            h_eye = build_trapezoid_homography(1120, 398, top_width_ratio=1.0).tolist()
            # 预埋实机同款脏昵称 "1"。
            store.save_pano(iid, world)
            store.save_meta(iid, {"island_id": iid, "planet_name": "星海星", "tile_count": 4, "raw_tile_count": 4, "tile_w": 1120, "tile_h": 398, "canvas_w": 1600, "canvas_h": 620, "H_rect": h_eye})
            store.save_calibration(iid, {"self_player_name": "1", "v_walk_px_s": 22.0})
            # 构造完全隔离不可达栅格（玩家在西 x=2，树在东 x=25，x=12 为深海墙）。
            cost = np.ones((20, 30), dtype=np.float32)
            cost[:, 12] = np.inf
            grid = WeightedTraversableGrid(cost, np.zeros((20, 30), np.uint8), np.full((20, 30), TERRAIN_FLAT, np.uint8), resolution_px=6)
            store.save_grid(iid, grid)
            store.save_objects(iid, MapObjectResult(trees=[TreeObject("t_iso", 150, 60, 150, 60, "plain", False, 0.9, 0.1, (140, 50, 20, 20))]))

            fr = _wrap_720(world[:398, :1120])
            logs: list[str] = []
            seen_snames: list[str | None] = []
            rt = SimpleNamespace(
                controller=SimpleNamespace(), stopped=False, game_keys=None,
                capture=lambda: fr, sleep=lambda _s: None, swipe=lambda *a, **k: None,
                click=lambda *a, **k: None, ocr=lambda **k: [SimpleNamespace(text="1", score=0.43)],
                find_text=lambda *a, **k: None, log=lambda m, **k: logs.append(str(m)),
            )
            ad = SimpleNamespace(controller=SimpleNamespace(), bindings={}, check=lambda: None, release=lambda: None)
            tv = SimpleNamespace(tool_tab_ready=False, specs={}, is_tool_visible=lambda *a, **k: True)
            fv = SimpleNamespace(inspect=lambda _f: SimpleNamespace(should_eat=False))
            pk = SimpleNamespace(detect=lambda *a, **k: None)

            def _fake_loc(_pc, _f, _h, *, ocr_fn=None, self_name=None, **_k):
                seen_snames.append(self_name)
                return ((15.0, 60.0), 0.0, 0.9, (640.0, 300.0))

            with (
                patch("action.woodcutting.match_existing_island_id", return_value=iid),
                patch("action.woodcutting._zoom_out_to_min", side_effect=lambda _r, f, _s: f),
                patch("action.woodcutting.locate_player_on_pano_720p", side_effect=_fake_loc),
            ):
                r_wc = run_auto_woodcutting(rt, cache_root=td, adapter=ad, tool_vision=tv, food_vision=fv, pickup_detector=pk, dialogue_detector=None, map_session=_DummySession(fr), odometry=None, relative_camera_fn=lambda *a: None)
            self.assertTrue(r_wc.succeeded)
            self.assertEqual(seen_snames, [None])
            self.assertTrue(any("均不可达" in m for m in logs))

            # 重建岛屿时：1) 自动尝试 _try_build_motion_driver；2) 清洗旧盘脏昵称 "1" 为 "" 落盘。
            built_driver = [0]
            stub_det = SimpleNamespace(name="stub", detect=lambda *_a, **_k: MapObjectResult())

            def _fake_sweep(pc, *_a, **_k):
                pc._set_pano_images(world)
                pc.meta = {"tile_count": 4, "raw_tile_count": 4, "tile_w": 1120, "tile_h": 398, "canvas_w": 1600, "canvas_h": 620, "scale": 1.0}
                return True

            with (
                patch("action.island_map.match_existing_island_id", return_value=iid),
                patch("action.island_map._sweep_2d_rectified", side_effect=_fake_sweep),
                patch("action.island_map._try_build_motion_driver", side_effect=lambda _r: (built_driver.__setitem__(0, built_driver[0] + 1) or None)),
            ):
                r_init = run_island_map_init(rt, run_calibration=True, export_diagnostic=False, cache_root=td, detector=stub_det, map_session=_DummySession(fr))
            self.assertTrue(r_init.succeeded)
            self.assertEqual(built_driver[0], 1)
            self.assertEqual(store.load_calibration(iid)["self_player_name"], "")


if __name__ == "__main__":
    unittest.main()
