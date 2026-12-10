"""离线回归测试（`#144`）：Voronoi 窄缝拼接、自适应扩扫、四向悬崖/瀑布/深海/软缓冲、假建筑、防抢占与导航防护。"""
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

from action.island_map import run_safe_auto_calibration
from action.woodcutting import WoodcuttingConfig, _WoodcuttingRunner, run_auto_woodcutting
from navigation._panorama_graph import (
    border_land_ratio,
    compute_outer_border_land_ratios,
    solve_tile_positions_graph,
    solve_tile_transforms_rigid_graph,
)
from navigation._panorama_reg import _dynamic_label_mask
from navigation._panorama_rigid import blend_rigid_tiles
from navigation.island_cache import IslandCacheStore
from navigation.map_objects import ClassicalVoxelObjectDetector, MapObjectResult, TreeObject, render_diagnostic_overlay
from navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache
from navigation.player_locator import locate_player_adaptive
from navigation.pose_fusion import PlayerMapAnchor, PoseConfig, PoseEstimator2D, locate_player_on_pano_detailed
from navigation.tsp_planner import PlannedSegment, _flat_zone_labels
from navigation.weighted_grid import (
    TERRAIN_BRIDGE,
    TERRAIN_CLIFF_1,
    TERRAIN_CLIFF_HIGH,
    TERRAIN_FLAT,
    TERRAIN_WATER_DEEP,
    WeightedPath,
    WeightedTraversableGrid,
    WeightedWaypoint,
    build_weighted_grid_from_panorama,
    weighted_astar_plan,
)


def _hsv_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


def _draw_badge(img: np.ndarray, x: int, y: int, w: int = 44, h: int = 18) -> tuple[int, int, int, int]:
    cv2.rectangle(img, (x - 2, y - 2), (x + w + 2, y + h + 2), (40, 44, 48), -1)
    for sx in range(x + 4, x + w - 4, 8):
        cv2.line(img, (sx, y + 3), (sx, y + h - 4), (244, 246, 248), 2)
    return (x, y, w, h)


def _draw_arrow_north(img: np.ndarray, x: int, y: int) -> None:
    cv2.rectangle(img, (x - 3, max(0, y - 2)), (x + 10, y + 7), (40, 44, 48), -1)
    cv2.fillConvexPoly(img, np.array([[x, y + 3], [x + 6, y + 3], [x + 3, y]], dtype=np.int32), (246, 247, 249))


class _DummySession:
    def __init__(self, fr: np.ndarray | None) -> None:
        self._fr = fr

    @contextmanager
    def open(self, runtime):
        del runtime
        yield None if self._fr is None else self._fr.copy()

    def is_visible(self, fr, *, runtime=None) -> bool:
        del runtime
        return fr is not None


class WoodcuttingRoutingAndTerrainFixesTests(unittest.TestCase):
    def test_voronoi_blend_removes_top_badge_ghost_without_holes_and_rejects_black_match(self) -> None:
        th, tw = 220, 420
        bg_top = np.full((th, tw, 3), (218, 224, 220), dtype=np.uint8)
        bg_bot = bg_top.copy()
        # 在下方瓦片的顶边 (y=6..28) 绘制黑边白字离屏标签，上方瓦片在该重叠区是干净雪地。
        _draw_badge(bg_bot, 180, 10, 56, 18)
        _draw_arrow_north(bg_bot, 205, 1)
        m_top = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        m_bot = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 90.0]], dtype=np.float64)
        dyns = [_dynamic_label_mask(bg_top), _dynamic_label_mask(bg_bot)]
        # 验证深色描边外环被 _dynamic_label_mask 覆盖。
        self.assertTrue(bool(np.any(dyns[1][8:30, 178:238])))
        pano, shifted, _, _ = blend_rigid_tiles(
            [bg_top, bg_bot], [0, 1], [m_top, m_bot], dyns, [None, None],
            max_canvas_w=1000, max_canvas_h=1000, gain_comp=False,
        )
        self.assertEqual(len(shifted), 2)
        # 重叠区 (y=98..120, x=178..238) 必须完全取上方干净雪地（亮度 > 200，无黑框残影）。
        patch = pano[98:120, 178:238]
        self.assertGreater(float(patch.min()), 195.0)
        # 仅有单块瓦片覆盖的纯底边内部不得被挖出黑洞。
        self.assertGreater(float(pano[290, 200].mean()), 195.0)

        # match_frame_rigid_to_pano：查询帧与纯黑角旋转全景无足够有效重叠时必须拒收。
        big = np.zeros((420, 720, 3), dtype=np.uint8)
        rng = np.random.default_rng(144)
        big[180:290, 300:460] = rng.integers(80, 210, size=(110, 160, 3), dtype=np.uint8)
        cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=0.5)
        cache._set_pano_images(big)
        cache.meta = {"west_x": 10.0, "east_x": 700.0, "scale": 0.5, "stitch_mode": "rigid_3dof"}
        query = np.full((720, 1280, 3), 60, dtype=np.uint8)
        query[72:470, 90:1210] = rng.integers(60, 220, size=(398, 1120, 3), dtype=np.uint8)
        ok_m, _, _ = cache.match_frame_transform(query, min_conf=0.35)
        self.assertFalse(ok_m)

    def test_border_land_ratio_and_auto_expand_south_row(self) -> None:
        ocean_tile = np.full((398, 1120, 3), _hsv_bgr(101, 250, 90), dtype=np.uint8)
        land_tile = np.full((398, 1120, 3), (235, 232, 226), dtype=np.uint8)
        self.assertLess(border_land_ratio(ocean_tile, "bottom"), 0.05)
        self.assertGreater(border_land_ratio(land_tile, "bottom"), 0.95)

        # 1x2 基础扫图底边全为陆地，开启 auto_expand 后应自动向南追加 1 行并在遇海洋底边后停止。
        rng = np.random.default_rng(77)
        frames = []
        for idx, is_ocean_bot in enumerate((False, False, True, True)):
            st = np.full((398, 1120, 3), (225, 222, 218), dtype=np.uint8)
            cv2.circle(st, (250 + idx * 140, 180), 40, (90, 130, 110), -1)
            st[40:300, 100:900] = np.clip(st[40:300, 100:900].astype(np.int16) + rng.integers(-25, 25, (260, 800, 3)), 0, 255).astype(np.uint8)
            st[:36, :] = _hsv_bgr(101, 250, 90)
            st[:, :36] = _hsv_bgr(101, 250, 90)
            st[:, -36:] = _hsv_bgr(101, 250, 90)
            if is_ocean_bot:
                st[-40:, :] = _hsv_bgr(101, 250, 90)
            fr = np.zeros((720, 1280, 3), dtype=np.uint8)
            fr[72:470, 90:1210] = st
            frames.append(fr)

        pos = [0]
        swipes: list[tuple[int, int, int, int]] = []
        rt = SimpleNamespace(
            stopped=False,
            capture=lambda: frames[min(pos[0], len(frames) - 1)].copy(),
            swipe=lambda x1, y1, x2, y2, **k: (swipes.append((x1, y1, x2, y2)), pos.__setitem__(0, pos[0] + 1)),
        )
        with tempfile.TemporaryDirectory() as td:
            cache = IslandPanoramaCache(cache_dir=td, config=ISLAND_2D_CONFIG, scale=0.5)
            with patch.object(cache, "stitch_tiles", return_value=(frames[0][:100, :100], {"tile_count": 4, "raw_tile_count": 4, "tile_w": 50, "tile_h": 50, "canvas_w": 100, "canvas_h": 100, "west_x": 0.0, "east_x": 100.0})) as m_st:
                cache.build_2d_grid_from_open_map(rt, frames[0], rows=1, cols=2, anchor_nw=False, auto_expand=True, max_expand_rows=4, max_expand_cols=4)
            args, kwargs = m_st.call_args
            self.assertEqual(len(args[0]), 4)
            self.assertEqual(kwargs["extra_meta"]["expanded_tiles"], 2)
            self.assertEqual(kwargs["extra_meta"]["grid_rows"], 2)

    def test_deep_ocean_waterfall_side_cliff_warm_flat_and_soft_corridor_buffer(self) -> None:
        h, w = 240, 420
        img = np.full((h, w, 3), (240, 236, 232), dtype=np.uint8)
        # 1) 外圈深蓝暗海 (V=32, S=255, H=101, LAB_a≈125) -> 必须封锁为 WATER_DEEP。
        img[:, :36] = _hsv_bgr(101, 255, 32)
        # 2) D 区河流种子 + 紧邻阴影暗瀑布 (H=100, S=90, V=130, A<=123) -> 测地补全后归 WATER_DEEP。
        img[20:90, 90:132] = _hsv_bgr(84, 210, 165)
        img[88:118, 90:132] = _hsv_bgr(100, 92, 130)
        # 3) 朝东高饱和亮蓝竖直侧崖 (H=118, S=108, V=120, bw=16, bh=70) -> 水平侧崖升为 CLIFF_HIGH。
        img[50:120, 210:226] = _hsv_bgr(118, 108, 120)
        # 4) F 区暖米灰亮广场面 (H=19, S=32, V=170, B>=130, L>=115) -> 不误标 CLIFF_HIGH。
        img[168:192, 160:260] = _hsv_bgr(19, 32, 170)

        grid = build_weighted_grid_from_panorama(img, resolution_px=6)
        self.assertGreater(int(np.count_nonzero(grid.terrain_code[:, :5] == TERRAIN_WATER_DEEP)), 100)
        self.assertFalse(grid.is_walkable(2, 20))
        gx_wf, gy_wf = grid.world_to_cell(110, 102)
        self.assertEqual(int(grid.terrain_code[gy_wf, gx_wf]), TERRAIN_WATER_DEEP)
        gx_sc, gy_sc = grid.world_to_cell(218, 84)
        self.assertEqual(int(grid.terrain_code[gy_sc, gx_sc]), TERRAIN_CLIFF_HIGH)
        fx0, fy0 = grid.world_to_cell(170, 170)
        fx1, fy1 = grid.world_to_cell(250, 190)
        self.assertEqual(int(np.count_nonzero(grid.terrain_code[fy0:fy1, fx0:fx1] == TERRAIN_CLIFF_HIGH)), 0)

        # 5) 1 格软绕行缓冲：双侧被 CLIFF_HIGH 夹住的窄缝 (x=10) 代价 4.5，A* 有宽敞平地绕路 (y=16) 时绕行，且平地 CC 不拆碎。
        gh, gw = 22, 24
        cost = np.ones((gh, gw), dtype=np.float32)
        jump = np.zeros((gh, gw), dtype=np.uint8)
        tc = np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8)
        tc[2:14, 8:10] = TERRAIN_CLIFF_HIGH
        tc[2:14, 11:13] = TERRAIN_CLIFF_HIGH
        cost[tc == TERRAIN_CLIFF_HIGH] = np.inf
        from navigation.weighted_grid import _apply_hazard_soft_buffer
        _apply_hazard_soft_buffer(cost, jump, tc, edge_cost=2.2, corridor_cost=4.5)
        self.assertAlmostEqual(float(cost[7, 10]), 4.5, places=3)
        self.assertAlmostEqual(float(cost[7, 7]), 2.2, places=3)
        self.assertEqual(int(tc[7, 10]), TERRAIN_FLAT)
        self.assertEqual(int(jump[7, 10]), 0)
        g_buf = WeightedTraversableGrid(cost, jump, tc, resolution_px=6)
        labels = _flat_zone_labels(g_buf)
        self.assertEqual(int(labels[7, 5]), int(labels[7, 15]))
        # 渲染诊断图含 Water:Blu 图例且深水叠层可见。
        diag = render_diagnostic_overlay(img, grid, MapObjectResult())
        self.assertEqual(diag.shape, img.shape)

    def test_four_false_buildings_filtered_while_keeping_real_houses(self) -> None:
        pano = np.full((380, 820, 3), (242, 234, 226), dtype=np.uint8)
        # 1) 深蓝海水 bldg_0001 (H=100, S=255, V=105, A≈124)
        cv2.rectangle(pano, (20, 90), (110, 128), _hsv_bgr(100, 255, 105), -1)
        # 2) 阳光暖沙滩 bldg_0002 (H=18, S=85, V=225, L≈204)
        cv2.rectangle(pano, (140, 90), (208, 130), _hsv_bgr(18, 85, 225), -1)
        # 3) 紫蓝悬崖阴影 bldg_0003 (63x55 AR=1.145, H=125, S=119, V=114, A≈140)
        cv2.rectangle(pano, (240, 85), (303, 140), _hsv_bgr(125, 119, 114), -1)
        # 4) 孤立窄小棕色木桩 bldg_0004 (16x33 area=528 < 1.25*22^2, H=16, S=168, V=130)
        cv2.rectangle(pano, (340, 95), (356, 128), _hsv_bgr(16, 168, 130), -1)
        # 5) 真青色屋 + 真广场棕青屋必须保留
        cv2.rectangle(pano, (440, 85), (482, 143), _hsv_bgr(88, 106, 197), -1)
        cv2.rectangle(pano, (560, 85), (604, 149), _hsv_bgr(105, 100, 205), -1)

        res = ClassicalVoxelObjectDetector().detect(pano, meta={"canopy_px": 22.0})
        xs = sorted(round(b.x, 1) for b in res.buildings)
        self.assertEqual(len(res.buildings), 2, f"got: {[(b.bbox, b.kind) for b in res.buildings]}")
        self.assertGreater(xs[0], 435.0)
        self.assertGreater(xs[1], 555.0)

    def test_unnamed_orange_does_not_shadow_offscreen_and_edge_name_only_rejected(self) -> None:
        fr = np.full((720, 1280, 3), (185, 192, 188), dtype=np.uint8)
        # 画面内部放一个无名孤立亮橙三角（如假橙点）。
        cv2.fillConvexPoly(fr, np.array([[500, 260], [484, 278], [516, 278]], dtype=np.int32), (118, 175, 255))
        # 顶边放带 OCR 名字的真实离屏标签 + ▲。
        nb = _draw_badge(fr, 920, 80, 48, 18)
        _draw_arrow_north(fr, 940, 68)
        ocr_off = lambda *, roi=None, frame=None: (
            [SimpleNamespace(text="StarFox", box=nb, score=0.93)] if (roi and roi[2] > 200) else []
        )
        # 1) 提供 self_name 时，无名橙点绝不能压过离屏 StarFox！
        r1 = locate_player_adaptive(fr, ocr_fn=ocr_off, self_name="StarFox", apply_ui_mask=True)
        self.assertFalse(r1.found)
        self.assertTrue(r1.offscreen)
        self.assertEqual(r1.offscreen_dir_xy, (0.0, -1.0))
        # 2) 首次无名定位 (self_name=None) 时，from_ocr 离屏名字同样优先于无名孤立橙点。
        r2 = locate_player_adaptive(fr, ocr_fn=ocr_off, self_name=None, apply_ui_mask=True)
        self.assertFalse(r2.found)
        self.assertTrue(r2.offscreen)
        # 3) ocr_fn=None 纯视觉模式下，仍正常命中在屏大橙三角（兼容既有纯视觉单测）。
        r3 = locate_player_adaptive(fr, ocr_fn=None, self_name=None, apply_ui_mask=True)
        self.assertTrue(r3.found)

        # 4) 贴顶边离屏 ▲ 单帧漏检（无小三角、无小人前景）-> 绝不回退为在屏 name_only，转为低权北向 offscreen。
        fr_edge = np.full((720, 1280, 3), (232, 234, 236), dtype=np.uint8)
        nb_e = _draw_badge(fr_edge, 760, 72, 48, 18)  # vy0=64 -> dist=8 <= 16
        ocr_e = lambda **k: [SimpleNamespace(text="StarFox", box=nb_e, score=0.91)]
        r_e = locate_player_adaptive(fr_edge, ocr_fn=ocr_e, self_name="StarFox", apply_ui_mask=True)
        self.assertFalse(r_e.found)
        self.assertTrue(r_e.offscreen)
        self.assertEqual(r_e.offscreen_dir_xy, (0.0, -1.0))

    def test_black_corner_anchor_rejected_and_slow_v_walk_calibration_rejected(self) -> None:
        # 1) 投影落入全景纯黑角 -> locate_player_on_pano_detailed 返回 None。
        pano = np.zeros((398, 1120, 3), dtype=np.uint8)
        pano[150:398, 400:1120] = 180
        cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=1.0)
        cache._set_pano_images(pano)
        cache.meta = {"west_x": 10.0, "east_x": 1100.0, "scale": 1.0}
        fr = np.full((720, 1280, 3), 180, dtype=np.uint8)
        # 玩家在 frame (160, 120) -> strip (70, 48) -> pano 黑角 (70, 48) (gray=0 <= 4)。
        cv2.fillConvexPoly(fr, np.array([[160, 110], [146, 128], [174, 128]], dtype=np.int32), (118, 175, 255))
        with patch.object(cache, "match_frame_transform", return_value=(True, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), 0.9)):
            self.assertIsNone(locate_player_on_pano_detailed(cache, fr, np.eye(3)))

        # 2) 自动标定拦截 3.365 px/s 极慢速噪声（回退 speed_out_of_range）。
        grid = WeightedTraversableGrid(np.ones((40, 40), np.float32), np.zeros((40, 40), np.uint8), np.full((40, 40), TERRAIN_FLAT, np.uint8), resolution_px=6)
        rng = np.random.default_rng(11)
        mfs = [rng.integers(0, 255, (720, 1280, 3), np.uint8) for _ in range(12)]
        k = [0]
        rt = SimpleNamespace(stopped=False, swipe=lambda *a, **kw: True, sleep=lambda _s: None, capture=lambda: mfs[(k.__setitem__(0, k[0] + 1) or k[0]) % len(mfs)])
        drv = SimpleNamespace(turn=lambda *a: None, move=lambda *a: None, release_all=lambda: None)
        with patch("action.island_map.reprobe_player_on_map", return_value=PlayerMapAnchor(93.4, 90.0, 0.0, 0.9, yaw_known=True)):
            cal = run_safe_auto_calibration(rt, cache, grid, ((90.0, 90.0), 0.0, True), np.eye(3), map_session=_DummySession(mfs[0]), motion_driver=drv, walk_sec=1.0)
        self.assertFalse(cal["calibrated"])
        self.assertEqual(cal["fallback_reason"], "speed_out_of_range")

    def test_in_place_turn_reprobe_publish_and_unreachable_diagnostics(self) -> None:
        # 1) abs(err) > 42° 时先松 W 原地转向对准再按 W 前进，并复位 VO；大转镜不触发 hard_stalled。
        events: list[str] = []
        fr = np.full((720, 1280, 3), 150, dtype=np.uint8)
        now = [0.0]
        rt = SimpleNamespace(
            controller=SimpleNamespace(), stopped=False, game_keys=None, logs=[],
            capture=lambda: fr, sleep=lambda s: now.__setitem__(0, now[0] + float(s)),
            ocr=lambda **k: [], find_text=lambda *a, **k: None, click=lambda *a, **k: None,
        )
        rt.log = lambda m, **k: rt.logs.append(str(m))
        ad = SimpleNamespace(
            controller=SimpleNamespace(), bindings={}, check=lambda: None, release=lambda: None,
            _down=lambda _b: events.append("w_down"), _up=lambda _b: events.append("w_up"),
        )
        with tempfile.TemporaryDirectory() as td:
            store = IslandCacheStore(Path(td) / "islands")
            runner = _WoodcuttingRunner(
                rt, WoodcuttingConfig(), store=store, adapter=ad,
                tool_vision=SimpleNamespace(tool_tab_ready=False, specs={}, is_tool_visible=lambda *a: True),
                food_vision=SimpleNamespace(inspect=lambda _f: SimpleNamespace(should_eat=False)),
                pickup_detector=SimpleNamespace(detect=lambda *a: None),
                dialogue_detector=None, map_session=_DummySession(fr), odometry=None,
                clock_fn=lambda: now[0], init_map_fn=lambda *a, **k: None, eat_fn=lambda *a, **k: (False, 0, None),
                dismiss_popup_fn=lambda *a: (False, None),
                cam_fn=lambda _c, dx, _dy: events.append(f"turn:{dx}"),
            )
            runner.grid = WeightedTraversableGrid(np.ones((30, 30), np.float32), np.zeros((30, 30), np.uint8), np.full((30, 30), TERRAIN_FLAT, np.uint8), resolution_px=6)
            runner.est = PoseEstimator2D(x=60.0, y=60.0, yaw_deg=0.0, config=PoseConfig(v_walk_px_s=90.0, deg_per_mouse_px=0.2), clock_fn=lambda: now[0])
            seg = PlannedSegment("t1", WeightedPath((WeightedWaypoint(60.0, 96.0, False, 6.0),), 6.0, True))  # 目标在正南 180° (err=180° > 42°)
            res_nav = runner._navigate_segment(seg, ["t1"])
            self.assertEqual(res_nav, "arrived")
            first_w = events.index("w_down")
            self.assertTrue(any(e.startswith("turn:") for e in events[:first_w]), f"expected in-place turn before W: {events[:10]}")

            # 2) _reprobe 成功后立刻 force=True 刷新 minimap_state.json。
            pub_calls: list[tuple[str, str, bool]] = []
            runner.pano_cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=1.0)
            runner.h_rect = np.eye(3)
            runner.island_id = "test_0001"
            runner.pub = SimpleNamespace(publish=lambda **kw: pub_calls.append((kw["phase"], kw["status_text"], kw["force"])))
            with patch("action.woodcutting.reprobe_player_on_map", return_value=PlayerMapAnchor(75.0, 82.0, 90.0, 0.9)):
                self.assertTrue(runner._reprobe(reason="sigma_xy", allow_cal=False))
            self.assertIn(("reprobe", "anchored:sigma_xy", True), pub_calls)

            # 3) 全不可达时打印精确诊断字段、刷新 minimap_state.json 且 stop_reason="all_unreachable"。
            iid = "diag_1122"
            pano = np.full((240, 360, 3), 180, dtype=np.uint8)
            c_iso = np.ones((40, 60), np.float32); c_iso[:, 20] = np.inf
            g_iso = WeightedTraversableGrid(c_iso, np.zeros((40, 60), np.uint8), np.full((40, 60), TERRAIN_FLAT, np.uint8), resolution_px=6, pano_w=360, pano_h=240)
            store.save_pano(iid, pano)
            store.save_meta(iid, {"island_id": iid, "planet_name": "测试星", "tile_count": 4, "raw_tile_count": 4, "tile_w": 360, "tile_h": 240, "canvas_w": 360, "canvas_h": 240, "scale": 1.0, "H_rect": np.eye(3).tolist()})
            store.save_grid(iid, g_iso)
            store.save_objects(iid, MapObjectResult(trees=[TreeObject("t_far", 260, 120, 260, 120, "plain", False, 0.9, 0.1, (250, 110, 20, 20))]))
            rt.logs.clear()
            with (
                patch("action.woodcutting.match_existing_island_id", return_value=iid),
                patch("action.woodcutting._zoom_out_to_min", side_effect=lambda _r, f, _s: f),
                patch("action.woodcutting.locate_player_on_pano_720p", return_value=((10.0, 120.0), 0.0, 0.9, (100.0, 200.0))),
            ):
                r_iso = run_auto_woodcutting(
                    rt, WoodcuttingConfig(), cache_root=store.root, adapter=ad,
                    tool_vision=SimpleNamespace(tool_tab_ready=False, specs={}, is_tool_visible=lambda *a: True),
                    food_vision=SimpleNamespace(inspect=lambda _f: SimpleNamespace(should_eat=False)),
                    pickup_detector=SimpleNamespace(detect=lambda *a: None),
                    dialogue_detector=None, map_session=_DummySession(fr), odometry=None, relative_camera_fn=lambda *a: None,
                )
            self.assertEqual(r_iso.reason, "all_unreachable")
            self.assertTrue(r_iso.succeeded)  # 保持与 test_woodcutting_live_fixes.py:330 兼容
            self.assertTrue(any("player_cc=" in m and "target_cc=" in m and "超出已建地图范围" in m for m in rt.logs), rt.logs)
            st_json = json.loads((Path(td) / "runtime" / "minimap_state.json").read_text(encoding="utf-8"))
            self.assertEqual(st_json["phase"], "unreachable")

    def test_auto_expand_reaches_7x4_ocean_beyond_two_south_rows(self) -> None:
        # 模拟 7 行 × 4 列虚拟岛屿（仅最外圈见海），从旧配置 3×3 起扫应自动扩满 7×4=28 块并报 ocean_reached。
        rows_n, cols_n = 7, 4
        ocean_bgr = _hsv_bgr(101, 250, 92)
        rng = np.random.default_rng(148)
        base_tex = rng.integers(-22, 22, (398, 1120, 3), dtype=np.int16)

        def _tile_at(r: int, c: int) -> np.ndarray:
            st = np.clip(np.full((398, 1120, 3), 226, dtype=np.int16) + np.roll(base_tex, r * 37 + c * 53, axis=1), 20, 245).astype(np.uint8)
            cv2.circle(st, (180 + c * 190, 90 + r * 38), 26, (70, 120, 95), -1)
            if r == 0:
                st[:36, :] = ocean_bgr
            if r == rows_n - 1:
                st[-36:, :] = ocean_bgr
            if c == 0:
                st[:, :36] = ocean_bgr
            if c == cols_n - 1:
                st[:, -36:] = ocean_bgr
            fr = np.zeros((720, 1280, 3), dtype=np.uint8)
            fr[72:470, 90:1210] = st
            return fr

        cur_rc = [0, 0]

        def _swipe(x1: int, y1: int, x2: int, y2: int, **_kw) -> None:
            dx, dy = x1 - x2, y1 - y2
            if abs(dx) >= abs(dy):
                cur_rc[1] = max(0, min(cols_n - 1, cur_rc[1] + (1 if dx > 0 else -1)))
            else:
                cur_rc[0] = max(0, min(rows_n - 1, cur_rc[0] + (1 if dy > 0 else -1)))

        rt = SimpleNamespace(stopped=False, capture=lambda: _tile_at(cur_rc[0], cur_rc[1]), swipe=_swipe)
        with tempfile.TemporaryDirectory() as td:
            cache = IslandPanoramaCache(cache_dir=td, config=ISLAND_2D_CONFIG, scale=0.5)
            dummy_meta = {"tile_count": 28, "raw_tile_count": 28, "tile_w": 50, "tile_h": 50, "canvas_w": 200, "canvas_h": 200, "west_x": 0.0, "east_x": 200.0}
            with patch.object(cache, "stitch_tiles", return_value=(np.zeros((200, 200, 3), np.uint8), dummy_meta)) as m_st:
                cache.build_2d_grid_from_open_map(rt, _tile_at(0, 0), rows=3, cols=3, anchor_nw=False, auto_expand=True)
            args, kwargs = m_st.call_args
            em = kwargs["extra_meta"]
            self.assertEqual(len(args[0]), rows_n * cols_n)
            self.assertEqual((em["grid_rows"], em["grid_cols"]), (rows_n, cols_n))
            self.assertEqual(em["expanded_tiles"], rows_n * cols_n - 9)
            self.assertEqual(em["south_stop_reason"], "ocean_reached")
            self.assertTrue(all(v < 0.12 for v in em["border_land_ratios"].values()), em["border_land_ratios"])

    def test_corner_south_stuck_retries_center_column_and_larger_step(self) -> None:
        # 模拟西南/东南边角 (r=0, c=0 / c=2) 往南拖卡死，但中段 (r=0, c=1) 仍有陆地且需加大步长才能下移到 r=1。
        ocean_bgr = _hsv_bgr(101, 250, 92)
        rng = np.random.default_rng(149)
        tex = rng.integers(-25, 25, (398, 1120, 3), dtype=np.int16)

        def _tile_at(r: int, c: int) -> np.ndarray:
            st = np.clip(np.full((398, 1120, 3), 220, dtype=np.int16) + np.roll(tex, r * 71 + c * 43, axis=1), 20, 245).astype(np.uint8)
            cv2.rectangle(st, (160 + c * 220, 120 + r * 80), (240 + c * 220, 200 + r * 80), (80, 110, 140), -1)
            st[:36, :] = ocean_bgr
            if c == 0:
                st[:, :36] = ocean_bgr
            if c == 2:
                st[:, -36:] = ocean_bgr
            if r == 1:
                st[-36:, :] = ocean_bgr
            fr = np.zeros((720, 1280, 3), dtype=np.uint8)
            fr[72:470, 90:1210] = st
            return fr

        cur_rc = [0, 0]

        def _swipe(x1: int, y1: int, x2: int, y2: int, **_kw) -> None:
            dx, dy = x1 - x2, y1 - y2
            if abs(dx) >= abs(dy):
                cur_rc[1] = max(0, min(2, cur_rc[1] + (1 if dx > 0 else -1)))
            elif dy > 0:
                # 仅在中段列 c=1 且加大纵向步长 (y1-y2 > 160) 时允许从 r=0 下移到 r=1。
                if cur_rc[0] == 0 and cur_rc[1] == 1 and dy > 160:
                    cur_rc[0] = 1

        rt = SimpleNamespace(stopped=False, capture=lambda: _tile_at(cur_rc[0], cur_rc[1]), swipe=_swipe)
        with tempfile.TemporaryDirectory() as td:
            cache = IslandPanoramaCache(cache_dir=td, config=ISLAND_2D_CONFIG, scale=0.5)
            dummy_meta = {"tile_count": 6, "raw_tile_count": 6, "tile_w": 50, "tile_h": 50, "canvas_w": 200, "canvas_h": 200, "west_x": 0.0, "east_x": 200.0}
            with patch.object(cache, "stitch_tiles", return_value=(np.zeros((200, 200, 3), np.uint8), dummy_meta)) as m_st:
                cache.build_2d_grid_from_open_map(rt, _tile_at(0, 0), rows=1, cols=3, anchor_nw=False, auto_expand=True, v_swipe_px=160)
            args, kwargs = m_st.call_args
            self.assertEqual(kwargs["extra_meta"]["grid_rows"], 2)
            self.assertEqual(len(args[0]), 6)
            self.assertEqual(set(kwargs["grid_coords"]), {(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)})

    def test_outer_border_ratios_per_row_and_low1_non_adjacent_seq_edge_skip(self) -> None:
        # 1) 底行 (1,3) 单独向右突出且右侧见海，不得遮蔽上行 (0,2) 右侧外露陆地缺口。
        ocean = np.full((120, 200, 3), _hsv_bgr(101, 250, 90), dtype=np.uint8)
        east_land = ocean.copy()
        east_land[:, -32:] = (232, 228, 222)
        tiles = [ocean, east_land, ocean, ocean]
        gc = [(0, 1), (0, 2), (1, 2), (1, 3)]
        ratios = compute_outer_border_land_ratios(tiles, gc, lambda x: x, band_px=24)
        self.assertGreater(ratios["right"], 0.90)
        self.assertLess(ratios["left"], 0.05)

        # 2) [LOW-1] 顺序相邻索引 (1, 2) 若网格曼哈顿距离 != 1，平移/刚性图均不得发起 (1, 2) 配准。
        st = [np.full((60, 80, 3), 120 + i * 10, dtype=np.uint8) for i in range(3)]
        gc_jump = [(0, 0), (1, 0), (0, 1)]  # (1,2) 曼哈顿距离 = 2 != 1，但 (0,2) 距离 = 1
        seen_t: list[tuple[int, int]] = []
        id_map = {id(x): i for i, x in enumerate(st)}

        def _est_t(a, b, **_kw):
            seen_t.append((id_map[id(a)], id_map[id(b)]))
            return (True, 20.0, 0.0, 0.9, "ok")

        solve_tile_positions_graph(
            st, expected_signs=None, grid_coords=gc_jump, estimate_fn=_est_t, min_step_px=4.0, max_step_px=80.0,
            max_cross_px=40.0, max_abs_x=500.0, max_abs_y=500.0, inner_margin_ratio=0.1, zero_ncc_dup_thresh=0.98,
        )
        self.assertNotIn((1, 2), seen_t)
        self.assertIn((0, 2), seen_t)

        seen_r: list[tuple[int, int]] = []

        def _est_r(a, b, **_kw):
            seen_r.append((id_map[id(a)], id_map[id(b)]))
            m = np.array([[1.0, 0.0, 20.0], [0.0, 1.0, 0.0]], dtype=np.float64)
            return (True, m, 20.0, 0.0, 0.0, 0.9, "ok")

        solve_tile_transforms_rigid_graph(
            st, expected_signs=None, grid_coords=gc_jump, estimate_rigid_fn=_est_r, max_angle_deg=10.5, min_step_px=4.0, max_step_px=80.0,
            max_cross_px=40.0, max_abs_x=500.0, max_abs_y=500.0, inner_margin_ratio=0.1, zero_ncc_dup_thresh=0.98,
        )
        self.assertNotIn((1, 2), seen_r)
        self.assertIn((0, 2), seen_r)

    def test_top_edge_y81_offscreen_with_dark_bg_and_detailed_fallback(self) -> None:
        # 复现实机 20:45:19..22：box=[594, 81, 41, 23]（vy0=64 -> dist=17），下方紧邻暗色海/崖使 has_char=True，仍须判北向离屏！
        fr = np.full((720, 1280, 3), (228, 232, 236), dtype=np.uint8)
        nb = _draw_badge(fr, 594, 81, 41, 23)
        cv2.rectangle(fr, (592, 108), (636, 150), (75, 48, 22), -1)  # 暗色海/崖前景诱发 has_char=True
        ocr_fn = lambda **k: [SimpleNamespace(text="Nova", box=nb, score=0.997)]
        for sn in ("Nova", None):
            res = locate_player_adaptive(fr, ocr_fn=ocr_fn, self_name=sn, apply_ui_mask=True)
            self.assertFalse(res.found, f"self_name={sn}: {res}")
            self.assertTrue(res.offscreen, f"self_name={sn}: {res}")
            self.assertEqual(res.offscreen_dir_xy, (0.0, -1.0))

        # 实机尺寸微弱顶边 ▲=[610, 69, 9, 8] 也能被 _find_edge_arrow_near_box 直接捕获。
        fr_tri = fr.copy()
        cv2.rectangle(fr_tri, (607, 66), (621, 79), (58, 62, 68), -1)
        cv2.fillConvexPoly(fr_tri, np.array([[610, 76], [618, 76], [614, 69]], dtype=np.int32), (205, 207, 209))
        r_tri = locate_player_adaptive(fr_tri, ocr_fn=ocr_fn, self_name="Nova", apply_ui_mask=True)
        self.assertTrue(r_tri.offscreen)
        self.assertEqual(r_tri.offscreen_dir_xy, (0.0, -1.0))

        # locate_player_on_pano_detailed：若 name_only 在边缘带内投影落黑角/失配，降级返回 offscreen 而非 None。
        pano = np.zeros((398, 1120, 3), dtype=np.uint8)
        cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=1.0)
        cache._set_pano_images(pano)
        cache.meta = {"west_x": 10.0, "east_x": 1100.0, "scale": 1.0}
        fake_res = SimpleNamespace(
            found=True, offscreen=False, foot_xy=(614.0, 128.0), arrow_xy=None, yaw_deg=None,
            score=50.0, source="name_only", discovered_name="Nova", offscreen_dir_xy=None,
            ambiguous=False, candidates=(SimpleNamespace(name="Nova", foot_xy=(614.0, 128.0), name_bbox=(594, 92, 41, 20)),),
        )
        with patch("navigation.pose_fusion.locate_player_adaptive", return_value=fake_res):
            det = locate_player_on_pano_detailed(cache, fr, np.eye(3))
        self.assertIsNotNone(det)
        assert det is not None
        self.assertTrue(det.offscreen)
        self.assertEqual(det.offscreen_dir_xy, (0.0, -1.0))

    def test_vertical_tree_row_splits_and_keeps_high_sat_green_roof_and_filters_shadows(self) -> None:
        pano = np.full((320, 520, 3), (238, 236, 232), dtype=np.uint8)
        tree_bgr = _hsv_bgr(44, 110, 178)
        trunk_bgr = (48, 56, 66)
        # 4 棵单树提供 tree_s_med ≈ 110 参考。
        for i in range(4):
            tx = 30 + i * 52
            cv2.rectangle(pano, (tx, 40), (tx + 21, 61), tree_bgr, -1)
            cv2.rectangle(pano, (tx + 7, 62), (tx + 14, 68), trunk_bgr, -1)
        # 3 棵竖排紧贴普通饱和度连片树冠 (22×66, S=110) + 最底树干 -> 切分为 3 棵树，不误判建筑。
        cv2.rectangle(pano, (280, 90), (301, 155), tree_bgr, -1)
        cv2.rectangle(pano, (287, 156), (294, 162), trunk_bgr, -1)
        # 高饱和真绿顶小木屋 (24×74, S=172 -> diff=62 >= 36) -> 必须保留为 green_roof 建筑。
        cv2.rectangle(pano, (360, 90), (383, 163), _hsv_bgr(41, 172, 217), -1)
        # 接缝极小极亮碎片 (31×10 area=310 < 0.90*484) -> 过滤不判建筑。
        cv2.rectangle(pano, (140, 210), (170, 219), _hsv_bgr(60, 112, 250), -1)

        res = ClassicalVoxelObjectDetector().detect(pano, meta={"canopy_px": 22.0})
        self.assertEqual(len(res.trees), 7, f"got trees={[t.bbox for t in res.trees]} bldgs={[b.bbox for b in res.buildings]}")
        self.assertEqual(len(res.buildings), 1)
        self.assertEqual(res.buildings[0].kind, "green_roof")
        self.assertGreater(res.buildings[0].x, 355.0)

        # 右下悬崖亮蓝雪影 (H=100,S=130,V=255) 与中亮蓝影 (H=106,S=166,V=165) 不误染 WATER_DEEP，真深海仍封锁。
        sh_img = np.full((180, 320, 3), (240, 238, 234), dtype=np.uint8)
        sh_img[:, :36] = _hsv_bgr(101, 255, 88)
        sh_img[50:110, 110:145] = _hsv_bgr(100, 130, 255)
        sh_img[50:110, 190:225] = _hsv_bgr(106, 166, 165)
        g = build_weighted_grid_from_panorama(sh_img, resolution_px=6)
        self.assertGreater(int(np.count_nonzero(g.terrain_code[:, :5] == TERRAIN_WATER_DEEP)), 80)
        self.assertEqual(int(np.count_nonzero(g.terrain_code[10:17, 19:23] == TERRAIN_WATER_DEEP)), 0)
        self.assertEqual(int(np.count_nonzero(g.terrain_code[10:17, 32:37] == TERRAIN_WATER_DEEP)), 0)

    def test_snow_not_masked_as_dyn_label_feat_cache_and_stretched_bright_trees(self) -> None:
        # 1) _dynamic_label_mask：纯白亮雪块（无深描边）与 3x3 亮橙果点不得被误掩蔽；黑底白字昵称与大橙三角必须掩蔽。
        tile = np.full((200, 320, 3), (205, 210, 208), dtype=np.uint8)
        cv2.rectangle(tile, (60, 80), (96, 108), (248, 250, 249), -1)  # 无描边亮雪块
        cv2.rectangle(tile, (140, 90), (142, 92), _hsv_bgr(14, 220, 235), -1)  # 9px 小果点
        _draw_badge(tile, 200, 80, 48, 18)  # 真黑边白字浮空标签
        cv2.fillConvexPoly(tile, np.array([[220, 145], [210, 160], [230, 160]], np.int32), _hsv_bgr(14, 220, 235))
        dm = _dynamic_label_mask(tile)
        self.assertEqual(int(np.count_nonzero(dm[82:106, 62:94])), 0)
        self.assertEqual(int(np.count_nonzero(dm[90:93, 140:143])), 0)
        self.assertTrue(bool(np.any(dm[80:98, 200:248])))
        self.assertTrue(bool(np.any(dm[146:159, 214:226])))

        # 2) prepare_rigid_tile_features + 向量化 rigid_2d_ransac：与无缓存配准一致且拒收纯海低纹理。
        from navigation._panorama_rigid import estimate_tile_rigid_transform, prepare_rigid_tile_features

        rng = np.random.default_rng(152)
        world = np.full((340, 560, 3), 140, dtype=np.uint8)
        for _ in range(90):
            cx, cy = int(rng.integers(20, 540)), int(rng.integers(20, 320))
            cv2.circle(world, (cx, cy), int(rng.integers(6, 18)), tuple(int(v) for v in rng.integers(40, 215, 3)), -1)
        t0 = world[40:260, 40:380].copy()
        m_gt = cv2.getRotationMatrix2D((280.0, 150.0), 4.0, 1.0)
        w_rot = cv2.warpAffine(world, m_gt, (560, 340))
        t1 = w_rot[40:260, 120:460].copy()
        feats = prepare_rigid_tile_features([t0, t1])
        r_raw = estimate_tile_rigid_transform(t0, t1, expected_sign=(1, 0), max_angle_deg=10.5, return_reason=True)
        r_cac = estimate_tile_rigid_transform(t0, t1, expected_sign=(1, 0), max_angle_deg=10.5, return_reason=True, prev_feat=feats[0], curr_feat=feats[1])
        self.assertTrue(r_raw[0] and r_cac[0], (r_raw, r_cac))
        self.assertLess(abs(r_raw[4] - r_cac[4]), 0.25)
        self.assertLess(abs(r_raw[2] - r_cac[2]), 1.0)
        sea = np.full((220, 340, 3), _hsv_bgr(101, 250, 88), dtype=np.uint8)
        self.assertFalse(estimate_tile_rigid_transform(sea, sea.copy(), expected_sign=(1, 0), max_angle_deg=10.5)[0])

        # 3) map_objects：过滤极窄紫红崖影 (H=158)，回收普通饱和度微拉伸亮绿树、不误标亮绿双树为 building，保留真屋与栈桥。
        pano = np.full((360, 620, 3), (238, 236, 232), dtype=np.uint8)
        t_bgr, tr_bgr = _hsv_bgr(44, 110, 226), (48, 56, 66)
        for i in range(4):
            tx = 25 + i * 48
            cv2.rectangle(pano, (tx, 30), (tx + 19, 49), t_bgr, -1)
            cv2.rectangle(pano, (tx + 6, 50), (tx + 13, 56), tr_bgr, -1)
        # 极窄紫红崖影 (12×39, H=158) -> 过滤。
        cv2.rectangle(pano, (260, 30), (271, 68), _hsv_bgr(158, 95, 130), -1)
        # 接缝微拉伸亮绿单树 (29×22, H=42, S=110, V=236) + 树干 -> 回收为树，不判 building。
        cv2.rectangle(pano, (60, 120), (88, 141), _hsv_bgr(42, 110, 236), -1)
        cv2.rectangle(pano, (70, 142), (79, 149), tr_bgr, -1)
        # 普通饱和度亮绿连片双树 (46×20, area=920 <= 2.35*400, 无树干) -> 不判 building。
        cv2.rectangle(pano, (140, 120), (185, 139), _hsv_bgr(43, 102, 234), -1)
        # 真高饱和绿顶屋 (26×62, S=172) + 真暗角低亮屋 (32×34, H=44, V=112) + 南大木栈桥 (46×52) -> 全部保留！
        cv2.rectangle(pano, (260, 120), (285, 181), _hsv_bgr(42, 172, 218), -1)
        cv2.rectangle(pano, (340, 120), (371, 153), _hsv_bgr(44, 86, 112), -1)
        cv2.rectangle(pano, (440, 120), (485, 171), _hsv_bgr(30, 88, 248), -1)

        out = ClassicalVoxelObjectDetector().detect(pano, meta={"canopy_px": 20.0})
        self.assertEqual(len(out.trees), 5, f"trees={[t.bbox for t in out.trees]}")
        self.assertEqual(len(out.buildings), 3, f"bldgs={[(b.bbox, b.kind) for b in out.buildings]}")
        self.assertEqual(sum(1 for b in out.buildings if b.kind == "green_roof"), 1)

    def test_spherical_unwarp_roundtrip_and_dark_ocean_and_reprobe_grid(self) -> None:
        import math
        from navigation._panorama_rigid import compose_rigid_2x3, invert_rigid_2x3
        from navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache
        from navigation.pose_fusion import reprobe_player_on_map
        from navigation._panorama_spherical import (
            DEFAULT_UNWARP_ROI,
            SphericalUnwarpSpec,
            _check_affine_bounds,
            clamp_reprobe_grid,
            optimize_rigid_pose_graph,
            project_frame_pt_to_unwarped,
            project_unwarped_pt_to_frame,
            prune_rigid_graph_edges,
            refine_tiles_affine_6dof,
        )
        from navigation._panorama_sweep import border_land_ratio

        # 1) 球面+针孔正向/逆向点映射往返误差 < 0.25 px（含裁剪条外 y=514/565 南滩点）。
        sp = SphericalUnwarpSpec()
        sp_rt = SphericalUnwarpSpec.from_dict(sp.to_dict())
        self.assertEqual(sp_rt, sp)
        for fx in (120.0, 640.0, 766.5, 1140.0):
            for fy in (80.0, 290.0, 468.0, 514.0, 565.0):
                ux, uy = project_frame_pt_to_unwarped(fx, fy, DEFAULT_UNWARP_ROI, sp)
                fx2, fy2 = project_unwarped_pt_to_frame(ux, uy, DEFAULT_UNWARP_ROI, sp)
                self.assertLess(math.hypot(fx - fx2, fy - fy2), 0.25, (fx, fy))

        # 2) Huber SE(2) IRLS：注入 +80px 重复树错配边 + 反号旋转边后恢复真值误差 < 2px。
        tw, th = 240, 160
        tc = np.array([tw * 0.5, th * 0.5], dtype=np.float64)

        def _se2(cx: float, cy: float, deg: float) -> np.ndarray:
            rad = math.radians(deg)
            rm = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]], dtype=np.float64)
            tv = np.array([cx, cy], dtype=np.float64) - rm @ tc
            return np.hstack([rm, tv[:, None]]).astype(np.float64)

        gc = [(r, c) for r in range(3) for c in range(3)]
        gt = {i: _se2(120.0 + gc[i][1] * 140.0, 80.0 + gc[i][0] * 100.0, (gc[i][1] - 1) * 2.0) for i in range(9)}
        edges = []
        for u in range(9):
            for v in range(u + 1, 9):
                if abs(gc[u][0] - gc[v][0]) + abs(gc[u][1] - gc[v][1]) == 1:
                    m_uv = compose_rigid_2x3(invert_rigid_2x3(gt[v]), gt[u])
                    if (u, v) == (7, 8):
                        # 注入 +80px 重复果树错跳边
                        m_bad = _se2(120.0 - 220.0, 80.0, -2.0)
                        edges.append((u, v, m_bad, 0.72))
                    elif (u, v) == (4, 5):
                        # 注入反号旋转离群边 (+5.5° 替代真值 -2.0°)
                        m_flip = _se2(120.0 - 140.0, 80.0, 5.5)
                        edges.append((u, v, m_flip, 0.68))
                    else:
                        edges.append((u, v, m_uv, 0.88))
        pruned, n_pr = prune_rigid_graph_edges(edges, gc, (tw, th))
        self.assertGreaterEqual(n_pr, 1)
        rng = np.random.default_rng(158)
        noisy_init = {
            i: (_se2(120.0 + gc[i][1] * 140.0 + float(rng.uniform(-4, 4)), 80.0 + gc[i][0] * 100.0 + float(rng.uniform(-4, 4)), (gc[i][1] - 1) * 2.0) if i != 4 else gt[4].copy())
            for i in range(9)
        }
        opt, _, _ = optimize_rigid_pose_graph(noisy_init, edges, root=4, tile_wh=(tw, th))
        r4_inv = invert_rigid_2x3(gt[4])
        for i in range(9):
            gt_rel = compose_rigid_2x3(r4_inv, gt[i])
            c_gt = gt_rel[:, :2] @ tc + gt_rel[:, 2]
            c_op = opt[i][:, :2] @ tc + opt[i][:, 2]
            self.assertLess(float(np.linalg.norm(c_gt - c_op)), 2.0, f"node {i}")

        # 3) 6-DOF 仿射正则精配：缩放/剪切越界被拒绝并回退刚体解。
        m_rig = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        self.assertFalse(_check_affine_bounds(np.array([[1.08, 0.0, 0.0], [0.0, 1.0, 0.0]]), m_rig, tc))
        self.assertFalse(_check_affine_bounds(np.array([[1.0, 0.09, 0.0], [0.0, 1.0, 0.0]]), m_rig, tc))
        # 对人为强缩放 1.10x 的第二块瓦片，refine_tiles_affine_6dof 必须安全回退刚体解。
        base = np.full((180, 260, 3), 140, dtype=np.uint8)
        for _ in range(70):
            cv2.circle(base, (int(rng.integers(15, 245)), int(rng.integers(15, 165))), int(rng.integers(5, 14)), tuple(int(v) for v in rng.integers(30, 225, 3)), -1)
        m_big = cv2.getRotationMatrix2D((130.0, 90.0), 0.0, 1.12)
        scaled_tile = cv2.warpAffine(base, m_big, (260, 180))
        rig_map = {0: m_rig.copy(), 1: m_rig.copy()}
        out_aff, st_aff = refine_tiles_affine_6dof([base, scaled_tile], rig_map, [(0, 1, m_rig, 0.9)], root=0, reg_linear=0.05)
        self.assertTrue(np.allclose(out_aff[1], m_rig) or _check_affine_bounds(out_aff[1], m_rig, np.array([130.0, 90.0])), st_aff)

        # 4) border_land_ratio 深暗外海 (H∈[85,126], V<=48, S>=100) 归海洋不误计陆地。
        dark_sea = np.full((120, 240, 3), _hsv_bgr(104, 115, 36), dtype=np.uint8)
        for side in ("top", "bottom", "left", "right"):
            self.assertEqual(border_land_ratio(dark_sea, side), 0.0)
        snow_strip = np.full((120, 240, 3), (235, 238, 240), dtype=np.uint8)
        self.assertGreater(border_land_ratio(snow_strip, "top"), 0.95)

        # 5) clamp_reprobe_grid 与 reprobe_player_on_map 8×4 网格命中 dr=+3 南海岸玩家。
        self.assertEqual(clamp_reprobe_grid({"grid_rows": 8, "grid_cols": 4}), (8, 4))
        self.assertEqual(clamp_reprobe_grid({"grid_rows": 12, "grid_cols": 9}), (8, 6))
        self.assertEqual(clamp_reprobe_grid({"grid_rows": 2, "grid_cols": 1}), (3, 3))

        world = np.full((900, 1400, 3), 135, dtype=np.uint8)
        for _ in range(180):
            cv2.circle(world, (int(rng.integers(30, 1370)), int(rng.integers(30, 870))), int(rng.integers(8, 22)), tuple(int(v) for v in rng.integers(45, 220, 3)), -1)
        cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=1.0)
        cache._set_pano_images(world)
        cache.meta = {"west_x": 10.0, "east_x": 1390.0, "tile_w": 1120, "tile_h": 398, "canvas_w": 1400, "canvas_h": 900, "scale": 1.0, "grid_rows": 8, "grid_cols": 4}
        cur_rc = [0, 0]

        def _cap():
            r, c = cur_rc
            fr = np.full((720, 1280, 3), (58, 62, 65), dtype=np.uint8)
            fr[72:470, 90:1210] = world[180:578, 120:1240]
            if (r, c) == (3, 0):
                # 玩家位于 dr=+3 南海岸（需 8×4 螺旋而非 3×3 才能扫到）
                cv2.fillConvexPoly(fr, np.array([[640, 500], [620, 520], [660, 520]], dtype=np.int32), (118, 175, 255))
            return fr

        def _sw(x1, y1, x2, y2, **kw):
            del kw
            if abs(x2 - x1) >= abs(y2 - y1):
                cur_rc[1] += 1 if (x2 < x1) else -1
            else:
                cur_rc[0] += 1 if (y2 < y1) else -1

        class _Sess:
            def open(self, _rt):
                class _Ctx:
                    def __enter__(self_c):
                        return _cap()
                    def __exit__(self_c, *a):
                        return False
                return _Ctx()
            def is_visible(self, _fr, runtime=None):
                del runtime
                return True

        logs: list[str] = []
        rt = SimpleNamespace(stopped=False, capture=_cap, swipe=_sw, click=lambda *a, **k: None, log=lambda m, **k: logs.append(m))
        anc_3x3 = reprobe_player_on_map(rt, cache, np.eye(3), grid_rows=3, grid_cols=3, zoom_mode="keep", map_session=_Sess())
        self.assertIsNone(anc_3x3)
        self.assertTrue(any("3×3" in m and "已滑动" in m for m in logs), logs)
        cur_rc[:] = [0, 0]
        er, ec = clamp_reprobe_grid(cache.meta)
        anc_8x4 = reprobe_player_on_map(rt, cache, np.eye(3), grid_rows=er, grid_cols=ec, zoom_mode="keep", map_session=_Sess())
        self.assertIsNotNone(anc_8x4)
        assert anc_8x4 is not None
        self.assertTrue(anc_8x4.used_spiral)

    def test_blend_smooth_edge_ramps_reef_6dof_and_cyan_house_no_nriv(self) -> None:
        from navigation._panorama_affine import _find_ocean_reef_centers, _ocean_mask_bgr, refine_tiles_affine_6dof
        from navigation._panorama_blend import blend_rigid_tiles
        from navigation.map_objects import BuildingObject
        from navigation.weighted_grid import TERRAIN_RIVER_NARROW

        # 1) blend_rigid_tiles：相邻微偏 5px 的两块渐变海瓦片在 y=42 与 x=tw-78 处不得出现硬阶跃细条纹。
        th, tw = 398, 600
        g_y = np.linspace(120, 150, th, dtype=np.float32)[:, None]
        g_x = np.linspace(-10, 10, tw, dtype=np.float32)[None, :]
        t0 = np.clip(np.stack([g_y + 35 + g_x, g_y + g_x, g_y - 60 + g_x], axis=2), 0, 255).astype(np.uint8)
        t1 = np.clip(t0.astype(np.float32) + np.array([18.0, 12.0, -4.0], dtype=np.float32), 0, 255).astype(np.uint8)
        m0 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        m1 = np.array([[1.0, 0.0, 260.0], [0.0, 1.0, 6.0]], dtype=np.float64)
        dm = [np.zeros((th, tw), dtype=bool), np.zeros((th, tw), dtype=bool)]
        pano_b, _, _, _ = blend_rigid_tiles([t0, t1], [0, 1], [m0, m1], dm, [None, None], max_canvas_w=1200, max_canvas_h=500, gain_comp=False)
        top_gray = cv2.cvtColor(pano_b[20:65, 290:530], cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.assertLess(float(np.abs(np.diff(top_gray, axis=0)).max()), 5.0)
        side_gray = cv2.cvtColor(pano_b[90:310, 500:590], cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.assertLess(float(np.abs(np.diff(side_gray, axis=1)).max()), 5.0)

        # 2) _find_ocean_reef_centers 与 refine_tiles_affine_6dof：高海洋占比（~96%）小礁石被纳入，纯海 0 采样。
        sea = np.full((220, 320, 3), _hsv_bgr(100, 210, 140), dtype=np.uint8)
        val_u = np.ones((220, 320), dtype=bool)
        self.assertEqual(_find_ocean_reef_centers(_ocean_mask_bgr(sea), val_u, 10, 10, 310, 210, 22), [])
        sea_r = sea.copy()
        cv2.rectangle(sea_r, (140, 95), (164, 117), (95, 165, 215), -1)
        reefs = _find_ocean_reef_centers(_ocean_mask_bgr(sea_r), val_u, 10, 10, 310, 210, 22)
        self.assertEqual(len(reefs), 1)
        self.assertLess(abs(reefs[0][0] - 152), 4)
        m_id = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        _, st_pure = refine_tiles_affine_6dof([sea, sea.copy()], {0: m_id, 1: m_id}, [(0, 1, m_id, 0.9)], root=0)
        self.assertEqual(st_pure["corrs"], 0)

        # 3) 青色屋顶建筑（H=88, S=135）经 non_bldg 保护不得被标为 TERRAIN_RIVER_NARROW。
        canvas = np.full((180, 240, 3), (235, 236, 234), dtype=np.uint8)
        cv2.rectangle(canvas, (90, 60), (132, 108), _hsv_bgr(88, 138, 195), -1)
        b_cyan = BuildingObject("bldg_0001", 111.0, 84.0, (90, 60, 42, 48), 2016.0, "colored_roof")
        g_c = build_weighted_grid_from_panorama(canvas, buildings=[b_cyan], resolution_px=6)
        self.assertEqual(int(np.count_nonzero(g_c.terrain_code == TERRAIN_RIVER_NARROW)), 0)


if __name__ == "__main__":
    unittest.main()
