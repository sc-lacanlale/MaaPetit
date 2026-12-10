"""离线回归测试：球面 3-DOF 刚性拼接、自适应零硬编码玩家定位、离屏箭头追踪、同岛合并与物体过滤。"""
from __future__ import annotations

from contextlib import contextmanager
import math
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

from action.island_map import _build_rigid_valid_mask, _probe_pano_pose, run_safe_auto_calibration
from action.woodcutting import WoodcuttingConfig, run_auto_woodcutting
from navigation._panorama_reg import estimate_tile_rigid_transform
from navigation.island_cache import IslandCacheStore, load_player_name, save_player_name
from navigation.map_objects import ClassicalVoxelObjectDetector, MapObjectResult, TreeObject
from navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache
from navigation.map_rectify import match_existing_island_id
from navigation.player_locator import (
    clean_player_name_token,
    detect_map_player_poses,
    detect_offscreen_name_indicators,
    locate_player_adaptive,
)
from navigation.pose_fusion import (
    PlayerMapAnchor,
    compute_offscreen_follow_swipe,
    locate_player_on_pano_detailed,
    reprobe_player_on_map,
)
from navigation.weighted_grid import (
    TERRAIN_CLIFF_1,
    TERRAIN_CLIFF_HIGH,
    TERRAIN_FLAT,
    WeightedTraversableGrid,
    build_weighted_grid_from_panorama,
)


def _make_textured_world(w: int = 2100, h: int = 1100, seed: int = 136) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(85, 215, size=(h, w, 3), dtype=np.uint8)
    world = cv2.GaussianBlur(base, (5, 5), 1.0)
    for y in range(45, h - 45, 68):
        for x in range(45, w - 45, 84):
            # 限制 R<=190 生成冷/绿/棕地形纹理，避免随机三角形碰巧撞上自发光亮橙玩家三角 (V>=208)。
            col = (int(rng.integers(40, 220)), int(rng.integers(45, 220)), int(rng.integers(30, 190)))
            if ((x // 84) + (y // 68)) % 3 == 0:
                cv2.rectangle(world, (x, y), (x + 28, y + 22), col, -1)
            elif ((x // 84) + (y // 68)) % 3 == 1:
                cv2.circle(world, (x + 14, y + 12), 14, col, -1)
            else:
                pts = np.array([[x, y + 22], [x + 16, y], [x + 30, y + 20]], dtype=np.int32)
                cv2.fillConvexPoly(world, pts, col)
    return world


def _crop_rotated_tile(
    world: np.ndarray, cx: float, cy: float, angle_deg: float, tw: int = 1120, th: int = 398, vignette: bool = True,
) -> np.ndarray:
    """从大画布按给定中心与面内旋转角裁取瓦片（模拟球面星球绕轴横拖旋转 + 径向暗角）。"""
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    # tile -> world: p_w = R(angle) @ (p_t - c_t) + c_w
    r_tw = np.array([[c, -s], [s, c]], dtype=np.float64)
    c_t = np.array([tw * 0.5, th * 0.5], dtype=np.float64)
    c_w = np.array([cx, cy], dtype=np.float64)
    t_tw = c_w - r_tw @ c_t
    m_wt = np.hstack([r_tw.T, (-(r_tw.T @ t_tw))[:, None]])
    tile = cv2.warpAffine(world, m_wt, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    if vignette:
        yy, xx = np.ogrid[:th, :tw]
        rx = (xx - tw * 0.5) / (tw * 0.5)
        ry = (yy - th * 0.5) / (th * 0.5)
        gain = np.clip(1.0 - 0.68 * (rx * rx * 0.8 + ry * ry * 0.4), 0.22, 1.0).astype(np.float32)
        tile = np.clip(tile.astype(np.float32) * gain[:, :, None], 0, 255).astype(np.uint8)
    return tile


def _wrap_720(strip: np.ndarray) -> np.ndarray:
    fr = np.full((720, 1280, 3), (58, 62, 65), dtype=np.uint8)
    fr[72 : 72 + 398, 90 : 90 + 1120] = strip[:398, :1120]
    return fr


def _draw_name_badge(img: np.ndarray, x: int, y: int, w: int = 44, h: int = 18) -> tuple[int, int, int, int]:
    """绘制白字黑边浮动名字标签（模拟任意语种亮白笔画 + 深色描边，不含真实字体依赖）。"""
    cv2.rectangle(img, (x - 2, y - 2), (x + w + 2, y + h + 2), (45, 48, 52), -1)
    for sx in range(x + 4, x + w - 4, 8):
        cv2.line(img, (sx, y + 3), (sx, y + h - 4), (242, 245, 248), 2)
        cv2.line(img, (sx - 2, y + h // 2), (sx + 3, y + h // 2), (242, 245, 248), 1)
    return (x, y, w, h)


def _draw_edge_arrow(img: np.ndarray, side: str, x: int, y: int) -> None:
    """绘制与实机尺寸一致的深色描边白色离屏指向小三角（`◀/▶/▲/▼`）。"""
    if side == "east":
        cv2.rectangle(img, (x - 3, y - 3), (x + 7, y + 10), (42, 44, 48), -1)
        pts = np.array([[x, y], [x, y + 7], [x + 4, y + 3]], dtype=np.int32)
    elif side == "west":
        cv2.rectangle(img, (x - 3, y - 3), (x + 7, y + 10), (42, 44, 48), -1)
        pts = np.array([[x + 4, y], [x + 4, y + 7], [x, y + 3]], dtype=np.int32)
    elif side == "north":
        cv2.rectangle(img, (x - 3, max(0, y - 2)), (x + 10, y + 7), (42, 44, 48), -1)
        pts = np.array([[x, y + 3], [x + 6, y + 3], [x + 3, y]], dtype=np.int32)
    else:
        cv2.rectangle(img, (x - 3, y - 3), (x + 10, min(img.shape[0] - 1, y + 6)), (42, 44, 48), -1)
        pts = np.array([[x, y], [x + 6, y], [x + 3, y + 3]], dtype=np.int32)
    cv2.fillConvexPoly(img, pts, (245, 246, 248))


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


class RigidAndAdaptiveWoodcuttingTests(unittest.TestCase):
    def test_rigid_3dof_3x3_rotated_stitch_and_match_frame_transform(self) -> None:
        world = _make_textured_world(2200, 1100, seed=71)
        # 模拟球面星球绕轴横拖：每向东一列面内旋转 +5.5°（相对中心列 -5.5°, 0°, +5.5°）。
        grid_coords = [(0, 0), (0, 1), (0, 2), (1, 2), (1, 1), (1, 0), (2, 0), (2, 1), (2, 2)]
        signs = [(1, 0), (1, 0), (0, 1), (-1, 0), (-1, 0), (0, 1), (1, 0), (1, 0)]
        frames = [
            _wrap_720(_crop_rotated_tile(world, 760.0 + c * 310.0, 360.0 + r * 155.0, (c - 1) * 5.5, vignette=True))
            for r, c in grid_coords
        ]
        # 单边估计算法必须准确恢复约 5.5° 旋转与水平步长。
        ok_e, mat_e, _, _, ang_e, conf_e, reason_e = estimate_tile_rigid_transform(
            frames[0][72:470, 90:1210], frames[1][72:470, 90:1210], expected_sign=(1, 0), return_reason=True,
        )
        self.assertTrue(ok_e, reason_e)
        self.assertAlmostEqual(abs(ang_e), 5.5, delta=0.8)
        self.assertGreaterEqual(conf_e, 0.55)
        self.assertAlmostEqual(math.hypot(mat_e[0, 0], mat_e[1, 0]), 1.0, delta=1e-4)

        cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=0.5)
        pano, meta = cache.stitch_tiles(frames, expected_signs=signs, grid_coords=grid_coords, rigid_mode=True)
        self.assertEqual(meta["stitch_mode"], "rigid_3dof")
        self.assertEqual(meta["tile_count"], 9)
        self.assertEqual(meta["rejected_count"], 0)
        self.assertEqual(len(meta["tile_transforms"]), 9)
        self.assertFalse(cache.is_collapsed(meta))
        # 中心瓦片 tile_04 (1,1) 应被选为 angle=0° 锚点，避免全岛歪斜。
        m_mid = np.asarray(meta["tile_transforms"]["4"], dtype=np.float64)
        self.assertAlmostEqual(math.degrees(math.atan2(m_mid[1, 0], m_mid[0, 0])), 0.0, delta=0.2)

        # 用旋转 +5.5° 的东侧查询帧 + 在屏大橙三角验证 match_frame_transform 与全景 yaw 投影。
        q_fr = frames[2].copy()
        pts = np.array([[640, 240], [622, 260], [658, 260]], dtype=np.int32)  # 帧内朝北 0°
        cv2.fillConvexPoly(q_fr, pts, (118, 175, 255))
        ok_m, m_q, conf_q = cache.match_frame_transform(q_fr, min_conf=0.45)
        self.assertTrue(ok_m)
        self.assertGreaterEqual(conf_q, 0.50)
        q_ang = math.degrees(math.atan2(m_q[1, 0], m_q[0, 0]))
        self.assertAlmostEqual(q_ang, 5.5, delta=1.5)
        det = locate_player_on_pano_detailed(cache, q_fr, np.eye(3), min_conf=0.45)
        self.assertIsNotNone(det)
        assert det is not None and det.pano_xy is not None
        self.assertTrue(det.yaw_known)
        # 帧内 0° 经 +5.5° 顺时针旋转到全景坐标系后约为 5.5°。
        err_yaw = abs(((det.yaw_deg - 5.5 + 180.0) % 360.0) - 180.0)
        self.assertLessEqual(err_yaw, 4.0)
        self.assertGreater(pano.shape[1], meta["tile_w"] + 200)

    def test_adaptive_locator_multilingual_micro_orange_name_only_and_profile(self) -> None:
        # 覆盖中文、英文+数字、日文混合任意昵称，零硬编码。
        for nickname in ("星旅者", "Nova42", "アリス7"):
            fr = np.full((720, 1280, 3), (235, 232, 228), dtype=np.uint8)
            box = _draw_name_badge(fr, 610, 220, 48, 20)
            # 在名字下方画 3D 小人前景块 (dy≈+34) 与 4x4 微型亮橙点 (area=16, HSV≈(14,120,224), dy≈+44)。
            cv2.rectangle(fr, (620, 252), (648, 286), (110, 125, 165), -1)
            dot_bgr = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[14, 130, 226]]]), cv2.COLOR_HSV2BGR)[0, 0])
            cv2.rectangle(fr, (632, 276), (636, 279), dot_bgr, -1)

            def _ocr(*, roi=None, frame=None, _nm=nickname, _box=box):
                del roi, frame
                return [
                    SimpleNamespace(text="区域负荷显示", box=(100, 80, 90, 22), score=0.99),
                    SimpleNamespace(text="微风星", box=(120, 24, 60, 24), score=0.98),
                    SimpleNamespace(text=_nm, box=_box, score=0.92),
                ]

            res = locate_player_adaptive(fr, ocr_fn=_ocr, self_name=None, planet_name="微风星")
            self.assertTrue(res.found, nickname)
            self.assertEqual(res.source, "micro_orange")
            self.assertEqual(res.discovered_name, nickname)
            assert res.foot_xy is not None
            self.assertAlmostEqual(res.foot_xy[0], 634.0, delta=3.0)
            self.assertAlmostEqual(res.foot_xy[1], 277.5, delta=3.0)
            self.assertIsNotNone(res.yaw_deg)

        # 橙点完全被遮挡：仅名字 + 下方小人仍返回 name_only 有效位置，且支持 1 字编辑距离容错。
        fr_occ = np.full((720, 1280, 3), (235, 232, 228), dtype=np.uint8)
        b_occ = _draw_name_badge(fr_occ, 520, 240, 48, 20)
        cv2.rectangle(fr_occ, (530, 268), (558, 304), (95, 110, 145), -1)
        ocr_typo = lambda **kw: [SimpleNamespace(text="星旅着", box=b_occ, score=0.88)]
        r_occ = locate_player_adaptive(fr_occ, ocr_fn=ocr_typo, self_name="星旅者", planet_name="微风星")
        self.assertTrue(r_occ.found)
        self.assertEqual(r_occ.source, "name_only")
        self.assertIsNone(r_occ.yaw_deg)
        assert r_occ.foot_xy is not None
        self.assertAlmostEqual(r_occ.foot_xy[0], 544.0, delta=2.0)
        self.assertGreater(r_occ.foot_xy[1], 270.0)

        # 停用词与跨岛 player_profile.json 持久化。
        self.assertEqual(clean_player_name_token("取消追踪"), "")
        self.assertEqual(clean_player_name_token("UID12345"), "")
        self.assertEqual(clean_player_name_token("星海星", planet_name="星海星"), "")
        with tempfile.TemporaryDirectory() as td:
            islands_root = Path(td) / "islands"
            self.assertEqual(save_player_name("1234", islands_root), "")
            self.assertEqual(save_player_name("Nova_42", islands_root), "Nova42")
            self.assertEqual(load_player_name(islands_root), "Nova42")
            # 噪声不得覆盖既有合法昵称。
            self.assertEqual(save_player_name("1", islands_root), "")
            self.assertEqual(load_player_name(islands_root), "Nova42")

    def test_four_direction_offscreen_arrows_swipe_signs_and_closed_loop_follow(self) -> None:
        # 1) 四向离屏小箭头方向向量校验（含纯视觉无 OCR 与 OCR 联合）。
        cases = [
            ("east",  (1008, 170), (1060, 175), (1.0, 0.0)),
            ("west",  (28,   170), (16,   175), (-1.0, 0.0)),
            ("north", (520,   16), (539,    1), (0.0, -1.0)),
            ("south", (520,  362), (539,  390), (0.0, 1.0)),
        ]
        for side, (nx, ny), (ax, ay), exp_dir in cases:
            tile = np.full((398, 1120, 3), (205, 212, 218), dtype=np.uint8)
            nb = _draw_name_badge(tile, nx, ny, 44, 18)
            _draw_edge_arrow(tile, side, ax, ay)
            vis_hits = detect_offscreen_name_indicators(tile, ocr_fn=None, apply_ui_mask=False)
            self.assertTrue(vis_hits, f"visual miss for {side}")
            self.assertEqual(vis_hits[0].dir_xy, exp_dir, f"wrong visual dir for {side}")
            ocr_hits = detect_offscreen_name_indicators(
                tile, ocr_fn=lambda **k: [SimpleNamespace(text="PlayerK", box=nb, score=0.91)], apply_ui_mask=False,
            )
            self.assertTrue(ocr_hits and ocr_hits[0].from_ocr and ocr_hits[0].name == "PlayerK")
            self.assertEqual(ocr_hits[0].dir_xy, exp_dir)

        # 2) 反向拖拽手指符号：玩家在东 -> 手指向左滑 (810->470)；玩家在北 -> 手指向下滑 (210->370)。
        self.assertEqual(compute_offscreen_follow_swipe((1.0, 0.0)), (810, 290, 470, 290))
        self.assertEqual(compute_offscreen_follow_swipe((-1.0, 0.0)), (470, 290, 810, 290))
        self.assertEqual(compute_offscreen_follow_swipe((0.0, -1.0)), (640, 210, 640, 370))
        self.assertEqual(compute_offscreen_follow_swipe((0.0, 1.0)), (640, 370, 640, 210))
        diag = compute_offscreen_follow_swipe((0.707, -0.707))
        self.assertLess(diag[2], diag[0])
        self.assertGreater(diag[3], diag[1])

        # 3) reprobe_player_on_map 沿 2 步离屏箭头（东 -> 北）顺滑找到在屏玩家并回报 discovered_name。
        world = _make_textured_world(1600, 720, seed=41)
        cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=1.0)
        cache._set_pano_images(world)
        cache.meta = {"west_x": 10.0, "east_x": 1590.0, "tile_w": 1120, "tile_h": 398, "canvas_w": 1600, "canvas_h": 720, "scale": 1.0}

        f0 = _wrap_720(world[260:658, 60:1180].copy())
        _draw_name_badge(f0, 1100, 240, 44, 18)
        _draw_edge_arrow(f0, "east", 1152, 245)

        f1 = _wrap_720(world[260:658, 380:1500].copy())
        _draw_name_badge(f1, 610, 88, 44, 18)
        _draw_edge_arrow(f1, "north", 629, 73)

        f2 = _wrap_720(world[100:498, 380:1500].copy())
        b2 = _draw_name_badge(f2, 620, 200, 48, 20)
        pts = np.array([[644, 242], [628, 260], [660, 260]], dtype=np.int32)
        cv2.fillConvexPoly(f2, pts, (118, 175, 255))

        seq = [f0, f1, f2]
        cap_i = [0]
        swipes: list[tuple[int, int, int, int]] = []
        rt = SimpleNamespace(
            stopped=False,
            click=lambda *a, **k: None,
            capture=lambda: seq[min(cap_i[0], len(seq) - 1)].copy(),
            swipe=lambda x1, y1, x2, y2, **k: (swipes.append((x1, y1, x2, y2)), cap_i.__setitem__(0, cap_i[0] + 1)),
            ocr=lambda roi=None, frame=None: (
                [SimpleNamespace(text="SkyWalker", box=b2, score=0.95)] if cap_i[0] >= 2 else []
            ),
        )
        anc = reprobe_player_on_map(rt, cache, np.eye(3), zoom_mode="keep", map_session=_DummySession(f0))
        self.assertIsNotNone(anc)
        assert anc is not None
        self.assertEqual(swipes, [(810, 290, 470, 290), (640, 210, 640, 370)])
        self.assertFalse(anc.used_spiral)
        self.assertEqual(anc.discovered_name, "SkyWalker")

        # 4) 防乒乓：连续反转东->西->东应立即中止箭头追踪并回退而非死循环 8 步。
        f_w = _wrap_720(world[260:658, 380:1500].copy())
        _draw_name_badge(f_w, 120, 240, 44, 18)
        _draw_edge_arrow(f_w, "west", 108, 245)
        pp_swipes: list[tuple[int, int, int, int]] = []
        pp_rt = SimpleNamespace(
            stopped=False, click=lambda *a, **k: None,
            capture=lambda: f_w.copy(),
            swipe=lambda x1, y1, x2, y2, **k: pp_swipes.append((x1, y1, x2, y2)),
            ocr=lambda **k: [],
        )
        anc_pp = reprobe_player_on_map(pp_rt, cache, np.eye(3), grid_rows=1, grid_cols=1, zoom_mode="keep", map_session=_DummySession(f0))
        self.assertIsNone(anc_pp)
        # 仅前滑 1 步东 (+1,0)，见反向西 (-1,0) 立即中止并回退 1 步，绝不刷满 8 步。
        self.assertEqual(len(pp_swipes), 2)

    def test_large_campfire_and_dim_brown_post_rejected_as_player_arrow(self) -> None:
        img = np.full((420, 640, 3), (225, 225, 225), dtype=np.uint8)
        # 1) 高亮橙篝火用**圆形**：真实篝火是圆的，填充率 π/4≈0.785 > fill 上限 0.62。
        #    不能用三角形代替——那和玩家箭头形状一致，只能靠面积区分，
        #    而玩家箭头在最大缩放下本来就到 ~1600 px²，两者面积区间重叠。
        cv2.circle(img, (160, 141), 32, (118, 175, 255), -1)
        # 2) 中等面积暗暖棕屋柱 (HSV=(17, 183, 188) 但 V < 208)。
        dim_bgr = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[17, 183, 188]]]), cv2.COLOR_HSV2BGR)[0, 0])
        dim_pts = np.array([[420, 140], [398, 166], [442, 166]], dtype=np.int32)
        cv2.fillConvexPoly(img, dim_pts, dim_bgr)
        self.assertEqual(detect_map_player_poses(img, apply_ui_mask=False), [])

    def test_max_zoom_arrow_detected_above_old_area_cap(self) -> None:
        # 放大到最大时玩家箭头约 64x48、面积 ~1617 px²，旧上限 600 会直接漏掉。
        img = np.full((720, 1280, 3), (150, 200, 150), dtype=np.uint8)
        cx, cy, bw, bh = 640, 360, 64, 48
        pts = np.array(
            [[cx, cy - bh // 2], [cx - bw // 2, cy + bh // 2], [cx + bw // 2, cy + bh // 2]], np.int32
        )
        cv2.fillConvexPoly(img, pts, (118, 175, 255))
        poses = detect_map_player_poses(img, apply_ui_mask=False)
        self.assertTrue(poses, "最大缩放下的玩家箭头必须能检出")
        self.assertGreater(poses[0].area, 600.0)
        self.assertAlmostEqual(poses[0].arrow_xy[0], 640.0, delta=4.0)

    def test_friend_island_multi_player_displacement_disambiguation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = IslandCacheStore(Path(td) / "islands")
            iid = "friend_aa11bb22"
            pano = _make_textured_world(1280, 520, seed=19)
            grid = WeightedTraversableGrid(np.ones((40, 60), np.float32), np.zeros((40, 60), np.uint8), np.full((40, 60), TERRAIN_FLAT, np.uint8), resolution_px=6)
            store.save_pano(iid, pano)
            store.save_meta(iid, {"island_id": iid, "planet_name": "友邻星", "tile_count": 4, "raw_tile_count": 4, "tile_w": 1120, "tile_h": 398, "canvas_w": 1280, "canvas_h": 520, "scale": 1.0, "H_rect": np.eye(3).tolist()})
            store.save_grid(iid, grid)
            store.save_objects(iid, MapObjectResult(trees=[]))

            fr = _wrap_720(pano[:398, :1120])
            held_keys: list[tuple[str, int]] = []
            checks = [0]
            rt = SimpleNamespace(
                controller=SimpleNamespace(), stopped=False, game_keys=None, logs=[],
                capture=lambda: fr, sleep=lambda _s: None, click=lambda *a, **k: None,
                ocr=lambda **k: [], find_text=lambda *a, **k: None,
            )
            rt.log = lambda m, **k: rt.logs.append(str(m))
            ad = SimpleNamespace(
                controller=SimpleNamespace(), bindings={},
                check=lambda: checks.__setitem__(0, checks[0] + 1),
                release=lambda: None,
                _down=lambda b: held_keys.append(("down", int(b.code))),
                _up=lambda b: held_keys.append(("up", int(b.code))),
            )
            tv = SimpleNamespace(tool_tab_ready=False, specs={}, is_tool_visible=lambda *a, **k: True)
            fv = SimpleNamespace(inspect=lambda _f: SimpleNamespace(should_eat=False))
            pk = SimpleNamespace(detect=lambda *a, **k: None)

            # 第 1 帧两人同屏（HostA 与 GuestB，无 self_name -> ambiguous=True）；短走 W 0.55s 后仅 GuestB 位移 18px。
            anc_1 = PlayerMapAnchor(100.0, 120.0, 0.0, 0.9, ambiguous=True, discovered_name="HostA", candidates_pano=(("HostA", 100.0, 120.0), ("GuestB", 240.0, 160.0)))
            anc_2 = PlayerMapAnchor(240.0, 142.0, 0.0, 0.9, ambiguous=True, discovered_name="GuestB", candidates_pano=(("HostA", 100.5, 120.2), ("GuestB", 240.0, 142.0)))
            seq = iter([anc_1, anc_2])
            with (
                patch("action.woodcutting.match_existing_island_id", return_value=iid),
                patch("action.woodcutting._zoom_out_to_min", side_effect=lambda _r, f, _s: f),
                patch("action.woodcutting.locate_player_on_pano_detailed", return_value=None),
                patch("action.woodcutting.reprobe_player_on_map", side_effect=lambda *a, **k: next(seq)),
            ):
                res = run_auto_woodcutting(
                    rt, WoodcuttingConfig(mode="all_chop"), cache_root=store.root, adapter=ad,
                    tool_vision=tv, food_vision=fv, pickup_detector=pk, dialogue_detector=None,
                    map_session=_DummySession(fr), odometry=None, relative_camera_fn=lambda *a: None,
                )
            self.assertTrue(res.succeeded)
            self.assertEqual(store.load_calibration(iid)["self_player_name"], "GuestB")
            self.assertEqual(load_player_name(store.root), "GuestB")
            self.assertTrue(any(act == "down" for act, _ in held_keys))
            self.assertGreaterEqual(checks[0], 1)

    def test_island_dedup_highpass_vignette_and_unique_same_name_merge(self) -> None:
        world = _make_textured_world(1900, 900, seed=55)
        with tempfile.TemporaryDirectory() as td:
            store = IslandCacheStore(td)
            iid = "星海星_old00001"
            store.save_pano(iid, world)
            # 故意把 center_thumb 设为最西端旧帧（与新查询的东侧帧毫无重叠）。
            west_tile = _crop_rotated_tile(world, 580.0, 420.0, 0.0, vignette=True)
            store.save_center_thumb(iid, west_tile)
            store.save_meta(iid, {"planet_name": "星海星", "tile_w": 1120, "tile_h": 398, "center_dhash": "0000000000000000"})

            # 玩家在东侧开图且带强径向暗角与 +5° 球面旋转 -> 必须通过高通滑窗命中同一岛目录！
            east_query = _crop_rotated_tile(world, 1260.0, 460.0, 5.0, vignette=True)
            self.assertEqual(match_existing_island_id(td, "星海星", east_query), iid)

            # 唯一同名残图目录：当高通 NCC 落在 [0.42, 0.58) 区间时自动复用该目录覆盖升级。
            with patch("navigation.map_rectify._compute_thumb_ncc", return_value=0.20), patch(
                "navigation.map_rectify._compute_pano_template_ncc", return_value=0.47,
            ):
                self.assertEqual(match_existing_island_id(td, "星海星", east_query), iid)
                # 通用名 "home" 不享受唯一同名降阈合并。
                self.assertIsNone(match_existing_island_id(td, "home", east_query))

            # 完全无关的另一座岛仍返回 None。
            unrelated = _make_textured_world(1120, 398, seed=999)
            self.assertIsNone(match_existing_island_id(td, "另一座星", unrelated))

    def test_object_detector_filters_bridge_sand_deep_pond_and_cold_shadow(self) -> None:
        # 冬季雪地背景 (HSV ≈ 108, 16, 240)。
        pano = np.full((380, 760, 3), (242, 234, 226), dtype=np.uint8)
        def _bgr(h, s, v):
            return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])

        # 1) 棕色木桥 (46x10, AR=4.60, HSV=(17, 155, 130)) -> 绝不封死木桥！
        cv2.rectangle(pano, (40, 120), (86, 130), _bgr(17, 155, 130), -1)
        # 2) 高亮阳光沙滩 (44x30, HSV=(19, 79, 235), L≈217) -> 过滤！
        cv2.rectangle(pano, (140, 110), (184, 140), _bgr(19, 79, 235), -1)
        # 3) 崖内深蓝水坑 (35x32, HSV=(109, 149, 185), LAB_b≈88) -> 纳入 water_mask 过滤！
        cv2.rectangle(pano, (240, 110), (275, 142), _bgr(109, 149, 185), -1)
        # 4) 冷蓝悬崖阴影 (39x29, AR=1.34, HSV=(108, 90, 200)) -> AR>=1.15 过滤！
        cv2.rectangle(pano, (340, 110), (379, 139), _bgr(108, 90, 200), -1)
        # 5) 真实河东青色屋 (42x58, HSV=(88, 106, 197)) -> 必须保留！
        cv2.rectangle(pano, (460, 95), (502, 153), _bgr(88, 106, 197), -1)
        # 6) 真实广场棕青屋 (44x64, AR=0.69 < 1.15, HSV=(105, 100, 205)) -> 必须保留！
        cv2.rectangle(pano, (580, 95), (624, 159), _bgr(105, 100, 205), -1)

        res = ClassicalVoxelObjectDetector().detect(pano, meta={"canopy_px": 22.0})
        xs = sorted(round(b.x, 1) for b in res.buildings)
        self.assertEqual(len(res.buildings), 2, f"unexpected buildings: {[(b.bbox, b.kind) for b in res.buildings]}")
        self.assertGreater(xs[0], 455.0)
        self.assertGreater(xs[1], 575.0)

    def test_auto_calibration_offscreen_reprobe_and_yaw_known_guard(self) -> None:
        # 1) runtime 具备 swipe 时，_probe_pano_pose 委托 reprobe_player_on_map 追踪离屏玩家并透传 planet_name。
        cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=1.0)
        seen_kw: list[dict] = []
        rt_sw = SimpleNamespace(stopped=False, swipe=lambda *a, **k: True, capture=lambda: np.zeros((720, 1280, 3), np.uint8), sleep=lambda _s: None)

        def _fake_reprobe(_rt, _pc, _h, **kw):
            seen_kw.append(dict(kw))
            return PlayerMapAnchor(145.0, 90.0, 240.0, 0.88, swipes_used=2, yaw_known=True)

        with patch("action.island_map.reprobe_player_on_map", side_effect=_fake_reprobe):
            probed = _probe_pano_pose(_DummySession(None), rt_sw, cache, np.eye(3), "Nova42", planet_name="星海星", predicted_xy=(90.0, 90.0))
        self.assertEqual(probed, ((145.0, 90.0), 240.0, True))
        self.assertEqual(seen_kw[0]["planet_name"], "星海星")
        self.assertEqual(seen_kw[0]["predicted_xy"], (90.0, 90.0))

        # 2) start_yaw_known=False 跳过首段盲目转镜；mid=240°(known) + end=0°(yaw_known=False) 绝不算出假 1.00 deg/px。
        grid = WeightedTraversableGrid(np.ones((40, 40), np.float32), np.zeros((40, 40), np.uint8), np.full((40, 40), TERRAIN_FLAT, np.uint8), resolution_px=6)
        rng = np.random.default_rng(138)
        frames = [rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8) for _ in range(16)]
        idx = [0]
        def _cap():
            fr = frames[idx[0] % len(frames)]
            idx[0] += 1
            return fr

        rt_cal = SimpleNamespace(stopped=False, swipe=lambda *a, **k: True, capture=_cap, sleep=lambda _s: None)
        turns: list[int] = []
        moves: list[tuple[float, float]] = []
        drv = SimpleNamespace(
            turn=lambda dx, dy=0: turns.append(int(dx)),
            move=lambda f, s: moves.append((f, s)),
            release_all=lambda: None,
        )
        seq = iter([
            PlayerMapAnchor(120.0, 90.0, 240.0, 0.9, yaw_known=True),
            PlayerMapAnchor(132.0, 92.0, 0.0, 0.8, yaw_known=False, source="name_only"),
        ])
        with patch("action.island_map.reprobe_player_on_map", side_effect=lambda *a, **k: next(seq)):
            cal = run_safe_auto_calibration(
                rt_cal, cache, grid, ((90.0, 90.0), 0.0, False), np.eye(3),
                map_session=_DummySession(frames[0]), motion_driver=drv,
                planet_name="星海星", walk_sec=1.0, turn_mouse_dx=120, turn_walk_sec=0.40,
            )
        self.assertTrue(cal["calibrated"])
        self.assertAlmostEqual(cal["v_walk_px_s"], 30.0, delta=0.5)
        # 仅第二段执行 turn(+120)，首段因 start_yaw_known=False 跳过 align_dx；且 deg_per_mouse_px 保持默认 0.046！
        self.assertEqual(turns, [120])
        self.assertAlmostEqual(cal["deg_per_mouse_px"], 0.046, delta=1e-5)

        # 3) mid_pose yaw_known=False 时直接跳过第二段转镜，仍成功标定 v_walk_px_s。
        turns2: list[int] = []
        drv2 = SimpleNamespace(turn=lambda dx, dy=0: turns2.append(int(dx)), move=lambda *a: None, release_all=lambda: None)
        with patch("action.island_map.reprobe_player_on_map", return_value=PlayerMapAnchor(118.0, 90.0, 0.0, 0.85, yaw_known=False)):
            cal2 = run_safe_auto_calibration(
                rt_cal, cache, grid, ((90.0, 90.0), 0.0, False), np.eye(3),
                map_session=_DummySession(frames[0]), motion_driver=drv2,
                walk_sec=1.0, turn_mouse_dx=120, turn_walk_sec=0.40,
            )
        self.assertTrue(cal2["calibrated"])
        self.assertAlmostEqual(cal2["v_walk_px_s"], 28.0, delta=0.5)
        self.assertEqual(turns2, [])
        self.assertAlmostEqual(cal2["deg_per_mouse_px"], 0.046, delta=1e-5)

    def test_full_frame_visual_offscreen_south_and_north_inset_arrows(self) -> None:
        # 1280x720 全画幅下，南侧 ▼ 停在友邻栏上方内缩安全边 y=468、北侧 ▲ 停在 y=84，纯视觉无 OCR 必检出。
        fr_s = np.full((720, 1280, 3), (205, 212, 218), dtype=np.uint8)
        _draw_name_badge(fr_s, 660, 440, 44, 18)
        _draw_edge_arrow(fr_s, "south", 679, 468)
        hits_s = detect_offscreen_name_indicators(fr_s, ocr_fn=None, apply_ui_mask=True)
        self.assertTrue(any(h.dir_xy == (0.0, 1.0) for h in hits_s), f"missed inset south arrow: {hits_s}")

        fr_n = np.full((720, 1280, 3), (205, 212, 218), dtype=np.uint8)
        _draw_edge_arrow(fr_n, "north", 679, 84)
        _draw_name_badge(fr_n, 660, 100, 44, 18)
        hits_n = detect_offscreen_name_indicators(fr_n, ocr_fn=None, apply_ui_mask=True)
        self.assertTrue(any(h.dir_xy == (0.0, -1.0) for h in hits_n), f"missed inset north arrow: {hits_n}")

    def test_rigid_valid_mask_blocks_black_corners_and_edge_false_cliffs(self) -> None:
        # 旋转亮雪画布四周留纯黑 (0,0,0) 未覆盖楔形角。
        snow = np.full((240, 360, 3), (235, 230, 224), dtype=np.uint8)
        m_rot = cv2.getRotationMatrix2D((180.0, 120.0), 11.0, 1.0)
        pano = cv2.warpAffine(snow, m_rot, (360, 240), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        self.assertIsNone(_build_rigid_valid_mask(pano, {"stitch_mode": "translation"}))
        vm = _build_rigid_valid_mask(pano, {"stitch_mode": "rigid_3dof"})
        self.assertIsNotNone(vm)
        assert vm is not None
        grid = build_weighted_grid_from_panorama(pano, resolution_px=6, valid_mask=vm)
        # 四个纯黑角格全部不可走（cost=inf, jump=0），且无纯黑边引起的假悬崖。
        for gx, gy in ((0, 0), (grid.shape[1] - 1, 0), (0, grid.shape[0] - 1), (grid.shape[1] - 1, grid.shape[0] - 1)):
            self.assertFalse(grid.is_walkable(gx, gy), f"black corner ({gx},{gy}) should be unwalkable")
            self.assertEqual(int(grid.jump_mask[gy, gx]), 0)
        self.assertEqual(int(np.count_nonzero(grid.terrain_code == TERRAIN_CLIFF_HIGH)), 0)
        self.assertEqual(int(np.count_nonzero(grid.terrain_code == TERRAIN_CLIFF_1)), 0)


if __name__ == "__main__":
    unittest.main()
