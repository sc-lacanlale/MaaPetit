"""验证行走方向反向、VO 失配与转镜抵消、实体脚底锁位、查询有效掩膜及浅水起点恢复全链路修复。"""
from __future__ import annotations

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

from action.woodcutting import WoodcuttingConfig, run_auto_woodcutting
from navigation._panorama_rigid import match_frame_rigid_to_pano
from navigation._panorama_spherical import SphericalUnwarpSpec, unwarp_spherical_strip
from navigation.island_cache import IslandCacheStore
from navigation.map_objects import MapObjectResult, TreeObject
from navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache
from navigation.models import MotionState
from navigation.odometry import VisualOdometry2D
from navigation.player_locator import locate_player_adaptive
from navigation.pose_fusion import PlayerMapAnchor, PoseConfig, PoseEstimator2D
from navigation.tsp_planner import plan_tree_route
from navigation.weighted_grid import TERRAIN_FLAT, TERRAIN_WATER_DEEP, WeightedTraversableGrid


class _StubOdom:
    def __init__(self, motion: MotionState, *, method: str, conf: float, dtheta: float = 0.0) -> None:
        self._m = motion
        self.last_method = method
        self.last_confidence = conf
        self.last_dtheta_deg = dtheta
        self.last_sampled = True

    def step(self, frame, dt: float) -> MotionState:
        del frame, dt
        return self._m


class _DummySession:
    def __init__(self, frame: np.ndarray) -> None:
        self._fr = frame

    def open(self, _rt):
        fr = self._fr

        class _Ctx:
            def __enter__(self_c):
                return fr

            def __exit__(self_c, *a):
                return False

        return _Ctx()

    def is_visible(self, _fr, runtime=None) -> bool:
        del runtime
        return True


def _draw_badge(img: np.ndarray, x: int, y: int, bw: int = 44, bh: int = 18) -> tuple[int, int, int, int]:
    cv2.rectangle(img, (x, y), (x + bw, y + bh), (28, 30, 32), -1)
    for ox in range(x + 5, x + bw - 5, 7):
        cv2.line(img, (ox, y + 4), (ox, y + bh - 4), (248, 248, 248), 2)
    return (x, y, bw, bh)


class WoodcuttingHeadingAndPosFixesTests(unittest.TestCase):
    def test_apply_map_anchor_infers_heading_when_unknown_or_body_camera_diverged(self) -> None:
        cfg = PoseConfig(v_walk_px_s=24.0, deg_per_mouse_px=0.18, sigma_yaw_init=4.0)
        est = PoseEstimator2D(x=100.0, y=100.0, yaw_deg=0.0, config=cfg)
        est.apply_map_anchor(100.0, 100.0, 0.0, allow_online_cal=False, sigma_yaw_override=35.0, yaw_known=False)
        self.assertFalse(est.last_yaw_inferred)

        # 1) yaw_known=False + 带轻微顺转行走（_walk_dyaw_deg=+20°），实际位移向东南 (dx=+20, dy=+20 -> 135°)。
        est.predict_motion(0.60, move_forward=1.0, dx_mouse=20.0 / 0.18)
        snap = est.apply_map_anchor(120.0, 120.0, 0.0, allow_online_cal=False, sigma_yaw_override=35.0, yaw_known=False)
        self.assertTrue(est.last_yaw_inferred)
        # 末段航向 = 135° + 0.5 * 20° = 145°
        self.assertAlmostEqual(snap.yaw_deg, 145.0, delta=0.5)
        self.assertLessEqual(snap.sigma_yaw, 10.0)

        # 2) yaw_known=True 但橙三角 (10°) 与直线真实 W 位移 (180°，差 170°>=55°) 脱节 -> 改用反推航向且跳过在线标定。
        old_dpp = cfg.deg_per_mouse_px
        est.predict_motion(0.0, dx_mouse=100.0)
        est.predict_motion(1.0, move_forward=1.0)
        snap2 = est.apply_map_anchor(120.0, 148.0, 10.0, allow_online_cal=True, yaw_known=True)
        self.assertTrue(est.last_yaw_inferred)
        self.assertAlmostEqual(snap2.yaw_deg, 180.0, delta=0.5)
        self.assertAlmostEqual(snap2.sigma_yaw, 12.0, delta=0.1)
        self.assertAlmostEqual(cfg.deg_per_mouse_px, old_dpp, places=6)

        # 3) HIGH-1 回归场景 1：L 形折线向北直走后原地顺转 +75° 再走 1 拍 -> 严禁覆写真橙三角 86.0°。
        e_l = PoseEstimator2D(x=100.0, y=200.0, yaw_deg=0.0, config=cfg)
        e_l.apply_map_anchor(100.0, 200.0, 0.0, allow_online_cal=False, yaw_known=True)
        for _ in range(14):
            e_l.predict_motion(0.14, move_forward=1.0)
        e_l.predict_motion(0.0, dx_mouse=75.0 / 0.18)
        e_l.predict_motion(0.14, move_forward=1.0)
        s_l = e_l.apply_map_anchor(105.0, 150.0, 86.0, allow_online_cal=False, yaw_known=True)
        self.assertFalse(e_l.last_yaw_inferred)
        self.assertAlmostEqual(s_l.yaw_deg, 86.0, places=3)

        # 4) HIGH-1 回归场景 2：跨树 tree_interval（mark_tree_completed + 扫地转向 240°）-> 严禁覆写真橙三角 240.0°。
        e_t = PoseEstimator2D(x=100.0, y=200.0, yaw_deg=0.0, config=cfg)
        e_t.apply_map_anchor(100.0, 200.0, 0.0, allow_online_cal=False, yaw_known=True)
        e_t.predict_motion(1.0, move_forward=1.0)
        e_t.mark_tree_completed()
        e_t.predict_motion(0.0, dx_mouse=-35.0 / 0.18)
        e_t.predict_motion(0.0, dx_mouse=70.0 / 0.18)
        s_t = e_t.apply_map_anchor(101.0, 172.0, 240.0, allow_online_cal=False, yaw_known=True)
        self.assertFalse(e_t.last_yaw_inferred)
        self.assertAlmostEqual(s_t.yaw_deg, 240.0, places=3)

        # 5) HIGH-1 回归场景 3：面朝 0° 斜顶崖边滑移触发 vo_stalled（_had_stall=True）-> 严禁覆写真橙三角 0.0°。
        e_s = PoseEstimator2D(x=100.0, y=200.0, yaw_deg=0.0, config=cfg)
        e_s.apply_map_anchor(100.0, 200.0, 0.0, allow_online_cal=False, yaw_known=True)
        pdx_s, pdy_s, _ = e_s.predict_motion(0.8, move_forward=1.0)
        e_s.observe_visual_frame(
            np.zeros((16, 16, 3), np.uint8), 0.2,
            odometry=_StubOdom(MotionState(stalled=True, hard_stalled=True), method="orb", conf=0.92),
            pred_dx=pdx_s, pred_dy=pdy_s,
        )
        s_s = e_s.apply_map_anchor(119.0, 189.0, 0.0, allow_online_cal=False, yaw_known=True)
        self.assertFalse(e_s.last_yaw_inferred)
        self.assertAlmostEqual(s_s.yaw_deg, 0.0, places=3)

        # 5b) 崖边侧滑护栏：航向已标定（sigma_yaw < 18°）且 M 图无橙箭头时，若实际位移偏角 >28°（如撞崖西滑），严禁覆写相机航向！
        e_slide = PoseEstimator2D(x=100.0, y=200.0, yaw_deg=318.0, config=cfg)
        e_slide.apply_map_anchor(100.0, 200.0, 318.0, allow_online_cal=False, yaw_known=True)
        e_slide.predict_motion(2.0, move_forward=1.0)
        # 预测向西北 318° 走 48px，实际撞崖向西偏南 248° 滑移 34px：应保住 318.0° 相机航向！
        s_slide = e_slide.apply_map_anchor(68.5, 212.7, 318.0, allow_online_cal=True, yaw_known=False)
        self.assertFalse(e_slide.last_yaw_inferred)
        self.assertAlmostEqual(s_slide.yaw_deg, 318.0, delta=0.5)
        self.assertLessEqual(s_slide.sigma_yaw, 14.0)

        # 5c) max_vo_weight=0.0 纯运动学 + VO 仅判卡墙模式：正常行走不污染坐标/航向，卡墙立刻扣回虚假前进。
        e_k = PoseEstimator2D(x=100.0, y=100.0, yaw_deg=90.0, config=PoseConfig(v_walk_px_s=58.0, max_vo_weight=0.0))
        pdx_k, pdy_k, _ = e_k.predict_motion(0.2, move_forward=1.0)
        sx_before, sy_before, sig_before = e_k.x, e_k.y, e_k.sigma_xy
        sn_move = e_k.observe_visual_frame(
            np.zeros((16, 16, 3), np.uint8), 0.2,
            odometry=_StubOdom(MotionState(dx=0.0, dy=-3.0, stalled=False), method="orb", conf=0.90),
            pred_dx=pdx_k, pred_dy=pdy_k,
        )
        self.assertEqual(sn_move.source, "kinematics")
        self.assertAlmostEqual(sn_move.x, sx_before, places=4)
        self.assertAlmostEqual(sn_move.sigma_xy, sig_before, places=4)
        pdx_st, pdy_st, _ = e_k.predict_motion(0.2, move_forward=1.0)
        sn_st = e_k.observe_visual_frame(
            np.zeros((16, 16, 3), np.uint8), 0.2,
            odometry=_StubOdom(MotionState(dx=0.0, dy=-0.2, stalled=True, hard_stalled=False), method="orb", conf=0.90),
            pred_dx=pdx_st, pred_dy=pdy_st,
        )
        self.assertEqual(sn_st.source, "vo_stalled")
        self.assertAlmostEqual(sn_st.x, sx_before + 0.10 * pdx_st, delta=0.2)

        # 6) LOW-1：_prep_strip_scaled 经改变尺寸的 tile_preprocessor 后应安全置空 q_vm 不错位 resize。
        pc = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=0.5)
        pc.meta = {"unwarp": SphericalUnwarpSpec().to_dict()}
        fr_dummy = np.full((720, 1280, 3), 120, dtype=np.uint8)
        st_s, vm_s = pc._prep_strip_scaled(fr_dummy, tile_preprocessor=lambda s: s[:200, :400], return_mask=True)
        self.assertEqual(st_s.shape[:2], (100, 200))
        self.assertIsNone(vm_s)

    def test_observe_visual_frame_turn_mismatch_preserves_kinematics_and_odometry_no_false_stall(self) -> None:
        cfg = PoseConfig(v_walk_px_s=25.0, deg_per_mouse_px=0.2, max_vo_weight=0.85)
        est = PoseEstimator2D(x=100.0, y=100.0, yaw_deg=0.0, config=cfg)
        # 1) 3D 俯斜视角右转镜 (+10°)：phaseCorrelate 报横向光流 dx=+18px 且 vo_dyaw=0 -> 必须保留运动学而不拉偏坐标或倒扣航向！
        pdx, pdy, pdyaw = est.predict_motion(0.20, move_forward=1.0, dx_mouse=50.0)
        x_k, y_k, yaw_k = est.x, est.y, est.yaw_deg
        odom_phase = _StubOdom(MotionState(dx=18.0, dy=-2.0), method="phase", conf=0.92, dtheta=0.0)
        snap = est.observe_visual_frame(np.zeros((16, 16, 3), np.uint8), 0.20, odometry=odom_phase, pred_dx=pdx, pred_dy=pdy, pred_dyaw=pdyaw)
        self.assertEqual(snap.source, "kinematics_turn")
        self.assertAlmostEqual(snap.x, x_k, places=4)
        self.assertAlmostEqual(snap.y, y_k, places=4)
        self.assertAlmostEqual(snap.yaw_deg, yaw_k, places=4)

        # 2) ORB 同向转镜 (+8° vs vo_dyaw=+8°) 仍正常融合。
        est2 = PoseEstimator2D(x=100.0, y=100.0, yaw_deg=90.0, config=cfg)
        pdx2, pdy2, pdyaw2 = est2.predict_motion(0.20, move_forward=1.0, dx_mouse=40.0)
        odom_orb = _StubOdom(MotionState(dx=0.0, dy=-5.0), method="orb", conf=0.92, dtheta=-8.0)
        snap2 = est2.observe_visual_frame(np.zeros((16, 16, 3), np.uint8), 0.20, odometry=odom_orb, pred_dx=pdx2, pred_dy=pdy2, pred_dyaw=pdyaw2)
        self.assertEqual(snap2.source, "fused_orb")
        self.assertAlmostEqual(snap2.yaw_deg, 98.0, delta=0.2)

        # 3) VisualOdometry2D 连续纯白雪地低纹理失配严禁累加 hard_stalled！
        vo = VisualOdometry2D(min_dt=0.05, stall_ticks=3, hard_stall_ticks=5)
        blank = np.full((180, 320, 3), 238, dtype=np.uint8)
        for _ in range(12):
            st = vo.step(blank, 0.10)
            self.assertFalse(st.hard_stalled)
            self.assertFalse(st.stalled)
        self.assertEqual(vo._detector.ticks, 0)

    def test_woodcutting_heading_probe_direct_and_blocked_retry(self) -> None:
        for blocked_first in (False, True):
            with tempfile.TemporaryDirectory() as td:
                store = IslandCacheStore(Path(td) / "islands")
                iid = "probe_0001"
                pano = np.full((300, 360, 3), 185, dtype=np.uint8)
                g = WeightedTraversableGrid(
                    np.ones((50, 60), np.float32), np.zeros((50, 60), np.uint8),
                    np.full((50, 60), TERRAIN_FLAT, np.uint8), resolution_px=6, pano_w=360, pano_h=300,
                )
                store.save_pano(iid, pano)
                store.save_meta(iid, {"island_id": iid, "planet_name": "测试星", "tile_count": 4, "raw_tile_count": 4, "tile_w": 360, "tile_h": 300, "canvas_w": 360, "canvas_h": 300, "scale": 1.0, "H_rect": np.eye(3).tolist()})
                store.save_grid(iid, g)
                store.save_objects(iid, MapObjectResult(trees=[TreeObject("t1", 260, 150, 260, 150, "plain", False, 0.9, 0.1, (250, 140, 20, 20))]))
                fr = np.full((720, 1280, 3), 180, dtype=np.uint8)
                logs: list[str] = []
                cam_calls: list[tuple[int, int]] = []
                rt = SimpleNamespace(
                    stopped=False, controller=object(),
                    capture=lambda: fr, sleep=lambda _s: None, log=lambda m, **k: logs.append(str(m)),
                    ocr=lambda **k: [], swipe=lambda *a, **k: None, click=lambda *a, **k: None,
                )
                ad = SimpleNamespace(
                    check=lambda: None, press_key=lambda *a, **k: None,
                    key_down=lambda *a, **k: None, key_up=lambda *a, **k: None,
                )
                probes = (
                    [
                        PlayerMapAnchor(120.0, 150.0, 0.0, 0.9, yaw_known=False),
                        PlayerMapAnchor(122.0, 150.0, 0.0, 0.9, yaw_known=False),  # 第 1 次顶墙位移仅 2px
                        PlayerMapAnchor(122.0, 178.0, 0.0, 0.9, yaw_known=False),  # 顺转 90° 后向南移 28px -> 180°
                    ]
                    if blocked_first else
                    [
                        PlayerMapAnchor(120.0, 150.0, 0.0, 0.9, yaw_known=False),
                        PlayerMapAnchor(144.0, 174.0, 0.0, 0.9, yaw_known=False),  # 直走东南 34px -> 135°
                    ]
                )
                idx = [0]

                def _fake_reprobe(*_a, **_k):
                    a = probes[min(idx[0], len(probes) - 1)]
                    idx[0] += 1
                    return a

                def _fake_cam(_c, dx, dy):
                    cam_calls.append((int(dx), int(dy)))

                with (
                    patch("action.woodcutting.match_existing_island_id", return_value=iid),
                    patch("action.woodcutting._zoom_out_to_min", side_effect=lambda _r, f, _s: f),
                    patch("action.woodcutting.locate_player_on_pano_detailed", return_value=None),
                    patch("action.woodcutting.reprobe_player_on_map", side_effect=_fake_reprobe),
                    patch("action.woodcutting._WoodcuttingRunner._navigate_segment", return_value="stopped"),
                ):
                    run_auto_woodcutting(
                        rt, WoodcuttingConfig(), cache_root=store.root, adapter=ad,
                        tool_vision=SimpleNamespace(tool_tab_ready=False, specs={}, is_tool_visible=lambda *a: True),
                        food_vision=SimpleNamespace(inspect=lambda _f: SimpleNamespace(should_eat=False)),
                        pickup_detector=SimpleNamespace(detect=lambda *a: None),
                        dialogue_detector=None, map_session=_DummySession(fr), odometry=None, relative_camera_fn=_fake_cam,
                    )
                horiz_turns = [dx for dx, dy in cam_calls if dx != 0 and dy == 0]
                if not blocked_first:
                    self.assertEqual(idx[0], 2)
                    self.assertEqual(horiz_turns, [])
                    self.assertTrue(any("135.0°" in m for m in logs), logs)
                else:
                    self.assertEqual(idx[0], 3)
                    self.assertGreater(sum(horiz_turns), 400)  # +90° / 0.18 ≈ 500px
                    self.assertTrue(any("180.0°" in m for m in logs), logs)

        # LOW-1：0.55s 睡眠期间用户触发 stopped -> 立即释放 W 并提前退出，绝不继续开 M 图调用 _reprobe。
        with tempfile.TemporaryDirectory() as td:
            store = IslandCacheStore(Path(td) / "islands")
            iid = "probe_stop"
            pano = np.full((300, 360, 3), 185, dtype=np.uint8)
            g = WeightedTraversableGrid(
                np.ones((50, 60), np.float32), np.zeros((50, 60), np.uint8),
                np.full((50, 60), TERRAIN_FLAT, np.uint8), resolution_px=6, pano_w=360, pano_h=300,
            )
            store.save_pano(iid, pano)
            store.save_meta(iid, {"island_id": iid, "planet_name": "测试星", "tile_count": 4, "raw_tile_count": 4, "tile_w": 360, "tile_h": 300, "canvas_w": 360, "canvas_h": 300, "scale": 1.0, "H_rect": np.eye(3).tolist()})
            store.save_grid(iid, g)
            store.save_objects(iid, MapObjectResult(trees=[TreeObject("t1", 260, 150, 260, 150, "plain", False, 0.9, 0.1, (250, 140, 20, 20))]))
            fr = np.full((720, 1280, 3), 180, dtype=np.uint8)
            reprobe_calls = [0]
            key_downs: list[object] = []
            key_ups: list[object] = []
            rt_s = SimpleNamespace(stopped=False, controller=object(), capture=lambda: fr, log=lambda *a, **k: None, ocr=lambda **k: [], swipe=lambda *a, **k: None, click=lambda *a, **k: None)

            def _sleep_stop(sec: float) -> None:
                if abs(sec - 0.55) < 0.05:
                    rt_s.stopped = True

            rt_s.sleep = _sleep_stop
            ad_s = SimpleNamespace(check=lambda: None, _down=lambda b: key_downs.append(b), _up=lambda b: key_ups.append(b))

            def _count_reprobe(*_a, **_k):
                reprobe_calls[0] += 1
                return PlayerMapAnchor(120.0, 150.0, 0.0, 0.9, yaw_known=False)

            with (
                patch("action.woodcutting.match_existing_island_id", return_value=iid),
                patch("action.woodcutting._zoom_out_to_min", side_effect=lambda _r, f, _s: f),
                patch("action.woodcutting.locate_player_on_pano_detailed", return_value=None),
                patch("action.woodcutting.reprobe_player_on_map", side_effect=_count_reprobe),
            ):
                run_auto_woodcutting(
                    rt_s, WoodcuttingConfig(), cache_root=store.root, adapter=ad_s,
                    tool_vision=SimpleNamespace(tool_tab_ready=False, specs={}, is_tool_visible=lambda *a: True),
                    food_vision=SimpleNamespace(inspect=lambda _f: SimpleNamespace(should_eat=False)),
                    pickup_detector=SimpleNamespace(detect=lambda *a: None),
                    dialogue_detector=None, map_session=_DummySession(fr), odometry=None, relative_camera_fn=lambda *a: None,
                )
            # 仅初始定位调用 1 次 reprobe；0.55s 睡眠被停止后必须释放 W 且不得再调第二次 reprobe！
            self.assertEqual(reprobe_calls[0], 1)
            self.assertEqual(len(key_downs), 1)
            self.assertEqual(len(key_ups), 1)

    def test_name_only_character_foot_lock_ex_lo_and_query_valid_mask(self) -> None:
        # 1) name_only 下方存在偏右 8px 的 3D 小人前景块 -> 锁定小人实体脚底，且 x=98 (>92) 不误判西离屏。
        fr = np.full((720, 1280, 3), (234, 236, 235), dtype=np.uint8)
        nb = _draw_badge(fr, 98, 280, 44, 20)  # ncx=120, ncy=290
        # 3D 小人实体画在 x=[122..136], y=[308..334]（质心 x=129, 底脚 y=308+0.85*26=330.1）
        cv2.rectangle(fr, (122, 308), (136, 334), (70, 82, 110), -1)
        ocr_mock = lambda *, roi=None, frame=None: [SimpleNamespace(text="TestUser", box=nb, score=0.95)]
        res = locate_player_adaptive(fr, ocr_fn=ocr_mock, self_name="TestUser", apply_ui_mask=True)
        self.assertTrue(res.found)
        self.assertFalse(res.offscreen)
        assert res.foot_xy is not None
        self.assertAlmostEqual(res.foot_xy[0], 129.0, delta=2.0)

        # 2) 无前景块时向屏心温和回拉 3.5%（左边缘 ncx=120 -> 120 + (640-120)*0.035 = 138.2）。
        fr2 = np.full((720, 1280, 3), (234, 236, 235), dtype=np.uint8)
        nb2 = _draw_badge(fr2, 98, 280, 44, 20)
        res2 = locate_player_adaptive(fr2, ocr_fn=lambda **k: [SimpleNamespace(text="TestUser", box=nb2, score=0.95)], self_name="TestUser", apply_ui_mask=True)
        self.assertTrue(res2.found)
        assert res2.foot_xy is not None
        self.assertGreater(res2.foot_xy[0], 132.0)

        # 3) match_frame_rigid_to_pano 传入 query_valid_mask 屏蔽边界黑楔高通尖刺仍准确配准。
        rng = np.random.default_rng(170)
        pano = np.full((460, 680, 3), 130, dtype=np.uint8)
        for _ in range(140):
            cv2.circle(pano, (int(rng.integers(20, 660)), int(rng.integers(20, 440))), int(rng.integers(6, 18)), tuple(int(v) for v in rng.integers(35, 225, 3)), -1)
        strip = pano[90:310, 140:500].copy()
        q_vm = np.ones((220, 360), dtype=bool)
        q_vm[-24:, :] = False
        strip[~q_vm] = 0
        from navigation._panorama_reg import _highpass_map_feature, _to_gray
        p_gray = _to_gray(pano)
        p_hp = _highpass_map_feature(p_gray, as_uint8=False)
        ok, mat, conf = match_frame_rigid_to_pano(p_gray, p_hp, strip, query_valid_mask=q_vm, min_conf=0.45, max_angle_deg=8.0)
        self.assertTrue(ok, f"conf={conf}")
        self.assertLess(abs(float(mat[0, 2]) - 140.0), 3.0)
        self.assertLess(abs(float(mat[1, 2]) - 90.0), 3.0)

    def test_plan_tree_route_shallow_water_start_snap_keeps_inland_wall_isolated(self) -> None:
        # 构造左 38 格深海 (x<228px) + 右侧陆地，玩家涉水在 (174, 150) 距岸 54px (9 格 > snap_radius=6, <= 14)。
        gh, gw = 50, 80
        cost = np.ones((gh, gw), dtype=np.float32)
        tc = np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8)
        cost[:, :38] = np.inf
        tc[:, :38] = TERRAIN_WATER_DEEP
        grid = WeightedTraversableGrid(cost, np.zeros((gh, gw), np.uint8), tc, resolution_px=6, pano_w=gw * 6, pano_h=gh * 6)
        tree = TreeObject("t_land", 320.0, 150.0, 320.0, 150.0, "plain", False, 0.9, 0.1, (310, 140, 20, 20))
        route = plan_tree_route(grid, (174.0, 150.0), [tree], snap_radius=6)
        self.assertEqual([t.id for t in route.ordered_trees], ["t_land"])
        self.assertEqual(len(route.segments), 1)
        self.assertTrue(route.segments[0].path.reachable)

        # 内陆被 inf 墙完全隔开且起点在平地 -> 绝不能跨墙恢复（仍不可达）。
        cost2 = np.ones((gh, gw), dtype=np.float32)
        cost2[:, 25] = np.inf
        grid2 = WeightedTraversableGrid(cost2, np.zeros((gh, gw), np.uint8), np.full((gh, gw), TERRAIN_FLAT, np.uint8), resolution_px=6, pano_w=gw * 6, pano_h=gh * 6)
        route2 = plan_tree_route(grid2, (30.0, 150.0), [tree], snap_radius=6)
        self.assertEqual(route2.ordered_trees, ())
        self.assertEqual(route2.unreachable_ids, ("t_land",))


        # 玩家落在中心广场建筑膨胀框内部（距最近可走格 8 格 > snap_radius=6, <= 16）-> 起点单次吸附脱困。
        from navigation.weighted_grid import TERRAIN_BUILDING
        cost3 = np.ones((gh, gw), dtype=np.float32)
        tc3 = np.full((gh, gw), TERRAIN_FLAT, dtype=np.uint8)
        cost3[16:33, 18:42] = np.inf
        tc3[16:33, 18:42] = TERRAIN_BUILDING
        grid3 = WeightedTraversableGrid(cost3, np.zeros((gh, gw), np.uint8), tc3, resolution_px=6, pano_w=gw * 6, pano_h=gh * 6)
        route3 = plan_tree_route(grid3, (180.0, 147.0), [tree], snap_radius=6)
        self.assertEqual([t.id for t in route3.ordered_trees], ["t_land"])
        self.assertTrue(route3.segments[0].path.reachable)

        # 广场建筑框内同样能找到最近纯平校准直道（16 格种子搜索），不再报 no_open_los。
        from navigation.motion_calibration import find_nearest_calibration_spot
        spot = find_nearest_calibration_spot(grid3, (180.0, 147.0), min_corridor_px=80.0, clearance_cells=1)
        self.assertIsNotNone(spot)

    def test_cam_turn_failure_preserves_yaw_and_wide_online_cal_converges(self) -> None:
        from action.woodcutting import _WoodcuttingRunner
        from action._woodcutting_io import WoodcuttingConfig
        from navigation.island_cache import IslandCacheStore
        import tempfile

        # 1) 未标定宽容在线校准 (max_ratio_err=1.5) 允许 2x 真实速度收敛且置 last_online_cal_updated=True。
        est = PoseEstimator2D(
            x=100.0, y=100.0, yaw_deg=90.0,
            config=PoseConfig(v_walk_px_s=22.0, online_cal_ema=0.5, online_cal_max_ratio_err=1.5),
        )
        est.apply_map_anchor(100.0, 100.0, 90.0, allow_online_cal=False, now_sec=0.0)
        est.predict_motion(2.0, move_forward=1.0)  # pred +44px
        est.apply_map_anchor(192.0, 100.0, 90.0, allow_online_cal=True, now_sec=2.0)  # real +92px (46 px/s)
        self.assertTrue(est.last_online_cal_updated)
        self.assertGreater(est.config.v_walk_px_s, 32.0)

        # 2) cam_fn 返回 False（窗口失焦）时严禁虚构更新 est.yaw_deg。
        with tempfile.TemporaryDirectory() as td:
            fg_calls = [0]
            rt = SimpleNamespace(stopped=False, controller=SimpleNamespace(), sleep=lambda _s: None, log=lambda *a, **kw: None)
            adp = SimpleNamespace(bindings=None, foreground=lambda: fg_calls.__setitem__(0, fg_calls[0] + 1) or False)
            runner = _WoodcuttingRunner(
                rt, WoodcuttingConfig(), store=IslandCacheStore(Path(td) / "islands"), adapter=adp,
                tool_vision=SimpleNamespace(), food_vision=SimpleNamespace(), pickup_detector=SimpleNamespace(),
                dialogue_detector=None, map_session=SimpleNamespace(), odometry=None, clock_fn=lambda: 0.0,
                init_map_fn=lambda *a, **kw: None, eat_fn=lambda *a, **kw: None,
                dismiss_popup_fn=lambda *a, **kw: (False, None), cam_fn=lambda *_a: False,
                tree_species_ai=None, owns_tree_ai=False,
            )
            runner.est = PoseEstimator2D(x=100.0, y=100.0, yaw_deg=10.0, config=PoseConfig())
            runner._turn_by_deg(90.0)
            self.assertAlmostEqual(runner.est.yaw_deg, 10.0, places=4)
            self.assertGreaterEqual(fg_calls[0], 1)


if __name__ == "__main__":
    unittest.main()
