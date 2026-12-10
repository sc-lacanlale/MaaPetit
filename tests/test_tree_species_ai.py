"""离线验证 `agent/tree_species_ai.py` 及自动砍树近身对齐兜底接入。"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

from action.woodcutting import _WoodcuttingRunner
from action._woodcutting_io import WoodcuttingConfig
from navigation.island_cache import IslandCacheStore
from navigation.map_objects import TreeObject
from navigation.pose_fusion import PoseConfig, PoseEstimator2D
from tree_species_ai import (
    DEFAULT_CONF_THRESHOLD,
    ENV_TREE_SPECIES_MODEL,
    TREE_SPECIES_CLASSES,
    TreeSpeciesDetection,
    TreeSpeciesDetectorAI,
    decode_yolo_tree_output,
    passes_foreground_guardrails,
    resolve_tree_species_model_path,
    select_trunk_candidate,
)
from woodcutting_vision import TrunkCandidate


class _FakeTreeAI:
    def __init__(self, candidate: TrunkCandidate | None, *, ready: bool = True) -> None:
        self.ready = ready
        self.backend = "onnxruntime"
        self.model_path = Path("cache/models/tree_species.onnx")
        self._candidate = candidate
        self.calls = 0
        self.closed = False

    def detect_trunk_candidate(self, frame: np.ndarray | None) -> TrunkCandidate | None:
        self.calls += 1
        return self._candidate

    def close(self) -> None:
        self.closed = True


class TreeSpeciesAITests(unittest.TestCase):
    def test_resolve_model_path_and_missing_or_corrupt_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            islands = root / "islands"
            islands.mkdir()
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop(ENV_TREE_SPECIES_MODEL, None)
                resolved = resolve_tree_species_model_path(cache_root=islands)
                self.assertEqual(resolved, root / "models" / "tree_species.onnx")

                det = TreeSpeciesDetectorAI(cache_root=islands)
                self.assertFalse(det.ready)
                self.assertEqual(det.backend, "none")
                self.assertEqual(det.detect(np.zeros((720, 1280, 3), dtype=np.uint8)), [])
                self.assertIsNone(det.detect_trunk_candidate(np.zeros((720, 1280, 3), dtype=np.uint8)))

                # 损坏的 .onnx 文件应平滑降级为 ready=False，绝不抛异常。
                resolved.parent.mkdir(parents=True, exist_ok=True)
                resolved.write_bytes(b"not-a-valid-onnx-model")
                corrupt = TreeSpeciesDetectorAI(cache_root=islands)
                self.assertFalse(corrupt.ready)

            explicit = root / "custom.onnx"
            with mock.patch.dict(os.environ, {ENV_TREE_SPECIES_MODEL: str(explicit)}, clear=False):
                # 显式传入 cache_root 时隔离环境变量；cache_root=None 时尊重环境变量覆盖。
                self.assertEqual(resolve_tree_species_model_path(cache_root=islands), root / "models" / "tree_species.onnx")
                self.assertEqual(resolve_tree_species_model_path(), explicit)

    def test_decode_yolo_output_and_guardrails(self) -> None:
        # 1280x720 -> 800x800 letterbox: scale = 800/1280 = 0.625, nh = 450, pad_x = 0, pad_y = 175
        scale, pad_x, pad_y = 800.0 / 1280.0, 0, 175
        num_cls = len(TREE_SPECIES_CLASSES)
        # 构造 5 个候选：
        # 0: 前景居中杉树 (shanshu=7, conf=0.88) -> 应胜出
        # 1: 侧边前景竹子 (zhuzi=12, conf=0.75) -> 有效但偏离中线，优先级低于 0
        # 2: 顶边远景树梢 (pingguoshu=6, conf=0.82, y2=45) -> 被顶边护栏拦截
        # 3: 暗部全屏巨框 (longxueshu=3, conf=0.78, area=99%) -> 被满屏护栏拦截
        # 4: 低置信度农田误报 (houmianbaoshu=0, conf=0.55) -> 被 0.65 阈值拦截
        rows = np.zeros((5, 4 + num_cls), dtype=np.float32)
        # 0: orig center (640, 320), size (240, 360)
        rows[0, :4] = [640 * scale, 320 * scale + pad_y, 240 * scale, 360 * scale]
        rows[0, 4 + 7] = 0.88
        # 1: orig center (260, 340), size (180, 320)
        rows[1, :4] = [260 * scale, 340 * scale + pad_y, 180 * scale, 320 * scale]
        rows[1, 4 + 12] = 0.75
        # 2: orig center (560, 22), size (76, 44) -> y2=44 (< 15% of 720)
        rows[2, :4] = [560 * scale, 22 * scale + pad_y, 76 * scale, 44 * scale]
        rows[2, 4 + 6] = 0.82
        # 3: orig full screen (640, 360), size (1270, 715)
        rows[3, :4] = [640 * scale, 360 * scale + pad_y, 1270 * scale, 715 * scale]
        rows[3, 4 + 3] = 0.78
        # 4: below threshold
        rows[4, :4] = [640 * scale, 360 * scale + pad_y, 200 * scale, 240 * scale]
        rows[4, 4 + 0] = 0.55

        out = rows.T[None, ...]  # (1, 17, 5)
        dets = decode_yolo_tree_output(
            out, frame_w=1280, frame_h=720, scale=scale, pad_x=pad_x, pad_y=pad_y,
            conf_threshold=DEFAULT_CONF_THRESHOLD,
        )
        self.assertEqual(len(dets), 4)
        self.assertTrue(any(d.species == "pingguoshu" and d.is_fruit for d in dets))

        # 逐条核验护栏
        by_species = {d.species: d for d in dets}
        self.assertTrue(passes_foreground_guardrails(by_species["shanshu"], 1280, 720))
        self.assertTrue(passes_foreground_guardrails(by_species["zhuzi"], 1280, 720))
        self.assertFalse(passes_foreground_guardrails(by_species["pingguoshu"], 1280, 720))
        self.assertFalse(passes_foreground_guardrails(by_species["longxueshu"], 1280, 720))

        # 选出的 TrunkCandidate 必须是前景居中的杉树
        cand = select_trunk_candidate(dets, 1280, 720)
        self.assertIsNotNone(cand)
        assert cand is not None
        self.assertEqual(cand.kind, "onnx:shanshu")
        self.assertAlmostEqual(cand.cx, 640.0, delta=2.0)
        self.assertAlmostEqual(cand.offset_x_norm, 0.0, delta=0.02)

    def test_crop_frame_allows_large_tree_canopy_and_narrows_trunk_feedback_box(self) -> None:
        # 类似 cut4_b4c7 (511x599) 的近身裁图，树冠占 72% 面积不应被误杀，且反馈框应收敛到树干中轴。
        det = TreeSpeciesDetection(
            species="shanshu", confidence=0.88, bbox=(3, 2, 508, 433),
            cx=257.0, cy=218.5, base_y=435.0, offset_x_norm=0.0059, is_fruit=False,
        )
        self.assertTrue(passes_foreground_guardrails(det, 511, 599))
        cand = select_trunk_candidate([det], 511, 599)
        self.assertIsNotNone(cand)
        assert cand is not None
        bx, by, bw, bh = cand.bbox
        self.assertGreaterEqual(bx, 0)
        self.assertLessEqual(bx + bw, 511)
        self.assertLessEqual(by + bh, 599)
        self.assertLess(bw, 120)
        self.assertAlmostEqual(bx + bw * 0.5, 257.0, delta=2.0)

        # 边界奇偶舍入与完全出界框验证：绝不越出画面边界。
        rows = np.zeros((2, 4 + len(TREE_SPECIES_CLASSES)), dtype=np.float32)
        rows[0, :4] = [510.25, 300.0, 1.5, 200.0]  # 贴右边缘
        rows[0, 4 + 7] = 0.90
        rows[1, :4] = [-50.0, -50.0, 20.0, 20.0]  # 完全在左/上 padding 外
        rows[1, 4 + 7] = 0.95
        dets = decode_yolo_tree_output(rows.T[None, ...], frame_w=511, frame_h=599, scale=1.0, pad_x=0, pad_y=0)
        self.assertEqual(len(dets), 1)
        ex, ey, ew, eh = dets[0].bbox
        self.assertLessEqual(ex + ew, 511)
        self.assertLessEqual(ey + eh, 599)

    def test_woodcutting_runner_uses_ai_only_as_fallback_and_steers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = IslandCacheStore(Path(td) / "islands")
            logs: list[str] = []
            turns: list[float] = []
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            rt = SimpleNamespace(
                stopped=False,
                controller=SimpleNamespace(),
                capture=lambda: frame,
                sleep=lambda _s: None,
                log=lambda msg, **_kw: logs.append(str(msg)),
            )
            tv = SimpleNamespace(tool_tab_ready=False, is_tool_visible=lambda _f: True)
            adapter = SimpleNamespace(bindings=None, check=lambda: None, release=lambda: None)

            # 场景 A：已在接近中段获 ONNX 确认过的树，到达后走经典树干快速路径（0 次额外 ONNX 调用）。
            classic_cand = TrunkCandidate(640.0, 320.0, 440.0, 40.0, 180.0, 5.0, 0.0, "warm_bark", (620, 230, 40, 180))
            ai_a = _FakeTreeAI(TrunkCandidate(700.0, 300.0, 460.0, 180.0, 300.0, 0.85, 0.1, "onnx:shanshu", (610, 150, 180, 300)))
            runner_a = _WoodcuttingRunner(
                rt, WoodcuttingConfig(), store=store, adapter=adapter, tool_vision=tv,
                food_vision=SimpleNamespace(), pickup_detector=SimpleNamespace(), dialogue_detector=None,
                map_session=SimpleNamespace(), odometry=None, clock_fn=lambda: 0.0,
                init_map_fn=lambda *a, **kw: None, eat_fn=lambda *a, **kw: None,
                dismiss_popup_fn=lambda *a, **kw: (False, frame), cam_fn=lambda *a, **kw: None,
                tree_species_ai=ai_a, owns_tree_ai=True,
            )
            runner_a.est = PoseEstimator2D(x=100.0, y=100.0, yaw_deg=0.0, config=PoseConfig())
            runner_a._turn_by_deg = lambda deg: turns.append(float(deg))
            tree = TreeObject("t1", 100.0, 80.0, 100.0, 90.0, "plain", False, 0.9, 0.0, (92, 72, 16, 16))
            runner_a._approach_ai_seen[tree.id] = ai_a._candidate
            with mock.patch("action.woodcutting.detect_3d_tree_trunk", return_value=classic_cand):
                res_a = runner_a._align_to_trunk(tree)
            self.assertEqual(res_a, classic_cand)
            self.assertEqual(ai_a.calls, 0)

            # 场景 A2：未获中段 ONNX 确认的误标树，ONNX 返回 None 时拦截经典算法弱误报（score<4.5），拒绝误砍柱子/墙角。
            weak_fp = TrunkCandidate(640.0, 320.0, 440.0, 40.0, 180.0, 2.2, 0.0, "dark_bark", (620, 230, 40, 180))
            ai_fp = _FakeTreeAI(None)
            runner_fp = _WoodcuttingRunner(
                rt, WoodcuttingConfig(), store=store, adapter=adapter, tool_vision=tv,
                food_vision=SimpleNamespace(), pickup_detector=SimpleNamespace(), dialogue_detector=None,
                map_session=SimpleNamespace(), odometry=None, clock_fn=lambda: 0.0,
                init_map_fn=lambda *a, **kw: None, eat_fn=lambda *a, **kw: None,
                dismiss_popup_fn=lambda *a, **kw: (False, frame), cam_fn=lambda *a, **kw: None,
                tree_species_ai=ai_fp, owns_tree_ai=True,
            )
            runner_fp.est = PoseEstimator2D(x=100.0, y=100.0, yaw_deg=0.0, config=PoseConfig())
            runner_fp._turn_by_deg = lambda deg: turns.append(float(deg))
            with mock.patch("action.woodcutting.detect_3d_tree_trunk", return_value=weak_fp):
                res_fp = runner_fp._align_to_trunk(tree)
            self.assertIsNone(res_fp)
            self.assertGreaterEqual(ai_fp.calls, 1)

            # 场景 B：经典树干未命中（夜间/背光）时，AI 兜底接管并转向对准树心。
            ai_shifted = TrunkCandidate(864.0, 300.0, 480.0, 200.0, 320.0, 0.86, 0.35, "onnx:houmianbaoshu", (764, 140, 200, 320))
            ai_centered = TrunkCandidate(640.0, 300.0, 480.0, 200.0, 320.0, 0.88, 0.0, "onnx:houmianbaoshu", (540, 140, 200, 320))
            seq = iter([ai_shifted, ai_centered])
            ai_b = _FakeTreeAI(ai_centered)
            ai_b.detect_trunk_candidate = lambda _f: next(seq, ai_centered)
            turns.clear()
            logs.clear()
            runner_b = _WoodcuttingRunner(
                rt, WoodcuttingConfig(), store=store, adapter=adapter, tool_vision=tv,
                food_vision=SimpleNamespace(), pickup_detector=SimpleNamespace(), dialogue_detector=None,
                map_session=SimpleNamespace(), odometry=None, clock_fn=lambda: 0.0,
                init_map_fn=lambda *a, **kw: None, eat_fn=lambda *a, **kw: None,
                dismiss_popup_fn=lambda *a, **kw: (False, frame), cam_fn=lambda *a, **kw: None,
                tree_species_ai=ai_b, owns_tree_ai=True,
            )
            runner_b.est = PoseEstimator2D(x=100.0, y=100.0, yaw_deg=0.0, config=PoseConfig())
            runner_b._turn_by_deg = lambda deg: turns.append(float(deg))
            with mock.patch("action.woodcutting.detect_3d_tree_trunk", return_value=None):
                res_b = runner_b._align_to_trunk(tree)
            self.assertEqual(res_b, ai_centered)
            self.assertTrue(any(abs(t - 0.35 * 24.0) < 0.01 for t in turns), f"expected AI steering turn in {turns}")
            self.assertTrue(any("onnx:houmianbaoshu" in m for m in logs))

            # 场景 C：初始化早退时，自持的 tree_species_ai 仍须确定性释放（防 ORT 会话泄漏）。
            ai_c = _FakeTreeAI(None)
            runner_c = _WoodcuttingRunner(
                rt, WoodcuttingConfig(), store=store, adapter=adapter, tool_vision=tv,
                food_vision=SimpleNamespace(), pickup_detector=SimpleNamespace(), dialogue_detector=None,
                map_session=SimpleNamespace(), odometry=None, clock_fn=lambda: 0.0,
                init_map_fn=lambda *a, **kw: None, eat_fn=lambda *a, **kw: None,
                dismiss_popup_fn=lambda *a, **kw: (False, frame), cam_fn=lambda *a, **kw: None,
                tree_species_ai=ai_c, owns_tree_ai=True,
            )
            runner_c._init_island_and_pose = lambda: (False, "no_island")
            res_c = runner_c.run()
            self.assertFalse(res_c.succeeded)
            self.assertTrue(ai_c.closed)

            # 场景 D：外部注入 (owns_tree_ai=False) 时 runner 不应关闭调用方持有的实例。
            ai_d = _FakeTreeAI(None)
            runner_d = _WoodcuttingRunner(
                rt, WoodcuttingConfig(), store=store, adapter=adapter, tool_vision=tv,
                food_vision=SimpleNamespace(), pickup_detector=SimpleNamespace(), dialogue_detector=None,
                map_session=SimpleNamespace(), odometry=None, clock_fn=lambda: 0.0,
                init_map_fn=lambda *a, **kw: None, eat_fn=lambda *a, **kw: None,
                dismiss_popup_fn=lambda *a, **kw: (False, frame), cam_fn=lambda *a, **kw: None,
                tree_species_ai=ai_d, owns_tree_ai=False,
            )
            runner_d._init_island_and_pose = lambda: (False, "no_island")
            runner_d.run()
            self.assertFalse(ai_d.closed)

            # 场景 E：快走到误标树跟前（dist<=55px，接近中段 2 次 + 抬镜均未见树）直接返回 false_positive 提前拒识。
            from navigation.tsp_planner import PlannedSegment
            from navigation.weighted_grid import TERRAIN_FLAT, WeightedPath, WeightedTraversableGrid, WeightedWaypoint
            now_box = [0.0]
            rt_e = SimpleNamespace(
                stopped=False, controller=SimpleNamespace(), capture=lambda: frame,
                sleep=lambda s: now_box.__setitem__(0, now_box[0] + float(s)),
                log=lambda msg, **_kw: logs.append(str(msg)),
            )
            adp_e = SimpleNamespace(bindings=None, check=lambda: None, release=lambda: None, _down=lambda _b: None, _up=lambda _b: None)
            ai_e = _FakeTreeAI(None)
            runner_e = _WoodcuttingRunner(
                rt_e, WoodcuttingConfig(), store=store, adapter=adp_e, tool_vision=tv,
                food_vision=SimpleNamespace(), pickup_detector=SimpleNamespace(), dialogue_detector=None,
                map_session=SimpleNamespace(), odometry=None, clock_fn=lambda: now_box[0],
                init_map_fn=lambda *a, **kw: None, eat_fn=lambda *a, **kw: None,
                dismiss_popup_fn=lambda *a, **kw: (False, frame), cam_fn=lambda *_a: True,
                tree_species_ai=ai_e, owns_tree_ai=False,
            )
            runner_e.grid = WeightedTraversableGrid(
                np.ones((40, 40), np.float32), np.zeros((40, 40), np.uint8), np.full((40, 40), TERRAIN_FLAT, np.uint8),
                resolution_px=6, pano_w=240, pano_h=240,
            )
            runner_e.est = PoseEstimator2D(x=100.0, y=155.0, yaw_deg=0.0, config=PoseConfig(v_walk_px_s=20.0))
            t_bad = TreeObject("t_bad", 100.0, 90.0, 100.0, 96.0, "plain", False, 0.9, 0.0, (92, 82, 16, 16))
            seg_bad = PlannedSegment(
                tree_id="t_bad",
                path=WeightedPath(waypoints=(WeightedWaypoint(100.0, 96.0, False),), total_cost=10.0, reachable=True),
            )
            nav_res = runner_e._navigate_segment(seg_bad, ["t_bad"], target_tree=t_bad)
            self.assertEqual(nav_res, "false_positive")
            self.assertGreaterEqual(ai_e.calls, 3)  # 中段 2 次 + 抬镜复检 1 次


if __name__ == "__main__":
    unittest.main()
