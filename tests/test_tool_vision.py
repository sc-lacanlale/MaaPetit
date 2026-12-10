"""离线验证 `agent/tool_vision.py`（多分辨率同比缩放、动态 tool_tab 锚定、双态轮盘与切工具控制流）。"""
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

from tool_vision import (
    DEFAULT_FISHING_IMAGE_ROOT,
    DEFAULT_TOOLS_IMAGE_ROOT,
    TOOL_TAB_ROI,
    ToolWheelVision,
    VK_TAB,
    ensure_tool_equipped,
    frame_scale_720,
    is_wheel_slot_highlighted,
    map_point_720_to_frame,
    map_point_frame_to_720,
    normalize_frame_720,
    resolve_tool_ring_vk,
    scale_roi_720,
)


def _read_img(path: Path, flags: int) -> np.ndarray:
    buf = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(buf, flags)
    assert img is not None, f"missing template {path}"
    return img


def _paste_bgr(canvas: np.ndarray, patch: np.ndarray, x: int, y: int) -> None:
    h, w = patch.shape[:2]
    canvas[y : y + h, x : x + w] = patch


def _paste_white_mask(canvas: np.ndarray, mask: np.ndarray, x: int, y: int) -> None:
    h, w = mask.shape[:2]
    sub = canvas[y : y + h, x : x + w]
    sub[mask > 127] = (248, 248, 248)


class _FakeWait:
    def __init__(self, ok: bool = True) -> None:
        self.succeeded = ok

    def wait(self) -> _FakeWait:
        return self


class _FakeController:
    def __init__(self) -> None:
        self.keys_down: list[int] = []
        self.keys_clicked: list[int] = []

    def post_key_down(self, vk: int) -> _FakeWait:
        self.keys_down.append(vk)
        return _FakeWait(True)

    def post_click_key(self, vk: int) -> _FakeWait:
        self.keys_clicked.append(vk)
        return _FakeWait(True)


class _FakeAdapter:
    def __init__(self) -> None:
        self.controller = _FakeController()
        self.held: set[int] = set()
        self.released: list[int] = []

    def check(self) -> None:
        pass

    def release_key(self, vk: int) -> None:
        self.held.discard(vk)
        self.released.append(vk)


class _FakeRuntime:
    def __init__(self, frames: list[np.ndarray], *, badge_frames: set[int] | None = None) -> None:
        self.controller = _FakeController()
        self.stopped = False
        self.capture_vertical_scale = 1.0
        self.game_keys = None
        self._frames = frames
        self._idx = 0
        self._badge_frames = badge_frames or set()
        self.logs: list[str] = []
        self.moves: list[tuple[int, int]] = []
        self.clicks: list[tuple[int, int]] = []

    def capture(self) -> np.ndarray:
        fr = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return fr

    def sleep(self, sec: float) -> None:
        del sec

    def log(self, msg: str, *, detail: bool = False) -> None:
        del detail
        self.logs.append(msg)

    def move(self, x: int, y: int) -> None:
        self.moves.append((x, y))

    def click(self, x: int, y: int, *, post_delay: float = 0.0) -> None:
        del post_delay
        self.clicks.append((x, y))

    def find_text(self, keywords, *, roi=None, frame=None):
        del roi, frame
        if ("工具焕新" in keywords or "工具换新" in keywords) and (self._idx - 1) in self._badge_frames:
            return SimpleNamespace(text="工具焕新", box=(1100, 90, 80, 24))
        return None


class ToolVisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tv = ToolWheelVision()
        self.tab_tpl = _read_img(DEFAULT_FISHING_IMAGE_ROOT / "tool_tab.png", cv2.IMREAD_COLOR)
        self.axe_act = _read_img(DEFAULT_TOOLS_IMAGE_ROOT / "axe_action_icon.png", cv2.IMREAD_GRAYSCALE)
        self.axe_tab = _read_img(DEFAULT_TOOLS_IMAGE_ROOT / "axe_tab_icon.png", cv2.IMREAD_COLOR)
        self.hand_tab = _read_img(DEFAULT_TOOLS_IMAGE_ROOT / "hand_tab_icon.png", cv2.IMREAD_COLOR)
        self.wheel_axe = _read_img(DEFAULT_TOOLS_IMAGE_ROOT / "wheel_axe_icon.png", cv2.IMREAD_GRAYSCALE)
        self.wheel_hand = _read_img(DEFAULT_TOOLS_IMAGE_ROOT / "wheel_hand_icon.png", cv2.IMREAD_GRAYSCALE)

    def test_scaling_helpers_cover_720p_1080p_1440p_and_ultrawide(self) -> None:
        for w, h, exp_s in ((1280, 720, 1.0), (1920, 1080, 1.5), (2560, 1440, 2.0), (3840, 2160, 3.0)):
            fr = np.zeros((h, w, 3), dtype=np.uint8)
            self.assertAlmostEqual(frame_scale_720(fr), exp_s, places=4)
            rx, ry, rw, rh = scale_roi_720(TOOL_TAB_ROI, w, h, anchor="bottom_right")
            self.assertEqual((rx, ry, rw, rh), (int(1175 * exp_s), int(570 * exp_s), int(90 * exp_s), int(60 * exp_s)))
            pt = map_point_720_to_frame((640, 360), w, h)
            self.assertEqual(pt, (w // 2, h // 2))
            self.assertEqual(map_point_frame_to_720(pt, w, h), (640, 360))

        # 21:9 宽屏 (2560x1080, s=1.5) 下 bottom_right 保持与右边距等比固定而非被横向拉伸。
        uw_x, _, uw_w, _ = scale_roi_720(TOOL_TAB_ROI, 2560, 1080, anchor="bottom_right")
        self.assertEqual(uw_w, int(90 * 1.5))
        self.assertAlmostEqual(2560 - (uw_x + uw_w), (1280 - (1175 + 90)) * 1.5, delta=1.0)

        f720 = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertIs(normalize_frame_720(f720), f720)
        self.assertEqual(normalize_frame_720(np.zeros((1080, 1920, 3), dtype=np.uint8)).shape, (720, 1280, 3))

    def _build_hud_frame_720(self, equipped: str) -> np.ndarray:
        fr = np.full((720, 1280, 3), (120, 130, 135), dtype=np.uint8)
        tx, ty = 1198, 588
        _paste_bgr(fr, self.tab_tpl, tx, ty)
        if equipped == "axe":
            _paste_bgr(fr, self.axe_tab, tx + 8, ty - 36)
            _paste_white_mask(fr, self.axe_act, tx - 67, ty + 63)
        elif equipped == "hand":
            _paste_bgr(fr, self.hand_tab, tx + 3, ty - 27)
        return fr

    def test_hud_equipped_detection_across_720p_1080p_1440p(self) -> None:
        base_axe = self._build_hud_frame_720("axe")
        base_hand = self._build_hud_frame_720("hand")
        for w, h, s in ((1280, 720, 1.0), (1920, 1080, 1.5), (2560, 1440, 2.0)):
            fa = cv2.resize(base_axe, (w, h), interpolation=cv2.INTER_LINEAR)
            fh = cv2.resize(base_hand, (w, h), interpolation=cv2.INTER_LINEAR)
            anc = self.tv.locate_tool_tab(fa)
            self.assertIsNotNone(anc, f"failed tab locate at {w}x{h}")
            assert anc is not None
            self.assertAlmostEqual(anc.scale, s, delta=0.08)
            self.assertTrue(self.tv.is_tool_equipped(fa, "axe"), f"axe not detected at {w}x{h}")
            self.assertFalse(self.tv.is_tool_equipped(fa, "hand"), f"hand false positive at {w}x{h}")
            self.assertTrue(self.tv.is_tool_equipped(fh, "hand"), f"hand not detected at {w}x{h}")
            self.assertFalse(self.tv.is_tool_equipped(fh, "axe"), f"axe false positive at {w}x{h}")

    def test_wheel_slot_sobel_yellow_and_cream_across_resolutions(self) -> None:
        for bg_bgr, selected in (((105, 226, 253), True), ((214, 229, 235), False)):
            fr720 = np.full((720, 1280, 3), (45, 50, 55), dtype=np.uint8)
            # Slot 3 (axe) near (786, 444) and Slot 8 (hand) near (531, 230)
            ax, ay = 758, 418
            cv2.circle(fr720, (ax + 26, ay + 23), 46, bg_bgr, -1)
            a_norm = self.wheel_axe.astype(np.float32) / 235.0
            for c in range(3):
                patch = fr720[ay : ay + self.wheel_axe.shape[0], ax : ax + self.wheel_axe.shape[1], c].astype(np.float32)
                fr720[ay : ay + self.wheel_axe.shape[0], ax : ax + self.wheel_axe.shape[1], c] = np.clip(patch * a_norm, 0, 255).astype(np.uint8)

            hx, hy = 504, 212
            cv2.circle(fr720, (hx + 27, hy + 17), 46, (214, 229, 235), -1)
            fr720[hy : hy + self.wheel_hand.shape[0], hx : hx + self.wheel_hand.shape[1]] = cv2.cvtColor(self.wheel_hand, cv2.COLOR_GRAY2BGR)

            for w, h in ((1280, 720), (1920, 1080), (2560, 1440)):
                fr = cv2.resize(fr720, (w, h), interpolation=cv2.INTER_LINEAR)
                pt_axe = self.tv.find_wheel_slot(fr, "axe", native_coords=False)
                pt_hand = self.tv.find_wheel_slot(fr, "hand", native_coords=False)
                self.assertIsNotNone(pt_axe, f"axe slot missing at {w}x{h} selected={selected}")
                self.assertIsNotNone(pt_hand, f"hand slot missing at {w}x{h} selected={selected}")
                assert pt_axe is not None and pt_hand is not None
                self.assertLess(math.hypot(pt_axe[0] - (ax + 26), pt_axe[1] - (ay + 23)), 6.0)
                self.assertLess(math.hypot(pt_hand[0] - (hx + 27), pt_hand[1] - (hy + 17)), 6.0)
                nat_axe = map_point_720_to_frame(pt_axe, w, h)
                self.assertEqual(is_wheel_slot_highlighted(fr, nat_axe), selected)

    def test_ensure_tool_equipped_hold_release_and_missing_template(self) -> None:
        axe_1080 = cv2.resize(self._build_hud_frame_720("axe"), (1920, 1080), interpolation=cv2.INTER_LINEAR)
        hand_1080 = cv2.resize(self._build_hud_frame_720("hand"), (1920, 1080), interpolation=cv2.INTER_LINEAR)
        adapter = _FakeAdapter()

        # 已装备时 0ms 直接返回，不按 Tab。
        rt_ok = _FakeRuntime([axe_1080])
        self.assertTrue(ensure_tool_equipped(rt_ok, adapter, self.tv, "axe", frame=axe_1080))
        self.assertEqual(adapter.controller.keys_down, [])

        # 缺模板时优雅提示并返回 False。
        with tempfile.TemporaryDirectory() as empty_dir:
            empty_tv = ToolWheelVision(tools_root=empty_dir, fishing_root=empty_dir)
            self.assertFalse(ensure_tool_equipped(rt_ok, adapter, empty_tv, "axe", frame=hand_1080))
            self.assertTrue(any("缺少识别模板" in m for m in rt_ok.logs))

        # 1080p 下从 hand 切换到 axe，验证 finally 必释放 Tab 与 toggle 轮盘点击兜底（idx: 0=curr, 1=wheel, 2=sel1, 3=sel2, 4=after, 5=post_click）。
        rt_sw = _FakeRuntime([hand_1080, hand_1080, hand_1080, hand_1080, hand_1080, axe_1080], badge_frames={1, 4})
        cam_calls: list[tuple[int, int]] = []
        with patch("navigation.controller.relative_camera", side_effect=lambda _c, dx, dy: cam_calls.append((dx, dy))):
            ok = ensure_tool_equipped(rt_sw, adapter, self.tv, "axe", max_attempts=1)
        self.assertTrue(ok)
        self.assertEqual(adapter.held, set())
        self.assertIn(VK_TAB, adapter.released)
        self.assertTrue(len(cam_calls) >= 1)
        self.assertEqual(len(rt_sw.clicks), 1)
        self.assertEqual(resolve_tool_ring_vk(SimpleNamespace(game_keys={"tool_ring": SimpleNamespace(kind="key", code=0x51)})), 0x51)

    def test_ultrawide_21_9_wheel_mapping_and_ocr_roi_anchoring(self) -> None:
        # 2560x1080 (21:9, s=1.5): 居中轮盘 Slot 3 在屏心右侧 +146.4*1.5 = +220px -> x=1500, y=667。
        uw = np.full((1080, 2560, 3), (45, 50, 55), dtype=np.uint8)
        cx, cy = 1500, 667
        cv2.circle(uw, (cx, cy), 69, (214, 229, 235), -1)
        wa15 = cv2.resize(self.wheel_axe, (int(round(self.wheel_axe.shape[1] * 1.5)), int(round(self.wheel_axe.shape[0] * 1.5))), interpolation=cv2.INTER_LINEAR)
        x0, y0 = cx - wa15.shape[1] // 2, cy - wa15.shape[0] // 2
        an = wa15.astype(np.float32) / 235.0
        for c in range(3):
            uw[y0 : y0 + wa15.shape[0], x0 : x0 + wa15.shape[1], c] = np.clip(uw[y0 : y0 + wa15.shape[0], x0 : x0 + wa15.shape[1], c] * an, 0, 255).astype(np.uint8)
        pt720 = self.tv.find_wheel_slot(uw, "axe", native_coords=False)
        self.assertIsNotNone(pt720)
        assert pt720 is not None
        # 等高居中逆映射 vx 应为 +220/1.5 ≈ +147 (x≈787)，绝不能被 1280/2560 压扁成 +110 (x=750)！
        self.assertAlmostEqual(pt720[0] - 640, (cx - 1280) / 1.5, delta=3.0)
        self.assertAlmostEqual(pt720[1] - 360, (cy - 540) / 1.5, delta=3.0)
        def_nat = self.tv.default_slot_xy("axe", frame_shape=uw.shape, native_coords=True)
        self.assertAlmostEqual(def_nat[0], 1280 + 169.1 * 1.5 * math.sin(math.radians(120.0)), delta=2.0)

        # is_tool_visible OCR 在 21:9 (1707x720) 下必须右锚而非固定 x=1175。
        seen_roi: list[tuple[int, int, int, int]] = []
        fake_rt = SimpleNamespace(ocr=lambda *, roi, frame: (seen_roi.append(roi) or [SimpleNamespace(text="Tab")]))
        self.assertTrue(self.tv.is_tool_visible(uw, fake_rt, allow_ocr=True))
        self.assertGreater(seen_roi[0][0], 1580)


if __name__ == "__main__":
    unittest.main()
