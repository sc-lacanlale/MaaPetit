"""离线验证 `agent/woodcutting_vision.py`（多分辨率摇树锁双判据、3D 树干双色度通道、砍击反馈与 Toast）。"""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

from fishing_vision import CENTER_TOAST_ROI
from tool_vision import DEFAULT_FISHING_IMAGE_ROOT, DEFAULT_TOOLS_IMAGE_ROOT, ToolWheelVision
from woodcutting_vision import (
    detect_3d_tree_trunk,
    detect_chop_hit_feedback,
    detect_shake_tree_prompt,
    has_bag_full_toast,
    has_no_stamina_toast,
    has_stop_producing_toast,
)


def _read_img(path: Path, flags: int) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), flags)


class WoodcuttingVisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tv = ToolWheelVision()
        self.tab_tpl = _read_img(DEFAULT_FISHING_IMAGE_ROOT / "tool_tab.png", cv2.IMREAD_COLOR)
        self.shake_tpl = _read_img(DEFAULT_TOOLS_IMAGE_ROOT / "shake_action_icon.png", cv2.IMREAD_GRAYSCALE)
        self.axe_tpl = _read_img(DEFAULT_TOOLS_IMAGE_ROOT / "axe_action_icon.png", cv2.IMREAD_GRAYSCALE)

    def _make_shake_frame_720(self, *, lock_mode: str) -> np.ndarray:
        # lock_mode: "none" | "locked_halo" | "dark_bg_no_halo" | "axe"
        bg = (30, 30, 32) if lock_mode == "dark_bg_no_halo" else (145, 152, 158)
        fr = np.full((720, 1280, 3), bg, dtype=np.uint8)
        tx, ty = 1198, 588
        fr[ty : ty + self.tab_tpl.shape[0], tx : tx + self.tab_tpl.shape[1]] = self.tab_tpl
        if lock_mode == "axe":
            ax, ay = tx - 67, ty + 63
            sub = fr[ay : ay + self.axe_tpl.shape[0], ax : ax + self.axe_tpl.shape[1]]
            sub[self.axe_tpl > 127] = (248, 248, 248)
            return fr

        sx, sy = tx - 65, ty + 59
        sub = fr[sy : sy + self.shake_tpl.shape[0], sx : sx + self.shake_tpl.shape[1]]
        sub[self.shake_tpl > 127] = (248, 248, 248)
        if lock_mode == "locked_halo":
            # 模拟真实深色圆锁 + 外圈纯白描边光环（位于 (-33.3,+78.0,14.7,18.0)）。
            lx, ly = int(round(tx - 26.0)), int(round(ty + 87.0))
            cv2.circle(fr, (lx, ly), 11, (248, 248, 248), -1)
            cv2.circle(fr, (lx, ly), 8, (72, 74, 78), -1)
            cv2.circle(fr, (lx, ly), 2, (240, 240, 240), -1)
        return fr

    def test_shake_prompt_and_dual_lock_criteria_across_resolutions(self) -> None:
        base_locked = self._make_shake_frame_720(lock_mode="locked_halo")
        base_open = self._make_shake_frame_720(lock_mode="none")
        base_night = self._make_shake_frame_720(lock_mode="dark_bg_no_halo")
        base_axe = self._make_shake_frame_720(lock_mode="axe")

        for w, h in ((1280, 720), (1920, 1080), (2560, 1440)):
            fl = cv2.resize(base_locked, (w, h), interpolation=cv2.INTER_LINEAR)
            fo = cv2.resize(base_open, (w, h), interpolation=cv2.INTER_LINEAR)
            fn = cv2.resize(base_night, (w, h), interpolation=cv2.INTER_LINEAR)
            fa = cv2.resize(base_axe, (w, h), interpolation=cv2.INTER_LINEAR)

            st_l = detect_shake_tree_prompt(fl, self.tv)
            self.assertTrue(st_l.visible and st_l.locked, f"expected locked at {w}x{h}: {st_l}")

            st_o = detect_shake_tree_prompt(fo, self.tv)
            self.assertTrue(st_o.visible and not st_o.locked, f"expected unlocked at {w}x{h}: {st_o}")

            # 夜晚纯黑背景无白环：必须判 unlocked，绝不误报！
            st_n = detect_shake_tree_prompt(fn, self.tv)
            self.assertTrue(st_n.visible and not st_n.locked, f"night dark bg false lock at {w}x{h}: {st_n}")

            st_a = detect_shake_tree_prompt(fa, self.tv)
            self.assertFalse(st_a.visible, f"axe misclassified as shake at {w}x{h}: {st_a}")

    def test_3d_trunk_warm_and_cool_bark_across_resolutions(self) -> None:
        for kind, bgr in (("warm_bark", (102, 118, 138)), ("cool_bark", (108, 100, 88))):
            base = np.full((720, 1280, 3), (235, 224, 215), dtype=np.uint8)  # 冬季蓝白雪地
            cv2.rectangle(base, (668, 180), (708, 420), bgr, -1)
            cv2.circle(base, (688, 130), 85, (66, 90, 48), -1)  # 针叶树冠
            for w, h in ((1280, 720), (1920, 1080), (2560, 1440)):
                fr = cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR)
                cand = detect_3d_tree_trunk(fr)
                self.assertIsNotNone(cand, f"{kind} missed at {w}x{h}")
                assert cand is not None
                self.assertEqual(cand.kind, kind)
                self.assertAlmostEqual(cand.cx / w, 688.0 / 1280.0, delta=0.03)
                self.assertGreater(cand.offset_x_norm, 0.0)

        # 纯白雪地无树干 -> 返回 None。
        self.assertIsNone(detect_3d_tree_trunk(np.full((720, 1280, 3), (236, 226, 218), dtype=np.uint8)))

    def test_chop_hit_feedback_and_toast_helpers(self) -> None:
        before = np.full((720, 1280, 3), (220, 220, 220), dtype=np.uint8)
        cv2.rectangle(before, (620, 220), (660, 400), (96, 110, 126), -1)
        still = detect_chop_hit_feedback(before, before.copy(), trunk_box=(620, 220, 40, 180))
        self.assertFalse(still.hit)

        # 金色砍痕增量触发命中。
        scar_after = before.copy()
        cv2.rectangle(scar_after, (626, 290), (654, 330), (105, 142, 168), -1)
        fb_scar = detect_chop_hit_feedback(before, scar_after, trunk_box=(620, 220, 40, 180))
        self.assertTrue(fb_scar.hit)
        self.assertGreater(fb_scar.scar_delta, 0.02)

        # 树冠晃动帧差触发命中。
        shake_after = before.copy()
        cv2.circle(shake_after, (650, 150), 65, (55, 88, 44), -1)
        fb_mot = detect_chop_hit_feedback(before, shake_after, trunk_box=(620, 220, 40, 180))
        self.assertTrue(fb_mot.hit)
        self.assertGreater(fb_mot.canopy_motion, 0.035)

        seen_calls: list[tuple] = []

        class _Rt:
            def __init__(self, text: str) -> None:
                self._text = text

            def find_text(self, kws, *, roi, frame):
                seen_calls.append((roi, frame.shape))
                return SimpleNamespace(text=self._text) if any(k in self._text for k in kws) else None

        f1080 = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.assertTrue(has_bag_full_toast(_Rt("背包已满"), f1080))
        self.assertTrue(has_no_stamina_toast(_Rt("体力不足"), f1080))
        self.assertTrue(has_stop_producing_toast(_Rt("今日已达上限"), f1080))
        self.assertTrue(all(roi == CENTER_TOAST_ROI and sh == (720, 1280, 3) for roi, sh in seen_calls))

        # 2560x1080 (21:9) 归一化为 1707x720，CENTER_TOAST_ROI 必须水平居中而非左偏。
        seen_calls.clear()
        self.assertTrue(has_bag_full_toast(_Rt("背包已满"), np.zeros((1080, 2560, 3), dtype=np.uint8)))
        uw_roi, uw_sh = seen_calls[0]
        self.assertEqual(uw_sh, (720, 1707, 3))
        self.assertAlmostEqual(uw_roi[0] + uw_roi[2] * 0.5, 1707 * 0.5, delta=1.5)


if __name__ == "__main__":
    unittest.main()
