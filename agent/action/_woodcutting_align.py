"""`woodcutting.py` 的对准/砍伐 mixin（树干视觉伺服、摇果、挥斧与掉落扫捡）。

从 `agent/action/woodcutting.py` 逐字迁出以满足单文件 799 行红线；方法体未改，仍操作
`_WoodcuttingRunner` 的同一实例状态（`self.est` / `self.tv` / `self.pickup` / `self.rt`）。
"""
from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np

import tool_vision
import woodcutting_vision
from navigation.island_cache import record_runtime_miss
from navigation.map_objects import TreeObject
from navigation.odometry import scene_motion
from tool_vision import normalize_frame_720, scale_roi_720
from woodcutting_vision import (
    SHAKE_INTERACT_KEYWORDS, TrunkCandidate, has_bag_full_toast, has_stop_producing_toast,
)

from ._woodcutting_io import (
    INTERACT_OCR_ROI, angle_diff_deg, bearing_deg, click_left, min_neighbor_dist, set_forward_hold,
    sweep_pickup_around_tree, tap_binding,
)

_WC_MODULE = f"{__package__}.woodcutting"


def _live(name: str, fallback: Any) -> Any:
    """按名回主模块 `action.woodcutting` 取运行时全局。

    单测用 `patch("action.woodcutting.<fn>")` 替换 `ensure_tool_equipped` / `detect_*` 等业务函数；
    方法迁到本模块后若直接绑定本模块同名导入，补丁会静默失效而退回真实 OCR/ONNX/点控，故每次调用回主模块取。
    """
    owner = sys.modules.get(_WC_MODULE)
    live = getattr(owner, name, None) if owner is not None else None
    return live if live is not None else fallback


def ensure_tool_equipped(*args: Any, **kwargs: Any) -> Any:
    return _live("ensure_tool_equipped", tool_vision.ensure_tool_equipped)(*args, **kwargs)


def detect_3d_tree_trunk(*args: Any, **kwargs: Any) -> Any:
    return _live("detect_3d_tree_trunk", woodcutting_vision.detect_3d_tree_trunk)(*args, **kwargs)


def detect_chop_hit_feedback(*args: Any, **kwargs: Any) -> Any:
    return _live("detect_chop_hit_feedback", woodcutting_vision.detect_chop_hit_feedback)(*args, **kwargs)


def detect_shake_tree_prompt(*args: Any, **kwargs: Any) -> Any:
    return _live("detect_shake_tree_prompt", woodcutting_vision.detect_shake_tree_prompt)(*args, **kwargs)


class _WoodcuttingAlignMixin:
    """树干对准、摇果、挥斧与扫捡；由 `_WoodcuttingRunner` 多继承混入。"""

    def _tree_ai_ready(self) -> bool:
        return self.tree_ai is not None and bool(getattr(self.tree_ai, "ready", False))

    def _detect_trunk_or_ai(self, frame: np.ndarray | None, *, tree_id: str = "") -> TrunkCandidate | None:
        """结合 ONNX 树种核验与经典树干圆柱检测。

        已启用 ONNX 且该树在接近中段尚未获视觉确认时，优先由 ONNX 核验真树，
        拦截经典算法对柱子/墙角/影子的弱误报（仅放行极强贴脸裸树干 score>=4.5）；
        已获中段视觉确认或未启用 ONNX 时，走快速经典主路径 + ONNX 漏检兜底。
        """
        if self._tree_ai_ready() and tree_id not in self._approach_ai_seen:
            assert self.tree_ai is not None
            ai_tk = self.tree_ai.detect_trunk_candidate(frame)
            if ai_tk is not None:
                if tree_id:
                    self._approach_ai_seen[tree_id] = ai_tk
                self.rt.log(
                    f"近身 ONNX 视觉锁定 {ai_tk.kind}（conf={ai_tk.score:.2f}, offset_x={ai_tk.offset_x_norm:+.2f}）。",
                    detail=True,
                )
                return ai_tk
            tk = detect_3d_tree_trunk(frame)
            return tk if (tk is not None and tk.score >= 4.5) else None

        tk = detect_3d_tree_trunk(frame)
        if tk is not None or not self._tree_ai_ready():
            return tk
        assert self.tree_ai is not None
        ai_tk = self.tree_ai.detect_trunk_candidate(frame)
        if ai_tk is not None:
            if tree_id:
                self._approach_ai_seen[tree_id] = ai_tk
            self.rt.log(
                f"近身经典树干未命中，3D 树种模型兜底定位 {ai_tk.kind}（conf={ai_tk.score:.2f}, offset_x={ai_tk.offset_x_norm:+.2f}）。",
                detail=True,
            )
        return ai_tk

    def _align_to_trunk(self, tree: TreeObject) -> TrunkCandidate | None:
        assert self.est is not None
        self._turn_by_deg(angle_diff_deg(self.est.yaw_deg, bearing_deg(self.est.x, self.est.y, tree.x, tree.y, metric_field=self.est.field)))
        body_stepped = False

        def _nudge_body_forward(dur_s: float = 0.16) -> bool:
            nonlocal body_stepped
            f_pre = self._cap720()
            fs = [False]
            self._hold_fwd(True, fs)
            try:
                self.rt.sleep(dur_s)
            finally:
                self._hold_fwd(False, fs)
            f_post = self._cap720()
            moved = (f_pre is None or f_post is None or scene_motion(f_pre, f_post) >= 1.5)
            if moved:
                self.est.predict_motion(dur_s, move_forward=1.0)
            body_stepped = True
            return moved

        def _scan() -> TrunkCandidate | None:
            # 阶段 A：先纯转镜把 ONNX/树干框水平居中（绝不偏 50° 还按 W 错身走过！）；若贴脸视差转不动则 A/D 横移对正。
            prev_abs: float | None = None
            tk: TrunkCandidate | None = None
            last_fr: np.ndarray | None = None
            for _ in range(4):
                last_fr = self._clear_blockers()
                tk = self._detect_trunk_or_ai(last_fr, tree_id=tree.id)
                if tk is None:
                    return None
                cur_abs = abs(tk.offset_x_norm)
                if cur_abs <= 0.11:
                    break
                if prev_abs is not None and cur_abs >= prev_abs - 0.03:
                    # 贴脸轨道镜头纯转不动水平偏移：用 A/D 侧移让角色身体正对树干！
                    strafe_b = self.left_bind if tk.offset_x_norm < 0.0 else self.right_bind
                    tap_binding(self.adapter, strafe_b, 0.22, self.rt.sleep)
                    self.est.predict_motion(0.22, move_right=(-1.0 if tk.offset_x_norm < 0.0 else 1.0))
                    prev_abs = cur_abs
                    continue
                prev_abs = cur_abs
                self._turn_by_deg(tk.offset_x_norm * 24.0)

            if tk is None:
                last_fr = self.rt.capture()
                tk = self._detect_trunk_or_ai(last_fr, tree_id=tree.id)
                if tk is None:
                    return None

            # 阶段 B：按视角框底边 base_y 相对角色脚底 (y≈440/720=0.61) 闭环走近贴树根，确保挥斧/摇树落点正中树干！
            fh = float(last_fr.shape[0]) if (last_fr is not None and getattr(last_fr, "ndim", 0) >= 2 and last_fr.shape[0] > 0) else 720.0
            base_y_norm = float(tk.bbox[1] + tk.bbox[3]) / fh
            if base_y_norm > 0.78:
                # 树根在角色脚底后方（走过头）：短按 S 退半步让树回到身前。
                tap_binding(self.adapter, self.back_bind, 0.22, self.rt.sleep)
                self.est.predict_motion(0.22, move_forward=-1.0)
                last_fr = self.rt.capture()
                tk2 = self._detect_trunk_or_ai(last_fr, tree_id=tree.id)
                if tk2 is not None:
                    tk = tk2
                    base_y_norm = float(tk.bbox[1] + tk.bbox[3]) / fh

            for _ in range(5):
                if base_y_norm >= 0.56 or getattr(self.rt, "stopped", False):
                    break
                if abs(tk.offset_x_norm) > 0.10:
                    self._turn_by_deg(tk.offset_x_norm * 24.0)
                if not _nudge_body_forward(0.24):
                    # 画面静止 = 胸口已贴死树干正面，停止前进直接开砍！
                    break
                last_fr = self.rt.capture()
                tk_next = self._detect_trunk_or_ai(last_fr, tree_id=tree.id)
                if tk_next is None:
                    break
                tk = tk_next
                base_y_norm = float(tk.bbox[1] + tk.bbox[3]) / fh

            # 即使已在贴树距离，挥斧前也必补一小步 W 把角色身体转向镜头正前方树干！
            if not body_stepped:
                _nudge_body_forward(0.16)
            return tk

        tk = _scan()
        if tk is None and not self._camera_pitched_up and not getattr(self.rt, "stopped", False):
            # 极俯视下近身树干可能被角色或底边裁切；轻抬镜头复检，结束后由 _restore_top_down_pitch 回位。
            self.cam_fn(self.rt.controller, 0, -180)
            self._camera_pitched_up = True
            self.rt.sleep(0.08)
            tk = _scan()
        return tk

    def _pickup_in_place(self, limit: int = 5) -> None:
        for _ in range(limit):
            if getattr(self.rt, "stopped", False):
                break
            f720 = self._cap720()
            if f720 is None or self.pickup.detect(f720, self.rt) is None:
                break
            tap_binding(self.adapter, self.interact_bind, 0.04, self.rt.sleep)
            self.rt.sleep(0.16)
            self.counts["pickups"] += 1

    def _sweep_pickup(self, tree_id: str, rem: list[str]) -> None:
        sweep_pickup_around_tree(self, tree_id, rem)

    def _try_shake(self, tree: TreeObject, rem: list[str]) -> bool:
        shaken = set(self.progress.get("shaken_ids") or ())
        if tree.species != "fruit" or tree.id in shaken or self.cfg.mode not in ("shake_then_chop", "shake_only"):
            return True
        self._publish("shake", status=f"shake:{tree.id}", rem=rem, target_id=tree.id, force=True)
        if not ensure_tool_equipped(self.rt, self.adapter, self.tv, "hand", dismiss_popup_fn=self.dismiss_popup):
            if self.cfg.mode == "shake_only":
                self.session_skipped.add(tree.id)
                self.counts["skipped"] += 1
            return True
        self._align_to_trunk(tree)
        fr = self._clear_blockers()
        st = detect_shake_tree_prompt(fr, self.tv)
        if st.visible and st.locked:
            ok, fr = self._try_eat_if_needed(fr)
            if not ok:
                return False
            st = detect_shake_tree_prompt(fr, self.tv)
            if st.visible and st.locked:
                self.rt.log(f"果树 {tree.id} 摇树图标已锁定（已摇过或不可摇），跳过摇果。", detail=True)
                if self.cfg.mode == "shake_only":
                    self.session_skipped.add(tree.id)
                    self.counts["skipped"] += 1
                return True
        triggered = False
        if st.visible and not st.locked:
            click_left(self.rt, self.adapter, hold_s=0.06)
            triggered = True
        elif fr is not None and callable(getattr(self.rt, "find_text", None)):
            f720_s = normalize_frame_720(fr)
            iroi = scale_roi_720(INTERACT_OCR_ROI, f720_s.shape[1], f720_s.shape[0], anchor="top_right")
            if self.rt.find_text(SHAKE_INTERACT_KEYWORDS, roi=iroi, frame=f720_s) is not None:
                tap_binding(self.adapter, self.interact_bind, 0.05, self.rt.sleep)
                triggered = True
        if triggered:
            self.rt.sleep(0.85)
            if has_bag_full_toast(self.rt, self.rt.capture()):
                self.stop_reason = "bag_full"
                return False
            self._sweep_pickup(tree.id, rem)
            shaken.add(tree.id)
            self.progress["shaken_ids"] = sorted(shaken)
            self.store.save_daily_progress(self.island_id, self.progress)
            self.counts["shaken"] += 1
            if self.cfg.mode == "shake_only":
                self.counts["done"] += 1
                self.counts["fruit_done"] += 1
                assert self.est is not None
                self.est.mark_tree_completed()
        elif self.cfg.mode == "shake_only":
            self.session_skipped.add(tree.id)
            self.counts["skipped"] += 1
        if self.cfg.mode == "shake_only":
            self._restore_top_down_pitch()
        return True

    def _swing_once(self, trunk_box: tuple[int, int, int, int] | None) -> tuple[bool, bool, bool]:
        """执行 1 次完整安全挥斧，返回 `(continue_session, hit, stopped_producing)`。"""
        self.adapter.check()
        before = self._clear_blockers()
        if has_bag_full_toast(self.rt, before):
            self.stop_reason = "bag_full"
            return (False, False, False)
        ok, before = self._try_eat_if_needed(before)
        if not ok:
            return (False, False, False)
        click_left(self.rt, self.adapter, hold_s=0.06)
        self.rt.sleep(0.55)
        after = self.rt.capture()
        if has_bag_full_toast(self.rt, after):
            self.stop_reason = "bag_full"
            return (False, False, False)
        ok, after = self._try_eat_if_needed(after)
        if not ok:
            return (False, False, False)
        f720_a = normalize_frame_720(after) if after is not None else None
        pick_seen = f720_a is not None and self.pickup.detect(f720_a, self.rt) is not None
        fb = detect_chop_hit_feedback(before, after, trunk_box=trunk_box, pickup_hit=pick_seen)
        return (True, bool(fb.hit), has_stop_producing_toast(self.rt, after))

    def _chop_tree(self, tree: TreeObject, rem: list[str]) -> bool:
        assert self.est is not None
        self._publish("chop", status=f"chop:{tree.id}", rem=rem, target_id=tree.id, force=True)
        if not ensure_tool_equipped(self.rt, self.adapter, self.tv, "axe", dismiss_popup_fn=self.dismiss_popup):
            self.stop_reason = "axe_equip_failed"
            return False
        try:
            trunk = self._align_to_trunk(tree)
            anchor_age = float("inf") if self.est.last_anchor_at is None else max(0.0, self.clock() - self.est.last_anchor_at)
            need_missing_reprobe = self.est.sigma_xy >= 6.0 or (callable(getattr(self.rt, "swipe", None)) and anchor_age >= 3.5)
            if trunk is None and need_missing_reprobe:
                if self._reprobe(reason="target_missing"):
                    if math.hypot(self.est.x - tree.x, self.est.y - tree.y) > 55.0 and self._renav_counts.get(tree.id, 0) < 2:
                        self._renav_counts[tree.id] = self._renav_counts.get(tree.id, 0) + 1
                        self.rt.log(f"M 图复核偏离目标树 {tree.id}（dist={math.hypot(self.est.x - tree.x, self.est.y - tree.y):.0f}px），重新导航接近。", detail=True)
                        return True
                trunk = self._align_to_trunk(tree)
            nb_dist = min_neighbor_dist(tree, self.all_trees)
            any_hit, adjust, hits = False, 0, 0
            if trunk is None:
                allow_blind_probe = (not self._tree_ai_ready()) or (tree.id in self._approach_ai_seen)
                if allow_blind_probe and math.hypot(self.est.x - tree.x, self.est.y - tree.y) <= 48.0 and not getattr(self.rt, "stopped", False):
                    # 夜间或近身遮挡未见树干但位姿已靠树：正对树心试挥 1 斧，命中则续砍，空挥则按原规则计 miss/FP。
                    self._turn_by_deg(angle_diff_deg(self.est.yaw_deg, bearing_deg(self.est.x, self.est.y, tree.x, tree.y, metric_field=self.est.field)))
                    cont, p_hit, p_stop = self._swing_once(None)
                    if not cont:
                        return False
                    if p_hit or p_stop:
                        any_hit, hits = True, (self.cfg.hits_per_tree if p_stop else 1)
                        self.est.apply_tree_soft_anchor((tree.approach_x, tree.approach_y), min_neighbor_dist=nb_dist)
                if not any_hit:
                    self.overrides, confirmed = record_runtime_miss(self.overrides, tree.id, confirm_threshold=2)
                    self.store.save_overrides(self.island_id, self.overrides)
                    self.session_skipped.add(tree.id)
                    self.counts["skipped"] += 1
                    if confirmed:
                        self.counts["fp"] += 1
                        self.rt.log(f"树点 {tree.id} 连续 2 次近身未见树干且试挥未命中，已自动写入 runtime_false_positives。")
                    return True

            t_box = None if trunk is None else trunk.bbox
            while hits < self.cfg.hits_per_tree and not getattr(self.rt, "stopped", False):
                cont, s_hit, s_stop = self._swing_once(t_box)
                if not cont:
                    return False
                if s_hit:
                    any_hit, hits = True, hits + 1
                    if hits == 1:
                        self.est.apply_tree_soft_anchor((tree.approach_x, tree.approach_y), min_neighbor_dist=nb_dist)
                elif not any_hit and adjust < 2:
                    adjust += 1
                    re_tk = self._detect_trunk_or_ai(self.rt.capture(), tree_id=tree.id)
                    if re_tk is not None and abs(re_tk.offset_x_norm) > 0.06:
                        t_box = re_tk.bbox
                        self._turn_by_deg(re_tk.offset_x_norm * 26.0)
                    else:
                        self._turn_by_deg(16.0 if adjust == 1 else -32.0)
                    fs = [False]
                    set_forward_hold(self.adapter, self.fwd_bind, True, fs)
                    try:
                        self.rt.sleep(0.16)
                    finally:
                        set_forward_hold(self.adapter, self.fwd_bind, False, fs)
                    self.est.predict_motion(0.16, move_forward=1.0)
                    continue
                else:
                    hits += 1
                if s_stop:
                    break

            self._sweep_pickup(tree.id, rem)
            done = set(self.progress.get("done_ids") or ())
            done.add(tree.id)
            self.progress["done_ids"] = sorted(done)
            self.store.save_daily_progress(self.island_id, self.progress)
            self.counts["done"] += 1
            self.counts["fruit_done" if tree.species == "fruit" else "plain_done"] += 1
            self.est.mark_tree_completed()
            return True
        finally:
            self._restore_top_down_pitch()
