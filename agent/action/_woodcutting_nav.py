"""`woodcutting.py` 的导航/转镜 mixin（M 图纠偏后的路点推进与卡障脱困原语）。

从 `agent/action/woodcutting.py` 逐字迁出以满足单文件 799 行红线；方法体未改，仍操作
`_WoodcuttingRunner` 的同一实例状态（`self.est` / `self.grid` / `self.rt` / `self.adapter`）。
"""
from __future__ import annotations

import math
from typing import Any

from jump_vision import has_jump_prompt
from navigation.map_objects import TreeObject
from navigation.odometry import scene_motion
from navigation.tsp_planner import PlannedSegment
from tool_vision import normalize_frame_720

from ._woodcutting_io import angle_diff_deg, bearing_deg, block_jump_cell_edges, tap_binding


class _WoodcuttingNavMixin:
    """路点导航、按角度转镜与多向脱困；由 `_WoodcuttingRunner` 多继承混入。"""

    def _apply_cam_turn(self, dx_px: int) -> bool:
        """执行水平相对转镜；若窗口瞬时失焦返回 `False`，拉回前台重试一次，严禁更新虚假航向。"""
        step = int(dx_px)
        if step == 0:
            return True
        res = self.cam_fn(self.rt.controller, step, 0)
        if res is False:
            fg = getattr(self.adapter, "foreground", None)
            if callable(fg):
                fg()
                self.rt.sleep(0.03)
                res = self.cam_fn(self.rt.controller, step, 0)
        return res is not False

    def _unstick_maneuver(self, err: float, tree_id: str) -> str:
        """多向视觉验证脱困：前方封 3×3 障区，先试 S 倒车+侧移，若后方也顶障则依次试 A / D / 跳跃。"""
        assert self.est is not None and self.grid is not None
        rad = math.radians(self.est.yaw_deg)
        fx, fy = math.sin(rad), -math.cos(rad)
        rx, ry = math.cos(rad), math.sin(rad)
        for dist_a in (12.0, 20.0):
            for lat_a in (-8.0, 0.0, 8.0):
                px = self.est.x + fx * dist_a + rx * lat_a
                py = self.est.y + fy * dist_a + ry * lat_a
                self.blocked_edges.update(block_jump_cell_edges(self.grid, (self.est.x, self.est.y), (px, py)))

        def _try_dir(bind: Any, dur: float, mf: float, mr: float) -> bool:
            f0 = self._cap720()
            tap_binding(self.adapter, bind, dur, self.rt.sleep)
            f1 = self._cap720()
            moved = (f0 is None or f1 is None or scene_motion(f0, f1) >= 2.0)
            if moved:
                self.est.predict_motion(dur, move_forward=mf, move_right=mr)
            return moved

        side_first = (self.left_bind, -1.0, "A") if err >= 0.0 else (self.right_bind, 1.0, "D")
        side_second = (self.right_bind, 1.0, "D") if err >= 0.0 else (self.left_bind, -1.0, "A")
        escaped_way = "none"
        if _try_dir(self.back_bind, 0.75, -1.0, 0.0):
            escaped_way = "S"
            if _try_dir(side_first[0], 0.65, 0.0, side_first[1]):
                escaped_way = f"S+{side_first[2]}"
        elif _try_dir(side_first[0], 0.80, 0.0, side_first[1]):
            escaped_way = side_first[2]
        elif _try_dir(side_second[0], 0.80, 0.0, side_second[1]):
            escaped_way = side_second[2]
        else:
            tap_binding(self.adapter, self.jump_bind, 0.06, self.rt.sleep)
            if _try_dir(self.fwd_bind, 0.50, 1.0, 0.0):
                escaped_way = "Jump+W"
        self._stall_escapes[tree_id] = self._stall_escapes.get(tree_id, 0) + 1
        self.rt.log(f"卡障自动回退避让（方式={escaped_way}，本树第 {self._stall_escapes[tree_id]} 次），封锁障碍区并重规划。", detail=True)
        return escaped_way

    def _turn_by_deg(self, delta_deg: float, *, max_step_px: int = 240) -> None:
        assert self.est is not None
        was_locked = self.est.camera_locked
        self.est.unlock_camera()
        try:
            dpp = max(0.015, float(self.est.config.deg_per_mouse_px))
            rem = float(delta_deg)
            for _ in range(24):
                if abs(rem) < 3.0 or getattr(self.rt, "stopped", False):
                    break
                step = int(round(max(-max_step_px, min(max_step_px, rem / dpp))))
                if step == 0:
                    break
                if not self._apply_cam_turn(step):
                    break
                _, _, applied = self.est.predict_motion(0.0, dx_mouse=float(step))
                rem -= applied
                self.rt.sleep(0.025)
        finally:
            self.est.lock_camera(was_locked)

    def _navigate_segment(self, seg: PlannedSegment, rem: list[str], target_tree: TreeObject | None = None) -> str:
        assert self.est is not None and self.grid is not None
        wps = seg.path.waypoints
        if not wps:
            return "arrived"
        # 跨树/砍树/扫地拾取/开图后重设 VO 参考帧与预测窗口，避免大角度转镜后旧帧污染首拍。
        self.est.reset_visual_tracking()
        self.est.lock_camera(True)
        res_px = float(max(1, self.grid.resolution_px))
        jump_win = max(20.0, res_px * 3.5)
        max_time, start_t, fwd_state = max(8.0, float(seg.path.total_cost) * 0.45 + 10.0), self.clock(), [False]
        fwd_tick_t: float | None = None
        sprint_started_at: float | None = None
        last_sprinting = False
        walk_s_seg, stall_streak = 0.0, 0
        last_ai_at, ai_checks = -999.0, 0
        arrived = False

        def _flush_fwd(now_t: float) -> None:
            nonlocal fwd_tick_t, walk_s_seg
            if not fwd_state[0] or fwd_tick_t is None:
                return
            dt_f = now_t - fwd_tick_t
            if dt_f <= 0.005:
                return
            dt_c = min(0.60, dt_f)
            sp_age_f = max(0.0, fwd_tick_t - sprint_started_at) if (last_sprinting and sprint_started_at is not None) else None
            self.est.predict_motion(dt_c, move_forward=1.0, sprinting=last_sprinting, sprint_age_s=sp_age_f)
            walk_s_seg += dt_c
            fwd_tick_t = now_t

        def _stop_fwd() -> None:
            nonlocal fwd_tick_t, sprint_started_at, last_sprinting
            _flush_fwd(self.clock())
            self._hold_fwd(False, fwd_state)
            fwd_tick_t = None
            sprint_started_at = None
            last_sprinting = False

        try:
            goal_wp = wps[-1]
            for idx, wp in enumerate(wps):
                is_final_wp = idx == len(wps) - 1
                base_tol = 10.0 if is_final_wp else max(18.0, res_px * 3.0)
                tol = min(base_tol, max(6.5, res_px * 1.2)) if wp.jump else base_tol
                jump_fails, prev_jd = 0, float("inf")
                while not getattr(self.rt, "stopped", False):
                    self.adapter.check()
                    now = self.clock()
                    if now - start_t > max_time:
                        return "timeout"
                    dist = math.hypot(wp.x - self.est.x, wp.y - self.est.y)
                    if dist <= tol:
                        break
                    # 非终点非跳跃中间路点：若已沿路径越过 wp（与下一路点更近或前向投影为正），直接切下一路点防止越点绕圈。
                    if (not is_final_wp) and (not wp.jump) and dist <= 36.0 and (idx + 1) < len(wps):
                        nxt_wp = wps[idx + 1]
                        seg_dx, seg_dy = nxt_wp.x - wp.x, nxt_wp.y - wp.y
                        cur_dx, cur_dy = self.est.x - wp.x, self.est.y - wp.y
                        if (seg_dx * cur_dx + seg_dy * cur_dy) > 0.0 and math.hypot(nxt_wp.x - self.est.x, nxt_wp.y - self.est.y) < math.hypot(seg_dx, seg_dy):
                            break
                    err = angle_diff_deg(self.est.yaw_deg, bearing_deg(self.est.x, self.est.y, wp.x, wp.y, metric_field=self.est.field))
                    # 偏航 >35° 时先松开 W 原地转向对准并重置 VO，避免边撞边甩镜或斜插障碍。
                    if abs(err) > 35.0:
                        _stop_fwd()
                        self.est.unlock_camera()
                        dpp_t = max(0.015, float(self.est.config.deg_per_mouse_px))
                        for _ in range(24):
                            if abs(err) <= 12.0 or getattr(self.rt, "stopped", False):
                                break
                            self.adapter.check()
                            st_px = int(round(max(-240.0, min(240.0, err * 0.90 / dpp_t))))
                            if st_px == 0:
                                break
                            if not self._apply_cam_turn(st_px):
                                break
                            self.est.predict_motion(0.0, dx_mouse=float(st_px))
                            self.rt.sleep(0.025)
                            err = angle_diff_deg(self.est.yaw_deg, bearing_deg(self.est.x, self.est.y, wp.x, wp.y, metric_field=self.est.field))
                        self.est.reset_visual_tracking()
                        self.est.lock_camera(True)
                        continue
                    turn_dyaw = 0.0
                    if abs(err) >= 4.0:
                        dpp = max(0.015, float(self.est.config.deg_per_mouse_px))
                        cand_dx = int(round(max(-240.0, min(240.0, err * 0.75 / dpp))))
                        if cand_dx != 0:
                            # 先按旧航向结算转镜前的 W 步长，再立即更新新航向，消除转镜前后航向错配。
                            _flush_fwd(self.clock())
                            _stop_fwd()
                            self.est.unlock_camera()
                            if self._apply_cam_turn(cand_dx):
                                _, _, turn_dyaw = self.est.predict_motion(0.0, dx_mouse=float(cand_dx))
                            self.est.lock_camera(True)
                    was_fwd = fwd_state[0]
                    self._hold_fwd(True, fwd_state)
                    if not was_fwd or fwd_tick_t is None:
                        fwd_tick_t = self.clock()
                    f720 = self._cap720()
                    sprinting, in_jwin, jumped = False, bool(wp.jump and dist <= jump_win), False
                    if f720 is not None:
                        # 按距终点树的总距离决定冲刺（>110px 才冲刺，近树稳步走），避免因中间路点间距短反复开关 LShift。
                        dist_goal = math.hypot(goal_wp.x - self.est.x, goal_wp.y - self.est.y)
                        want_sp = bool(not wp.jump and abs(err) <= 25.0 and dist_goal > 110.0)
                        self.sprint.sync(self.adapter, f720, want=want_sp, now=now, runtime=self.rt)
                        sprinting = self.sprint.is_active(f720)
                        if (in_jwin or has_jump_prompt(f720)) and self.jumper.try_jump(self.adapter, self.jump_bind, now=now):
                            jumped = in_jwin
                    dt = 0.14
                    self.rt.sleep(dt)
                    post_raw = self.rt.capture()
                    now_post = self.clock()
                    raw_dt = now_post - fwd_tick_t
                    # 实机按真实墙钟累计按住 W 的时间（含截屏/VO/发布开销），离线定常时钟测试回退名义 dt。
                    step_dt = max(0.02, min(0.80, raw_dt)) if raw_dt > 0.005 else dt
                    fwd_tick_t = now_post
                    walk_s_seg += step_dt
                    f720_post = None if post_raw is None else normalize_frame_720(post_raw)
                    if f720_post is not None:
                        sprinting = self.sprint.is_active(f720_post)
                    last_sprinting = sprinting
                    if sprinting:
                        if sprint_started_at is None:
                            sprint_started_at = max(0.0, now_post - step_dt)
                        sp_age = max(0.0, (now_post - step_dt) - sprint_started_at)
                    else:
                        sprint_started_at = None
                        sp_age = None
                    pdx, pdy, _ = self.est.predict_motion(
                        step_dt, move_forward=1.0, sprinting=sprinting, dx_mouse=0.0, sprint_age_s=sp_age,
                    )
                    snap = self.est.observe_visual_frame(f720_post, step_dt, pred_dx=pdx, pred_dy=pdy, pred_dyaw=turn_dyaw)
                    if in_jwin and (jumped or snap.source == "vo_stalled"):
                        post_d = math.hypot(wp.x - self.est.x, wp.y - self.est.y)
                        jump_fails = jump_fails + 1 if (snap.source == "vo_stalled" or post_d >= prev_jd - 4.0) else 0
                        prev_jd = min(prev_jd, post_d)
                        if jump_fails >= 2:
                            self.blocked_edges.update(block_jump_cell_edges(self.grid, (self.est.x, self.est.y), (wp.x, wp.y)))
                            self.rt.log(f"跳跃路点连续失败 2 次，封锁 8 邻接边并重规划 ({wp.x:.0f},{wp.y:.0f})。", detail=True)
                            return "replan"
                    self._publish("navigate", status=f"to:{seg.tree_id}", path=wps[idx:], rem=rem, target_id=seg.tree_id)
                    # 快走到目标树前（20~120px，树冠完整入画）边走边调用 ONNX 核验与近距（<=65px 且同向）视觉伺服。
                    if is_final_wp and self._tree_ai_ready() and post_raw is not None and not in_jwin:
                        dist_t = math.hypot(target_tree.x - self.est.x, target_tree.y - self.est.y) if target_tree is not None else dist
                        if 20.0 <= dist_t <= 120.0 and abs(err) <= 45.0 and (ai_checks == 0 or (now_post - last_ai_at) >= 0.35):
                            last_ai_at = now_post
                            ai_checks += 1
                            assert self.tree_ai is not None
                            ai_cand = self.tree_ai.detect_trunk_candidate(post_raw)
                            if ai_cand is not None:
                                if seg.tree_id not in self._approach_ai_seen:
                                    self.rt.log(
                                        f"接近目标树 {seg.tree_id}（dist={dist_t:.0f}px）：ONNX 视觉确认 {ai_cand.kind}（conf={ai_cand.score:.2f}, off_x={ai_cand.offset_x_norm:+.2f}）。",
                                        detail=True,
                                    )
                                self._approach_ai_seen[seg.tree_id] = ai_cand
                                ai_deg = ai_cand.offset_x_norm * 28.0
                                if dist_t <= 65.0 and abs(ai_cand.offset_x_norm) >= 0.10 and abs(ai_deg - err) <= 25.0:
                                    dpp_v = max(0.015, float(self.est.config.deg_per_mouse_px))
                                    vis_dx = int(round(max(-240.0, min(240.0, ai_deg / dpp_v))))
                                    if vis_dx != 0:
                                        _flush_fwd(self.clock())
                                        _stop_fwd()
                                        self.est.unlock_camera()
                                        if self._apply_cam_turn(vis_dx):
                                            self.est.predict_motion(0.0, dx_mouse=float(vis_dx))
                                        self.est.lock_camera(True)
                            elif seg.tree_id not in self._approach_ai_seen and ai_checks >= 2 and dist_t <= 55.0 and abs(err) <= 30.0:
                                _stop_fwd()
                                if not self._camera_pitched_up:
                                    if self.cam_fn(self.rt.controller, 0, -180) is not False:
                                        self._camera_pitched_up = True
                                    self.rt.sleep(0.08)
                                ai_up = self.tree_ai.detect_trunk_candidate(self.rt.capture())
                                if ai_up is not None:
                                    self._approach_ai_seen[seg.tree_id] = ai_up
                                    self.rt.log(
                                        f"抬镜 ONNX 视觉确认 {seg.tree_id} 为 {ai_up.kind}（conf={ai_up.score:.2f}），对准继续接近。",
                                        detail=True,
                                    )
                                    self._turn_by_deg(ai_up.offset_x_norm * 24.0)
                                else:
                                    a_age = float("inf") if self.est.last_anchor_at is None else max(0.0, self.clock() - self.est.last_anchor_at)
                                    need_fp_reprobe = not (a_age < 1.2 and self.est.sigma_xy < 5.0)
                                    if callable(getattr(self.rt, "swipe", None)) and need_fp_reprobe and self._reprobe(reason="ai_tree_missing"):
                                        real_d = math.hypot(target_tree.x - self.est.x, target_tree.y - self.est.y) if target_tree is not None else 0.0
                                        if real_d > 45.0:
                                            self._restore_top_down_pitch()
                                            return "replan"
                                    self._restore_top_down_pitch()
                                    self.rt.log(f"ONNX 视觉核验目标树 {seg.tree_id} 不存在（接近中段与抬镜复检均无树），提前跳过。")
                                    return "false_positive"
                    stall_streak = (stall_streak + 1) if (snap.source == "vo_stalled" and abs(turn_dyaw) < 8.0) else 0
                    is_hard_stall = stall_streak >= 2
                    # 开局首段直走 ~2.0s 后主动快检一次 M 图，校准位置与稳态移速（受侧滑护栏保护不污染相机航向）。
                    need_startup_check = (
                        (not self._startup_verified) and walk_s_seg >= 2.0 and self.est.sigma_xy >= 6.0
                        and not in_jwin and callable(getattr(self.rt, "swipe", None))
                    )
                    dec = self.est.should_reprobe_map(now_sec=self.clock(), hard_stalled=is_hard_stall)
                    if need_startup_check or dec.should_reprobe:
                        _stop_fwd()
                        reason = "startup_verify" if (need_startup_check and not dec.should_reprobe) else dec.reason
                        if need_startup_check:
                            self._startup_verified = True
                        if is_hard_stall:
                            self._unstick_maneuver(err, seg.tree_id)
                            if self._stall_escapes.get(seg.tree_id, 0) >= 3:
                                self.rt.log(f"目标树 {seg.tree_id} 连续 3 次卡障脱困未通，本轮跳过以免死卡。")
                                return "timeout"
                        # 倒车/侧移后身体转向但相机未转，传 preserve_camera_yaw=True 仅校位置不拿背身橙箭头污染镜头朝向！
                        reprobed = self._reprobe(reason=reason, preserve_camera_yaw=is_hard_stall)
                        if is_hard_stall:
                            self._turn_by_deg(95.0 if err >= 0.0 else -95.0)
                        if reprobed:
                            return "replan"
                if getattr(self.rt, "stopped", False):
                    return "stopped"
            arrived = True
            return "arrived"
        finally:
            _stop_fwd()
            self.est.unlock_camera()
            if not arrived:
                self._restore_top_down_pitch()
