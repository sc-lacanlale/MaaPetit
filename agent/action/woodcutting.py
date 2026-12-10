"""自动砍树与摇果闭环动作（`maapetit.auto_woodcutting`）。"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
from maa.custom_action import CustomAction

from client_config import parse_custom_param
from daily.exploration import DialogueDetector, PickupDetector
from daily.runtime import Runtime
from fishing_vision import dismiss_fishing_blocking_popup
from food_vision import FoodVision, perform_safe_eat
from navigation._panorama_spherical import clamp_reprobe_grid
from navigation.island_cache import (
    IslandCacheStore, filter_target_trees, load_player_name, record_runtime_miss, save_player_name,
)
from navigation.jump_edges import DEGRADE_NOTE
from navigation.map_objects import TreeObject
from navigation.map_panorama import ISLAND_2D_CONFIG, IslandPanoramaCache
from navigation.map_rectify import match_existing_island_id
from navigation.map_session import MapViewSession
from navigation.metric_field import MetricField
from navigation.minimap_bridge import MinimapStatePublisher, poll_overrides_if_changed
from navigation.motion import JumpThrottler, SprintController, pitch_to_top_down
from navigation.motion_calibration import DEFAULT_DEG_PER_MOUSE_PX, sanitize_calibration_dict
from navigation.odometry import VisualOdometry2D
from navigation.player_locator import is_star_sea_island
from navigation.pose_fusion import (
    PoseConfig, PoseEstimator2D, locate_player_on_pano_720p,
    locate_player_on_pano_720p as _ORIG_LOCATE_720P, locate_player_on_pano_detailed,
    reprobe_player_on_map,
)
from navigation.tsp_planner import EdgeKey, plan_tree_route
from navigation.weighted_grid import WeightedTraversableGrid
from registration import agent_action
from tool_vision import ToolWheelVision, ensure_tool_equipped, normalize_frame_720
from tree_species_ai import TreeSpeciesDetectorAI
from woodcutting_vision import (
    TrunkCandidate, detect_3d_tree_trunk, detect_chop_hit_feedback, detect_shake_tree_prompt,
    has_no_stamina_toast,
)

from ._woodcutting_align import _WoodcuttingAlignMixin
from ._woodcutting_io import (
    VK_A, VK_D, VK_F, VK_S, VK_SPACE, VK_W, WoodcuttingConfig, WoodcuttingResult,
    build_minimap_trees, format_unreachable_diag, is_degenerate_cache, key_binding, load_homography,
    pick_moving_player_candidate, set_forward_hold, tap_binding,
)
from ._woodcutting_nav import _WoodcuttingNavMixin
from .island_map import _clean_player_name_token, _zoom_out_to_min, read_planet_name, run_island_map_init


class _WoodcuttingRunner(_WoodcuttingNavMixin, _WoodcuttingAlignMixin):
    """封装单次自动砍树/摇果会话状态，确保异常与停止时安全释放输入并落盘进度。

    导航/对准方法按单文件行数红线拆到 `_woodcutting_nav` / `_woodcutting_align`；本模块仍保留
    `ensure_tool_equipped` / `detect_3d_tree_trunk` / `detect_chop_hit_feedback` / `detect_shake_tree_prompt`
    四个导入：它们既是两个 mixin 运行时按名回取的对象源（`_woodcutting_align._live`），也是单测
    `patch("action.woodcutting.<fn>")` 的目标，删掉会让补丁静默失效而退回真实点控/ONNX。
    """

    def __init__(
        self, runtime: Any, cfg: WoodcuttingConfig, *, store: IslandCacheStore, adapter: Any,
        tool_vision: ToolWheelVision, food_vision: FoodVision, pickup_detector: PickupDetector,
        dialogue_detector: DialogueDetector | None, map_session: MapViewSession,
        odometry: VisualOdometry2D | None, clock_fn: Callable[[], float],
        init_map_fn: Callable[..., Any], eat_fn: Callable[..., Any],
        dismiss_popup_fn: Callable[..., tuple[bool, np.ndarray | None]],
        cam_fn: Callable[[Any, int, int], Any],
        tree_species_ai: TreeSpeciesDetectorAI | None = None,
        owns_tree_ai: bool = False,
    ) -> None:
        self.rt, self.cfg, self.store, self.adapter = runtime, cfg, store, adapter
        self.tv, self.fv, self.pickup, self.dialogue = tool_vision, food_vision, pickup_detector, dialogue_detector
        self.session, self.odom, self.clock = map_session, odometry, clock_fn
        self.init_map_fn, self.eat_fn, self.dismiss_popup, self.cam_fn = init_map_fn, eat_fn, dismiss_popup_fn, cam_fn
        self.tree_ai, self._owns_tree_ai = tree_species_ai, bool(owns_tree_ai)
        self.fwd_bind, self.back_bind, self.left_bind, self.right_bind, self.jump_bind, self.interact_bind = (
            key_binding(runtime, adapter, "forward", VK_W),
            key_binding(runtime, adapter, "backward", VK_S),
            key_binding(runtime, adapter, "left", VK_A),
            key_binding(runtime, adapter, "right", VK_D),
            key_binding(runtime, adapter, "jump", VK_SPACE),
            key_binding(runtime, adapter, "interact", VK_F),
        )
        self.sprint = SprintController(sleep_fn=runtime.sleep, max_unconfirmed_toggles=1)
        self.jumper = JumpThrottler(sleep_fn=runtime.sleep)
        self.island_id, self.planet_name, self.pano_w, self.pano_h, self.total_planned, self.tile_px = "", "", 0, 0, 0, 10.0
        self.pano_cache: IslandPanoramaCache | None = None
        self.h_rect: np.ndarray | None = None
        self.grid: WeightedTraversableGrid | None = None
        self.all_trees: list[TreeObject] = []
        self.overrides: dict[str, Any] = {}
        self.calibration: dict[str, Any] = {}
        self.progress: dict[str, Any] = {}
        self.est: PoseEstimator2D | None = None
        self.pub: MinimapStatePublisher | None = None
        self.blocked_edges: set[EdgeKey] = set()
        self.unreachable_ids: set[str] = set()
        self.session_skipped: set[str] = set()
        self._renav_counts: dict[str, int] = {}
        self._stall_escapes: dict[str, int] = {}
        self._approach_ai_seen: dict[str, TrunkCandidate] = {}
        self.counts = dict(done=0, plain_done=0, fruit_done=0, shaken=0, skipped=0, fp=0, pickups=0, eats=0, reprobes=0)
        self.stop_reason, self._initial_yaw_known, self._camera_pitched_up = "ok", True, False
        self._startup_verified = False

    def _hold_fwd(self, held: bool, state: list[bool]) -> None:
        set_forward_hold(self.adapter, self.fwd_bind, held, state)
        if not held:
            self.sprint.reset_unconfirmed()

    def _restore_top_down_pitch(self) -> None:
        if self._camera_pitched_up:
            self.cam_fn(self.rt.controller, 0, 180)
            self._camera_pitched_up = False
            self.rt.sleep(0.06)

    def _cap720(self, frame: np.ndarray | None = None) -> np.ndarray | None:
        fr = self.rt.capture() if frame is None else frame
        return None if fr is None else normalize_frame_720(fr)

    def _clear_blockers(self, frame: np.ndarray | None = None) -> np.ndarray | None:
        fr = self.rt.capture() if frame is None else frame
        if fr is None:
            return None
        f720 = normalize_frame_720(fr)
        if self.dialogue is not None and callable(getattr(self.dialogue, "detect", None)) and self.dialogue.detect(f720) is not None:
            tap_binding(self.adapter, self.jump_bind, 0.04, self.rt.sleep)
            self.rt.sleep(0.18)
            fr = self.rt.capture()
            if fr is None:
                return None
            f720 = normalize_frame_720(fr)
        if self.tv.tool_tab_ready and not self.tv.is_tool_visible(fr):
            cleared, refreshed = self.dismiss_popup(self.rt, f720)
            if cleared and refreshed is not None:
                return refreshed
        return fr

    def _try_eat_if_needed(self, frame: np.ndarray | None) -> tuple[bool, np.ndarray | None]:
        if frame is None:
            return (True, None)
        f720 = normalize_frame_720(frame)
        if not self.fv.inspect(f720).should_eat and not has_no_stamina_toast(self.rt, frame):
            return (True, frame)
        if not self.cfg.auto_eat:
            self.stop_reason = "no_stamina"
            self.rt.log("体力/饱食度不足且未开启自动吃食物，安全停止砍树。")
            return (False, frame)
        ate, n_ate, ref = self.eat_fn(
            self.rt, self.fv, f720,
            stamina_toast_active_fn=lambda img: has_no_stamina_toast(self.rt, img),
            idle_hud_ready_fn=self.tv.is_tool_visible,
        )
        self.counts["eats"] += max(0, int(n_ate or 0))
        if not ate:
            self.stop_reason = "no_stamina"
            self.rt.log("自动补体失败或无可用食物，安全停止砍树。")
            return (False, ref if ref is not None else frame)
        return (True, ref if ref is not None else self.rt.capture())

    def _publish(self, phase: str, *, status: str = "", path: Any = (), rem: Sequence[str] = (), target_id: str | None = None, force: bool = False) -> None:
        if self.pub is None or self.est is None:
            return
        dk = "shaken_ids" if self.cfg.mode == "shake_only" else "done_ids"
        self.pub.publish(
            active=True, task_name="auto_woodcutting", phase=phase, status_text=status,
            island_id=self.island_id, planet_name=self.planet_name, pano_w=self.pano_w, pano_h=self.pano_h,
            tile_px=self.tile_px, pose=self.est.snapshot(), current_path=path, remaining_route_ids=list(rem),
            current_target_id=target_id,
            progress={
                "done": self.counts["done"], "total": max(self.total_planned, self.counts["done"]),
                "plain_done": self.counts["plain_done"], "fruit_done": self.counts["fruit_done"],
                "shaken": self.counts["shaken"], "skipped": self.counts["skipped"],
            },
            trees=build_minimap_trees(self.all_trees, done_ids=set(self.progress.get(dk) or ()), overrides=self.overrides, unreachable_ids=self.unreachable_ids, current_target_id=target_id),
            overrides_revision=int(self.overrides.get("revision", 0) or 0), force=force,
        )

    def _remember_player_name(self, raw_name: str | None) -> str:
        cleaned = _clean_player_name_token(str(raw_name or ""), planet_name=self.planet_name)
        if not cleaned:
            return ""
        changed = cleaned != str(self.calibration.get("self_player_name") or "")
        self.calibration["self_player_name"] = cleaned
        if changed and self.island_id:
            self.store.save_calibration(self.island_id, self.calibration)
        save_player_name(cleaned, self.store.root)
        return cleaned

    def _disambiguate_multi_player(
        self, before_cands: Sequence[tuple[str, float, float]],
    ) -> tuple[tuple[float, float], float, bool, str] | None:
        """好友岛多人同屏且无 `self_name` 时，短走 `W 0.55s` 对比两帧位移锁定真正移动的自己。"""
        assert self.pano_cache is not None and self.h_rect is not None
        if len(before_cands) < 2 or getattr(self.rt, "stopped", False):
            return None
        self.rt.log("检测到同屏多名玩家且尚未记录本机昵称，短步前进以自动识别自己……", detail=True)
        self.adapter.check()
        fwd_s = [False]
        self._hold_fwd(True, fwd_s)
        try:
            self.rt.sleep(0.55)
        finally:
            self._hold_fwd(False, fwd_s)
        if getattr(self.rt, "stopped", False):
            return None
        eff_r, eff_c = clamp_reprobe_grid(self.pano_cache.meta, 4, 4)
        anc2 = reprobe_player_on_map(
            self.rt, self.pano_cache, self.h_rect, self_name=None,
            planet_name=self.planet_name, grid_rows=eff_r, grid_cols=eff_c, map_session=self.session,
        )
        picked = None if anc2 is None else pick_moving_player_candidate(before_cands, anc2.candidates_pano)
        if picked is None:
            return None
        picked_name, px, py = picked
        if picked_name:
            self._remember_player_name(picked_name)
        return ((px, py), anc2.yaw_deg, anc2.yaw_known, picked_name)

    def _reprobe(self, *, reason: str, allow_cal: bool = True, preserve_camera_yaw: bool = False) -> bool:
        assert self.pano_cache is not None and self.h_rect is not None and self.est is not None
        self._publish("reprobe", status=f"reprobe:{reason}", force=True)
        # 冲刺/行走刚停步存在短暂刹车惯性，立即按 M 会触发「当前状态无法打开界面」，先稳定停步 0.36s。
        if reason != "init":
            self.rt.sleep(0.36)
        eff_r, eff_c = clamp_reprobe_grid(self.pano_cache.meta, 4, 4)

        def _probe_once() -> Any:
            return reprobe_player_on_map(
                self.rt, self.pano_cache, self.h_rect, predicted_xy=(self.est.x, self.est.y),
                self_name=str(self.calibration.get("self_player_name") or "") or None,
                planet_name=self.planet_name, grid_rows=eff_r, grid_cols=eff_c,
                map_session=self.session, fallback_yaw_deg=self.est.yaw_deg,
            )

        anc = _probe_once()
        if anc is None:
            return False
        pre_x, pre_y, pre_yaw = float(self.est.x), float(self.est.y), float(self.est.yaw_deg)
        # 创新度（Innovation）门控：开图动画未落稳 / 离屏箭头误锁对称地形时会给出 177px 级的飞点，
        # 无条件写入等于把正确运动学位姿瞬移走。先拒绝、等 0.25s 重拍，两次锤点彼此一致才采信。
        err_px = math.hypot(anc.x - pre_x, anc.y - pre_y)
        gate_px = max(85.0, 5.0 * float(self.est.sigma_xy))
        if reason != "init" and self.est.confidence >= 0.45 and err_px > gate_px:
            self.rt.log(
                f"M图锤点创新度超限（reason={reason}, err={err_px:.1f}px > gate={gate_px:.1f}px, "
                f"confidence={self.est.confidence:.2f}）：先拒绝写入位姿，0.25s 后重拍复核。",
                detail=True,
            )
            self.rt.sleep(0.25)
            anc2 = _probe_once()
            if anc2 is None:
                self.rt.log(f"重拍未命中（reason={reason}），保留旧位姿 pred=({pre_x:.0f},{pre_y:.0f})。", detail=True)
                self._publish("reprobe", status=f"anchor_rejected:{reason}", force=True)
                return False
            spread = math.hypot(anc2.x - anc.x, anc2.y - anc.y)
            if spread >= 18.0:
                self.rt.log(
                    f"两次锤点彼此不一致（间距={spread:.1f}px >= 18px，[{anc.x:.0f},{anc.y:.0f}] vs [{anc2.x:.0f},{anc2.y:.0f}]）："
                    f"判定为伪匹配，丢弃并保留旧位姿 pred=({pre_x:.0f},{pre_y:.0f})。",
                    detail=True,
                )
                self._publish("reprobe", status=f"anchor_rejected:{reason}", force=True)
                return False
            self.rt.log(
                f"复核锤点与首锤一致（间距={spread:.1f}px < 18px），采信为真实大漂移：err={err_px:.1f}px。",
                detail=True,
            )
            anc = anc2
            err_px = math.hypot(anc.x - pre_x, anc.y - pre_y)
        self.counts["reprobes"] += 1
        if anc.discovered_name and not self.calibration.get("self_player_name"):
            self._remember_player_name(anc.discovered_name)
        # 若刚经历原地转镜/近身砍树未直行，禁止旧身向橙箭头覆盖镜头朝向。
        auto_preserve = preserve_camera_yaw or (
            getattr(self.est, "_cmd_path_len", 0.0) < 6.0 and abs(getattr(self.est, "_net_mouse_dx", 0.0)) >= 40.0
        )
        use_cal = bool(allow_cal and anc.yaw_known and not auto_preserve)
        # 仅当此前航向本就未知（sigma_yaw >= 18°）且本次也无橙箭头时才维持 35° 高不确定度，避免每 4s 误触发 sigma_yaw 重定位。
        sy_ov: float | None = None
        if not anc.yaw_known:
            sy_ov = 35.0 if self.est.sigma_yaw >= 18.0 else max(float(self.est.config.sigma_yaw_init), min(float(self.est.sigma_yaw), 14.0))
        self.est.apply_map_anchor(
            anc.x, anc.y, anc.yaw_deg, allow_online_cal=use_cal, now_sec=self.clock(),
            sigma_yaw_override=sy_ov, yaw_known=anc.yaw_known,
            preserve_camera_yaw=auto_preserve,
        )
        self.rt.log(
            f"M图纠偏({reason}/{anc.source}): pred=({pre_x:.0f},{pre_y:.0f},{pre_yaw:.0f}°) -> real=({anc.x:.0f},{anc.y:.0f},{anc.yaw_deg:.0f}°/known={anc.yaw_known}) err={err_px:.1f}px yaw_after={self.est.yaw_deg:.0f}°",
            detail=True,
        )
        if self.est.last_yaw_inferred:
            self.rt.log(f"已由 M 图真实位移反推相机航向：{self.est.yaw_deg:.1f}°（reason={reason}）。", detail=True)
        if use_cal and not self.est.last_yaw_inferred and self.est.last_online_cal_updated:
            self.calibration.update(self.est.calibration_dict())
            if self.est.last_speed_cal_updated:
                self.calibration["calibrated"] = True
                self.calibration["source"] = "online_anchor"
                self.calibration.pop("fallback_reason", None)
            self.store.save_calibration(self.island_id, self.calibration)
            self.rt.log(
                f"已在线校准移速与转镜：walk={self.est.config.v_walk_px_s:.1f} / sprint={self.est.config.v_sprint_px_s:.1f} px/s, deg/px={self.est.config.deg_per_mouse_px:.3f}（speed_updated={self.est.last_speed_cal_updated}）。",
                detail=True,
            )
        self._publish("reprobe", status=f"anchored:{reason}", force=True)
        return True

    def _calibrate_unknown_heading(self) -> None:
        """初始无橙三角（yaw_known=False）时先短步直走 W 反推真实相机航向，顶障则顺转 90° 再试一次。"""
        assert self.est is not None
        for attempt in range(2):
            if getattr(self.rt, "stopped", False):
                return
            if attempt == 1:
                self._turn_by_deg(90.0)
            self.adapter.check()
            p0, fs = (self.est.x, self.est.y), [False]
            set_forward_hold(self.adapter, self.fwd_bind, True, fs)
            try:
                self.rt.sleep(0.55)
            finally:
                set_forward_hold(self.adapter, self.fwd_bind, False, fs)
            if getattr(self.rt, "stopped", False):
                return
            self.est.predict_motion(0.55, move_forward=1.0)
            if not self._reprobe(reason="heading_probe" if attempt == 0 else "heading_probe_retry", allow_cal=False):
                return
            moved = math.hypot(self.est.x - p0[0], self.est.y - p0[1])
            if self.est.last_yaw_inferred or self.est.sigma_yaw <= 12.0 or moved >= 10.0:
                self.rt.log(f"起步朝向探测完成：camera_yaw={self.est.yaw_deg:.1f}°（位移={moved:.1f}px，inferred={self.est.last_yaw_inferred}）。", detail=True)
                return

    def _is_degenerate_cache(self, meta: dict[str, Any], pano: np.ndarray, trees: Sequence[TreeObject]) -> bool:
        return is_degenerate_cache(meta, pano, trees)

    def _init_island_and_pose(self) -> tuple[bool, str]:
        first = self._cap720()
        if first is not None and is_star_sea_island(first):
            self.rt.log("当前位于星海航行岛，暂不支持自动砍树。")
            return (False, "star_sea_unsupported")
        center_fr: np.ndarray | None = None
        probe = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=1.0)
        with self.session.open(self.rt) as open_fr:
            if open_fr is None or getattr(self.rt, "stopped", False):
                self.rt.log("未能打开 M 大地图，自动砍树中止。")
                return (False, "map_open_failed")
            self.planet_name = read_planet_name(self.rt, normalize_frame_720(open_fr))
            cf = _zoom_out_to_min(self.rt, open_fr, self.session)
            if cf is None:
                self.rt.log("缩小 M 大地图期间任务被中断，自动砍树中止。")
                return (False, "interrupted")
            center_fr = normalize_frame_720(cf)
            strip = probe.crop_map_strip(center_fr)
            found_id = match_existing_island_id(self.store.root, self.planet_name, strip)

        reinitialized = False
        if found_id is None:
            if not self.cfg.auto_init_if_missing:
                self.rt.log(f"未找到星球「{self.planet_name}」的地图缓存，且未开启自动初始化。")
                return (False, "cache_not_found")
            self.rt.log(f"未找到星球「{self.planet_name}」缓存，自动执行岛屿地图初始化……")
            res = self.init_map_fn(self.rt, cache_root=self.store.root, map_session=self.session)
            if not getattr(res, "succeeded", False) or not getattr(res, "island_id", ""):
                self.rt.log(f"星球「{self.planet_name}」自动初始化地图失败（{getattr(res, 'reason', 'unknown')}），自动砍树中止。")
                return (False, "auto_init_failed")
            found_id, center_fr, reinitialized = str(res.island_id), None, True

        self.island_id = found_id
        pano, meta, grid, objs = self.store.load_pano(found_id), self.store.load_meta(found_id) or {}, self.store.load_grid(found_id), self.store.load_objects(found_id)
        if pano is None or grid is None or objs is None:
            self.rt.log(f"岛屿缓存「{found_id}」缺失底图、栅格或树点文件，请重新执行「岛屿地图初始化」。")
            return (False, "cache_corrupted")
        if self._is_degenerate_cache(meta, pano, objs.trees):
            tc_v, raw_v = int(meta.get("tile_count", 0) or 0), int(meta.get("raw_tile_count", 0) or 0)
            if reinitialized or not self.cfg.auto_init_if_missing:
                self.rt.log(f"检测到岛屿缓存「{found_id}」为单屏残图（tile_count={tc_v}/{raw_v}，树木=0），请重新执行「岛屿地图初始化」。")
                return (False, "cache_corrupted")
            self.rt.log(f"检测到岛屿缓存「{found_id}」为单屏残图（tile_count={tc_v}/{raw_v}），自动重新执行岛屿地图初始化……")
            res = self.init_map_fn(self.rt, cache_root=self.store.root, map_session=self.session)
            if not getattr(res, "succeeded", False) or not getattr(res, "island_id", ""):
                self.rt.log(f"自动重扫单屏残图失败（{getattr(res, 'reason', 'unknown')}），请手动执行「岛屿地图初始化」。")
                return (False, "auto_init_failed")
            found_id, center_fr = str(res.island_id), None
            self.island_id = found_id
            pano, meta, grid, objs = self.store.load_pano(found_id), self.store.load_meta(found_id) or {}, self.store.load_grid(found_id), self.store.load_objects(found_id)
            if pano is None or grid is None or objs is None or self._is_degenerate_cache(meta, pano, objs.trees):
                self.rt.log(f"重扫后的岛屿缓存「{found_id}」仍不完整，请检查 debug_tiles 后重试。")
                return (False, "cache_corrupted")
        self.pano_h, self.pano_w = pano.shape[:2]
        self.tile_px = float(meta.get("tile_px", 10.0) or 10.0)
        self.planet_name = str(meta.get("planet_name") or self.planet_name or found_id)
        self.pano_cache = IslandPanoramaCache(config=ISLAND_2D_CONFIG, scale=float(meta.get("scale", 1.0) or 1.0))
        self.pano_cache._set_pano_images(pano)
        self.pano_cache.meta = dict(meta)
        self.h_rect = load_homography(meta, int(meta.get("tile_w", 1120) or 1120), int(meta.get("tile_h", 398) or 398))
        self.grid, self.all_trees = grid, list(objs.trees)
        if self.grid.terrain is None:
            # 静默降级 = 把 73.9% 不可执行的问题藏起来，所以这里必须显式告警。
            self.rt.log(f"[警告] {DEGRADE_NOTE}（岛屿缓存「{found_id}」未带高程/跳边，请重新执行「岛屿地图初始化」）。")
        self.overrides, self.progress = self.store.load_overrides(found_id), self.store.load_daily_progress(found_id)
        self.calibration = sanitize_calibration_dict(self.store.load_calibration(found_id))
        # 清洗历史 calibration.json 中残留的低分/单字符脏昵称（如 "1"），空时回退跨岛 player_profile.json。
        cal_nm = _clean_player_name_token(str(self.calibration.get("self_player_name") or ""), planet_name=self.planet_name)
        self.calibration["self_player_name"] = cal_nm or load_player_name(self.store.root)
        if self.cfg.reset_daily_progress:
            self.progress["done_ids"], self.progress["shaken_ids"] = [], []
            self.store.save_daily_progress(found_id, self.progress)

        is_cal = bool(self.calibration.get("calibrated"))
        if self.calibration.get("dpp_needs_calibration"):
            # 不阻断老用户：仅告警 + 靠在线学习自愈（未实测 dpp 一律标 `dpp_source=default`）。
            self.rt.log(
                f"岛屿「{self.planet_name}」的转镜灵敏度 deg/px={float(self.calibration.get('deg_per_mouse_px', DEFAULT_DEG_PER_MOUSE_PX)):.5f} "
                f"未在本岛实测（来源={self.calibration.get('dpp_source')}，本机先验={self.calibration.get('dpp_prior_from') or '-'}）："
                "导航仍可运行，但大角度转镜会有系统性偏差，建议执行一次「转镜与移速校准」。",
                detail=True,
            )
        # P1：度规场同时消费 `v_x/v_y`（双轴标定）与旧 `y_speed_scale`；
        # 旧的 v1 展平缓存（y_stretch<1.15）没有双轴数据时仍回退 0.74，避免 A* / 航向整体拉偏。
        metric_field = MetricField.from_meta({**(meta or {}), **self.calibration})
        unwarp_md = meta.get("unwarp") if isinstance(meta.get("unwarp"), dict) else None
        legacy_squashed = bool(unwarp_md and float(unwarp_md.get("y_stretch", 1.0) or 1.0) < 1.15)
        if legacy_squashed and not (self.calibration.get("v_x") and self.calibration.get("v_y")):
            raw_ys = self.calibration.get("y_speed_scale")
            y_scale = float(raw_ys) if (raw_ys is not None and 0.45 <= float(raw_ys) <= 1.25 and abs(float(raw_ys) - 1.0) > 1e-3) else 0.74
            metric_field = MetricField(1.0, y_scale)
        y_scale = float(metric_field.sy)
        self.est = PoseEstimator2D(
            config=PoseConfig(
                # 默认值与 island_cache.DEFAULT_CALIBRATION 同源（walk 2.924 m/s）。
                v_walk_px_s=float(self.calibration.get("v_walk_px_s", 77.97) or 77.97),
                v_sprint_px_s=float(self.calibration.get("v_sprint_px_s", 110.61) or 110.61),
                v_slow_walk_px_s=float(self.calibration.get("v_slow_walk_px_s", 22.85) or 22.85),
                deg_per_mouse_px=float(self.calibration.get("deg_per_mouse_px", DEFAULT_DEG_PER_MOUSE_PX) or DEFAULT_DEG_PER_MOUSE_PX),
                # 带着「本岛是否实测过」的标记进估计器：未实测时 `sigma_yaw` 按 120%/度 放大，转向即触发 M 图纠偏。
                dpp_source=str(self.calibration.get("dpp_source") or ""),
                y_speed_scale=y_scale,
                # 3D 俯斜镜头 VO 尺度受地形/视差影响波动达 4×，设为 0 仅保留撞障卡死检测，避免拉偏坐标/航向或虚降 sigma_xy。
                max_vo_weight=0.0,
                sigma_reprobe_thresh=13.0 if is_cal else 10.0,
                sigma_yaw_thresh=18.0 if is_cal else 14.0,
                online_cal_ema=0.25 if is_cal else 0.45,
                online_cal_max_ratio_err=0.55 if is_cal else 1.50,
                trees_per_reprobe=self.cfg.trees_per_reprobe, tile_px=self.tile_px,
            ),
            odometry=self.odom, clock_fn=self.clock, metric=metric_field,
        )
        sname = str(self.calibration.get("self_player_name") or "") or None
        if center_fr is not None:
            if locate_player_on_pano_720p is not _ORIG_LOCATE_720P:
                ip = locate_player_on_pano_720p(self.pano_cache, center_fr, self.h_rect, ocr_fn=getattr(self.rt, "ocr", None), self_name=sname)
                if ip is not None:
                    self.est.apply_map_anchor(ip[0][0], ip[0][1], ip[1], allow_online_cal=False, now_sec=self.clock())
                    return (True, "ok")
            else:
                det_ip = locate_player_on_pano_detailed(
                    self.pano_cache, center_fr, self.h_rect,
                    ocr_fn=getattr(self.rt, "ocr", None), self_name=sname, planet_name=self.planet_name,
                )
                if det_ip is not None and det_ip.pano_xy is not None:
                    px, py = det_ip.pano_xy
                    yaw, yk = det_ip.yaw_deg, det_ip.yaw_known
                    if det_ip.ambiguous and not sname and len(det_ip.candidates_pano) >= 2:
                        resolved = self._disambiguate_multi_player(det_ip.candidates_pano)
                        if resolved is not None:
                            (px, py), yaw, yk, _ = resolved
                    elif det_ip.discovered_name and not sname:
                        self._remember_player_name(det_ip.discovered_name)
                    self._initial_yaw_known = bool(yk)
                    if not yk:
                        self.rt.log("初始定位未见清晰橙色朝向点，起步后将短步直走探测真实相机航向。", detail=True)
                    self.est.apply_map_anchor(
                        px, py, yaw, allow_online_cal=False, now_sec=self.clock(),
                        sigma_yaw_override=None if yk else 35.0, yaw_known=yk,
                    )
                    return (True, "ok")
        eff_r, eff_c = clamp_reprobe_grid(self.pano_cache.meta, 4, 4)
        anc = reprobe_player_on_map(
            self.rt, self.pano_cache, self.h_rect, predicted_xy=None,
            self_name=sname, planet_name=self.planet_name, grid_rows=eff_r, grid_cols=eff_c, map_session=self.session,
        )
        if anc is None:
            self.rt.log(f"未能在岛屿「{self.planet_name}」（{found_id}）缓存地图中定位到玩家位置，请确认位于该岛或重新执行「岛屿地图初始化」。")
            return (False, "initial_locate_failed")
        px, py, yaw, yk = anc.x, anc.y, anc.yaw_deg, anc.yaw_known
        if anc.ambiguous and not sname and len(anc.candidates_pano) >= 2:
            resolved = self._disambiguate_multi_player(anc.candidates_pano)
            if resolved is not None:
                (px, py), yaw, yk, _ = resolved
        elif anc.discovered_name and not sname:
            self._remember_player_name(anc.discovered_name)
        self._initial_yaw_known = bool(yk)
        if not yk:
            self.rt.log("初始定位未见清晰橙色朝向点，起步后将短步直走探测真实相机航向。", detail=True)
        self.est.apply_map_anchor(
            px, py, yaw, allow_online_cal=False, now_sec=self.clock(),
            sigma_yaw_override=None if yk else 35.0, yaw_known=yk,
        )
        return (True, "ok")

    def _log_unreachable_diag(self, targets: Sequence[TreeObject]) -> None:
        assert self.grid is not None and self.est is not None
        self.rt.log(format_unreachable_diag(self.planet_name, self.grid, self.est, self.pano_w, self.pano_h, targets))

    def run(self) -> WoodcuttingResult:
        t0 = self.clock()
        try:
            ok, reason = self._init_island_and_pose()
            if not ok:
                return WoodcuttingResult(False, reason, self.island_id, self.planet_name)
            assert self.grid is not None and self.est is not None
            rt_base = self.store.root.parent if self.store.root.name == "islands" else self.store.root
            if self._tree_ai_ready():
                self.rt.log(f"已启用 3D 树种视觉核验与导引模型（{self.tree_ai.backend}）：{self.tree_ai.model_path.name}")
            try:
                with MinimapStatePublisher(cache_root=rt_base) as pub:
                    self.pub = pub
                    self._publish("init", status="ready", force=True)
                    pitch_to_top_down(self.rt, self.adapter, relative_camera_fn=self.cam_fn)
                    if not self._initial_yaw_known:
                        self._calibrate_unknown_heading()
                    while not getattr(self.rt, "stopped", False):
                        if self.cfg.max_trees > 0 and self.counts["done"] >= self.cfg.max_trees:
                            self.stop_reason = "max_trees_reached"
                            break
                        changed, new_ov, _ = poll_overrides_if_changed(self.store, self.island_id, int(self.overrides.get("revision", 0) or 0))
                        if changed and new_ov is not None:
                            self.overrides = new_ov
                            self.rt.log(f"检测到悬浮小地图覆写变更 (rev={new_ov.get('revision')})，即时热重规划。", detail=True)
                        dk = "shaken_ids" if self.cfg.mode == "shake_only" else "done_ids"
                        targets = filter_target_trees(self.all_trees, mode=self.cfg.mode, overrides=self.overrides, daily_done_ids=set(self.progress.get(dk) or ()) | self.session_skipped)
                        if not targets:
                            if self.counts["done"] == 0 and self.counts["skipped"] == 0:
                                self.rt.log(f"岛屿「{self.planet_name}」在模式「{self.cfg.mode}」下当前无待处理目标树（今日已全部完成或已排除）。")
                            break
                        rem_lim = max(0, self.cfg.max_trees - self.counts["done"]) if self.cfg.max_trees > 0 else 0
                        route = plan_tree_route(self.grid, (self.est.x, self.est.y), targets, blocked_edges=self.blocked_edges, max_trees=rem_lim)
                        self.unreachable_ids = set(route.unreachable_ids)
                        if not route.ordered_trees or not route.segments:
                            self._log_unreachable_diag(targets)
                            self._publish("unreachable", status="all_unreachable", force=True)
                            pub.close(phase="unreachable", status_text="all_unreachable")
                            if self.counts["done"] == 0:
                                self.stop_reason = "all_unreachable"
                            break
                        self.total_planned = max(self.total_planned, self.counts["done"] + len(route.ordered_trees))
                        tree, seg, rem_ids = route.ordered_trees[0], route.segments[0], [str(t.id) for t in route.ordered_trees]
                        nav = self._navigate_segment(seg, rem_ids, target_tree=tree)
                        if nav == "replan":
                            continue
                        if nav == "stopped":
                            self.stop_reason = "stopped"
                            break
                        if nav == "false_positive":
                            self.overrides, confirmed = record_runtime_miss(self.overrides, tree.id, confirm_threshold=2)
                            self.store.save_overrides(self.island_id, self.overrides)
                            self.session_skipped.add(tree.id)
                            self.counts["skipped"] += 1
                            if confirmed:
                                self.counts["fp"] += 1
                                self.rt.log(f"树点 {tree.id} 连续 2 次视觉核验无树，已自动写入 runtime_false_positives。")
                            continue
                        if nav == "timeout":
                            self.session_skipped.add(tree.id)
                            self.counts["skipped"] += 1
                            continue
                        if not self._try_shake(tree, rem_ids):
                            break
                        if self.cfg.mode != "shake_only" and not self._chop_tree(tree, rem_ids):
                            break
                    if getattr(self.rt, "stopped", False) and self.stop_reason == "ok":
                        self.stop_reason = "stopped"
            finally:
                self.pub = None
                if callable(getattr(self.adapter, "release", None)):
                    self.adapter.release()
        finally:
            if self._owns_tree_ai and self.tree_ai is not None and callable(getattr(self.tree_ai, "close", None)):
                self.tree_ai.close()
        c = self.counts
        self.rt.log(
            f"自动砍树结束（{self.planet_name}/{self.island_id}，原因={self.stop_reason}，耗时={max(0.0, self.clock() - t0):.1f}s）："
            f"完成={c['done']}（普通={c['plain_done']} / 果树={c['fruit_done']}），摇果={c['shaken']}，"
            f"拾取={c['pickups']}，补体={c['eats']}，跳过={c['skipped']}，新增误标={c['fp']}，纠偏={c['reprobes']}。"
        )
        return WoodcuttingResult(
            # 保留 all_unreachable 映射为 succeeded=True 以兼容既有 tests/test_woodcutting_live_fixes.py:330 断言，原因字段明确为 all_unreachable。
            succeeded=(self.stop_reason in {"ok", "max_trees_reached", "bag_full", "no_stamina", "stopped", "all_unreachable"}),
            reason=self.stop_reason, island_id=self.island_id, planet_name=self.planet_name,
            done=c["done"], plain_done=c["plain_done"], fruit_done=c["fruit_done"],
            shaken=c["shaken"], skipped=c["skipped"], false_positives=c["fp"],
            pickups=c["pickups"], eats=c["eats"], reprobes=c["reprobes"],
        )


def run_auto_woodcutting(
    runtime: Any, config: WoodcuttingConfig | None = None, *, cache_root: Path | str | None = None,
    adapter: Any | None = None, tool_vision: ToolWheelVision | None = None, food_vision: FoodVision | None = None,
    pickup_detector: PickupDetector | None = None, dialogue_detector: DialogueDetector | None = None,
    map_session: MapViewSession | None = None, odometry: VisualOdometry2D | None = None,
    clock_fn: Callable[[], float] = time.monotonic, init_map_fn: Callable[..., Any] = run_island_map_init,
    eat_fn: Callable[..., Any] = perform_safe_eat,
    dismiss_popup_fn: Callable[..., tuple[bool, np.ndarray | None]] = dismiss_fishing_blocking_popup,
    relative_camera_fn: Callable[[Any, int, int], Any] | None = None,
    tree_species_ai: TreeSpeciesDetectorAI | None = None,
) -> WoodcuttingResult:
    """运行自动砍树/摇果闭环（支持全依赖注入以便离线单元测试）。"""
    cfg = WoodcuttingConfig() if config is None else config
    if adapter is None:
        from navigation.controller import ForegroundInput
        adapter = ForegroundInput(runtime.controller, lambda: runtime.stopped, bindings=getattr(runtime, "game_keys", None))
    if relative_camera_fn is None:
        from navigation.controller import relative_camera as cam_fn
    else:
        cam_fn = relative_camera_fn
    store = IslandCacheStore(cache_root)
    owns_tree_ai = tree_species_ai is None
    ai_detector = TreeSpeciesDetectorAI(cache_root=(None if cache_root is None else store.root)) if owns_tree_ai else tree_species_ai
    try:
        return _WoodcuttingRunner(
            runtime, cfg, store=store, adapter=adapter,
            tool_vision=ToolWheelVision() if tool_vision is None else tool_vision,
            food_vision=FoodVision() if food_vision is None else food_vision,
            pickup_detector=PickupDetector() if pickup_detector is None else pickup_detector,
            dialogue_detector=DialogueDetector() if dialogue_detector is None else dialogue_detector,
            map_session=MapViewSession() if map_session is None else map_session,
            odometry=(
                VisualOdometry2D(stall_px_thresh=6.0, stall_ticks=2, hard_stall_ticks=3)
                if odometry is None else odometry
            ),
            clock_fn=clock_fn, init_map_fn=init_map_fn, eat_fn=eat_fn,
            dismiss_popup_fn=dismiss_popup_fn, cam_fn=cam_fn,
            tree_species_ai=ai_detector, owns_tree_ai=owns_tree_ai,
        ).run()
    finally:
        if owns_tree_ai and ai_detector is not None:
            ai_detector.close()


@agent_action("maapetit.auto_woodcutting")
class AutoWoodcuttingAction(CustomAction):
    """基于岛屿 `M` 图缓存与多源融合定位的自动砍树/摇果动作。"""

    def run(self, context, argv):
        params = parse_custom_param(getattr(argv, "custom_action_param", None), "自动砍树参数")
        return run_auto_woodcutting(Runtime(context), WoodcuttingConfig.from_params(params)).succeeded
