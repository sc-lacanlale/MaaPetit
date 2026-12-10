"""`agent/action/woodcutting.py` 私有数据结构、几何角与输入原语辅助。"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np

from game_keys import Binding
from navigation.island_cache import VALID_MODES
from navigation.map_objects import TreeObject
from navigation.map_rectify import RectifyConfig, build_trapezoid_homography
from navigation.models import NavigationError

VK_W = 0x57
VK_A = 0x41
VK_S = 0x53
VK_D = 0x44
VK_F = 0x46
VK_SPACE = 0x20
INTERACT_OCR_ROI = (855, 340, 215, 190)


@dataclass(frozen=True)
class WoodcuttingConfig:
    """自动砍树/摇果任务参数（全部经过边界钳位）。"""

    mode: str = "shake_then_chop"
    hits_per_tree: int = 3
    max_trees: int = 0
    trees_per_reprobe: int = 5
    auto_init_if_missing: bool = True
    reset_daily_progress: bool = False
    pickup_enabled: bool = True
    auto_eat: bool = True

    @classmethod
    def from_params(cls, raw: dict[str, Any] | None) -> WoodcuttingConfig:
        p = raw or {}
        mode = str(p.get("mode", "shake_then_chop") or "shake_then_chop").strip()
        if mode not in VALID_MODES:
            mode = "shake_then_chop"

        def _int(k: str, d: int, lo: int, hi: int) -> int:
            try:
                v = int(p.get(k, d))
            except (TypeError, ValueError):
                v = d
            return max(lo, min(hi, v))

        def _bool(k: str, d: bool) -> bool:
            v = p.get(k, d)
            if isinstance(v, bool):
                return v
            return v.strip().lower() in {"1", "true", "yes", "on"} if isinstance(v, str) else bool(v)

        return cls(
            mode=mode,
            hits_per_tree=_int("hits_per_tree", 3, 1, 6),
            max_trees=_int("max_trees", 0, 0, 500),
            trees_per_reprobe=_int("trees_per_reprobe", 5, 1, 50),
            auto_init_if_missing=_bool("auto_init_if_missing", True),
            reset_daily_progress=_bool("reset_daily_progress", False),
            pickup_enabled=_bool("pickup_enabled", True),
            auto_eat=_bool("auto_eat", True),
        )


@dataclass(frozen=True)
class WoodcuttingResult:
    """结构化任务执行汇总（供日志与离线单测断言）。"""

    succeeded: bool
    reason: str = "ok"
    island_id: str = ""
    planet_name: str = ""
    done: int = 0
    plain_done: int = 0
    fruit_done: int = 0
    shaken: int = 0
    skipped: int = 0
    false_positives: int = 0
    pickups: int = 0
    eats: int = 0
    reprobes: int = 0


def angle_diff_deg(cur: float, target: float) -> float:
    return (float(target) - float(cur) + 180.0) % 360.0 - 180.0


def bearing_deg(ax: float, ay: float, bx: float, by: float, *, metric_field: Any = None) -> float:
    """`a -> b` 的罗盘方位角（`0=北 / 90=东`）；传入 `metric_field` 时先还原到等距空间。

    图面非等距（`J ≠ sI`）时必须用度规场求角，否则斜向制导会带一个与方向相关的固定偏航。
    """
    if metric_field is not None:
        return float(metric_field.bearing_deg(ax, ay, bx, by))
    return math.degrees(math.atan2(bx - ax, -(by - ay))) % 360.0


def min_neighbor_dist(tree: TreeObject, all_trees: Sequence[TreeObject]) -> float:
    best = 1e6
    for other in all_trees:
        if not other.removed and other.id != tree.id:
            best = min(best, math.hypot(other.x - tree.x, other.y - tree.y))
    return best


def load_homography(meta: dict[str, Any], sw: int, sh: int) -> np.ndarray:
    raw_h = meta.get("H_rect")
    if isinstance(raw_h, list) and len(raw_h) == 3:
        arr = np.asarray(raw_h, dtype=np.float64)
        if arr.shape == (3, 3) and np.all(np.isfinite(arr)):
            return arr
    cfg = RectifyConfig.from_dict(meta.get("rectify"))
    return build_trapezoid_homography(sw, sh, cfg.top_width_ratio, cfg.center_x_ratio, ref_aspect=cfg.ref_aspect, normalize_aspect=cfg.normalize_aspect)


def key_binding(runtime: Any, adapter: Any, name: str, fallback_vk: int) -> Binding:
    for src in (getattr(adapter, "bindings", None), getattr(runtime, "game_keys", None)):
        if src is None:
            continue
        try:
            b = src.get(name)
            if b is not None and getattr(b, "code", None):
                return b
        except (AttributeError, KeyError, TypeError):
            pass
    return Binding("key", fallback_vk)


def _force_binding_up(adapter: Any, binding: Binding) -> None:
    """停止态下绕过 `ForegroundInput.check()` 直接投递底层抬起，并把跟踪状态清干净。"""
    ctrl = getattr(adapter, "controller", None)
    try:
        if ctrl is not None:
            if binding.kind == "mouse" and callable(getattr(ctrl, "post_mouse_up", None)):
                ctrl.post_mouse_up(int(binding.code)).wait()
            elif callable(getattr(ctrl, "post_key_up", None)):
                ctrl.post_key_up(int(binding.code)).wait()
    except Exception:  # noqa: BLE001 - 清理路径绝不能再向外抛，否则会掩盖调用栈原始异常
        pass
    finally:
        held = getattr(adapter, "held", None)
        if isinstance(held, set):
            held.discard(int(binding.code))
        buttons = getattr(adapter, "buttons", None)
        if binding.kind == "mouse" and isinstance(buttons, set):
            buttons.discard(int(binding.code))


def _safe_release_binding(adapter: Any, binding: Binding) -> None:
    """停止时必须松键：`_up`/`mouse_up` 内部先 `check()`，任务停止时会抛 `NavigationError` 导致卡键。

    上游 `controller.py` 不改（受保护），故在此捕获后穿透直调 `post_key_up` / `post_mouse_up`，
    并保证异常不逃逸（否则会从 `finally` 覆盖正常退出流程）。
    """
    try:
        if binding.kind == "mouse" and callable(getattr(adapter, "mouse_up", None)):
            adapter.mouse_up(int(binding.code))
        elif hasattr(adapter, "_up"):
            adapter._up(binding)
        else:
            _force_binding_up(adapter, binding)
    except NavigationError:
        # 停止/窗口失焦时 `_up` 先 `check()` 抛错，松键只剩这条穿透路径。
        _force_binding_up(adapter, binding)
    except Exception:  # noqa: BLE001 - 释放路径不得向外抛，否则会掩盖调用栈原始异常
        _force_binding_up(adapter, binding)


def tap_binding(adapter: Any, binding: Binding, hold_s: float, sleep_fn: Callable[[float], None]) -> None:
    if hasattr(adapter, "_down") and hasattr(adapter, "_up"):
        adapter._down(binding)
        try:
            sleep_fn(hold_s)
        finally:
            _safe_release_binding(adapter, binding)
    elif hasattr(adapter, "controller"):
        adapter.controller.post_click_key(int(binding.code)).wait()
        sleep_fn(hold_s)


def click_left(runtime: Any, adapter: Any, hold_s: float = 0.06) -> None:
    """优先调用无坐标 `mouse_down(0)/mouse_up(0)`，避免 3D 自由视角下带坐标点击瞬移光标甩飞镜头。"""
    if callable(getattr(adapter, "mouse_down", None)) and callable(getattr(adapter, "mouse_up", None)):
        adapter.mouse_down(0)
        try:
            runtime.sleep(hold_s)
        finally:
            _safe_release_binding(adapter, Binding("mouse", 0))
    elif callable(getattr(adapter, "click_mouse", None)):
        adapter.click_mouse("left", hold_s=hold_s)
    elif callable(getattr(runtime, "click", None)):
        runtime.click(640, 360, post_delay=hold_s)


def block_jump_cell_edges(
    grid: Any, from_xy: tuple[float, float], to_xy: tuple[float, float],
) -> set[tuple[tuple[int, int], tuple[int, int]]]:
    """将跳跃失败目标格（及连线上紧邻的 `jump_mask` 格）与全部 8 邻接格的双向边加入封边集。"""
    cf = grid.world_to_cell(from_xy[0], from_xy[1])
    ct = grid.world_to_cell(to_xy[0], to_xy[1])
    cells: set[tuple[int, int]] = {ct}
    steps = max(abs(ct[0] - cf[0]), abs(ct[1] - cf[1]), 1)
    for k in range(1, steps):
        gx = int(round(cf[0] + (ct[0] - cf[0]) * (k / steps)))
        gy = int(round(cf[1] + (ct[1] - cf[1]) * (k / steps)))
        if max(abs(gx - ct[0]), abs(gy - ct[1])) <= 1 and grid.in_bounds(gx, gy) and grid.jump_mask[gy, gx] > 0:
            cells.add((gx, gy))
    edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for cx, cy in cells:
        if not grid.in_bounds(cx, cy):
            continue
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = cx + dx, cy + dy
                if grid.in_bounds(nx, ny):
                    edges.add(((cx, cy), (nx, ny)))
                    edges.add(((nx, ny), (cx, cy)))
    return edges


def set_forward_hold(adapter: Any, fwd_bind: Binding, held: bool, state: list[bool]) -> None:
    if state[0] == held:
        return
    if held:
        if hasattr(adapter, "_down"):
            adapter._down(fwd_bind)
    else:
        _safe_release_binding(adapter, fwd_bind)
    state[0] = held


def build_minimap_trees(
    trees: Sequence[TreeObject], *, done_ids: set[str], overrides: dict[str, Any],
    unreachable_ids: set[str], current_target_id: str | None,
) -> list[dict[str, Any]]:
    excl = set(overrides.get("excluded_ids") or ())
    fps = set(overrides.get("runtime_false_positives") or ())
    out: list[dict[str, Any]] = []
    for t in trees:
        if t.removed:
            continue
        if t.id == current_target_id:
            st = "target"
        elif t.id in done_ids:
            st = "done"
        elif t.id in fps:
            st = "false_positive"
        elif t.id in excl:
            st = "excluded"
        elif t.id in unreachable_ids:
            st = "unreachable"
        else:
            st = "pending"
        out.append({
            "id": t.id, "x": t.x, "y": t.y, "approach_x": t.approach_x, "approach_y": t.approach_y,
            "species": t.species, "has_fruit_now": t.has_fruit_now, "state": st,
        })
    return out


def is_degenerate_cache(meta: dict[str, Any], pano: np.ndarray, trees: Sequence[TreeObject]) -> bool:
    """识别旧版/损坏的单帧残图缓存（`9 进 1` 或单屏 0 树），防止拿着残图盲目螺旋搜人。"""
    tc = int(meta.get("tile_count", 0) or 0)
    raw_tc = int(meta.get("raw_tile_count", 0) or 0)
    tw = int(meta.get("tile_w", 0) or 0)
    th = int(meta.get("tile_h", 0) or 0)
    ph, pw = pano.shape[:2]
    active_n = sum(1 for t in trees if not t.removed)
    return tc <= 1 and (
        raw_tc >= 3
        or (active_n == 0 and tw > 0 and th > 0 and pw <= tw + 15 and ph <= th + 15)
    )


def format_unreachable_diag(
    planet_name: str, grid: Any, est: Any, pano_w: int, pano_h: int, targets: Sequence[TreeObject],
) -> str:
    """拼装全树不可达的结构化诊断日志文本。"""
    gh, gw = grid.shape
    gx, gy = grid.world_to_cell(est.x, est.y)
    in_b = 0 <= gx < gw and 0 <= gy < gh
    tc = int(grid.terrain_code[gy, gx]) if in_b else -1
    walk = grid.is_walkable(gx, gy) if in_b else False
    _, cc_lbl = cv2.connectedComponents(np.isfinite(grid.cost).astype(np.uint8), connectivity=8)
    p_cc = int(cc_lbl[gy, gx]) if in_b else 0
    t_ccs: list[int] = []
    for t in targets[:3]:
        tx, ty = grid.world_to_cell(t.approach_x, t.approach_y)
        t_ccs.append(int(cc_lbl[ty, tx]) if (0 <= tx < gw and 0 <= ty < gh) else 0)
    pad = float(max(18, 3 * grid.resolution_px))
    near_edge = (est.x < pad or est.y < pad or est.x > pano_w - pad or est.y > pano_h - pad)
    hint = "当前站位可能超出已建地图范围，请运行重建地图。" if ((not walk) or near_edge) else "请检查诊断图障碍或移动角色后重试。"
    return (
        f"岛屿「{planet_name}」剩余 {len(targets)} 棵目标树在当前位置均不可达"
        f"（pos=({est.x:.1f},{est.y:.1f}) src={est.source} cell=({gx},{gy}) tc={tc} "
        f"walkable={walk} player_cc={p_cc} target_cc={t_ccs}），{hint}"
    )


def pick_moving_player_candidate(
    before_cands: Sequence[tuple[str, float, float]],
    after_cands: Sequence[tuple[str, float, float]],
    *,
    min_disp_px: float = 3.0,
) -> tuple[str, float, float] | None:
    """好友岛多人同屏时，根据短步前后位移挑选移动幅度最大的自身候选 `(name, x, y)`。"""
    if len(before_cands) < 2 or not after_cands:
        return None
    by_name_before = {nm: (bx, by) for nm, bx, by in before_cands if nm}
    best: tuple[float, str, float, float] | None = None
    for nm2, ax, ay in after_cands:
        if nm2 and nm2 in by_name_before:
            bx, by = by_name_before[nm2]
            disp = math.hypot(ax - bx, ay - by)
        else:
            disp = min(math.hypot(ax - bx, ay - by) for _, bx, by in before_cands)
        if best is None or disp > best[0]:
            best = (disp, nm2, ax, ay)
    if best is None or best[0] < float(min_disp_px):
        return None
    return (best[1], best[2], best[3])


def sweep_pickup_around_tree(
    runner: Any, tree_id: str, rem: list[str], *, limit_in_place: int = 5,
) -> None:
    """原地连捡并贴树左右小弧扫捡掉落物（确保异常时释放前进键）。"""
    if not runner.cfg.pickup_enabled or runner.est is None:
        return
    runner._publish("pickup", status=f"pickup:{tree_id}", rem=rem, target_id=tree_id)
    runner._pickup_in_place(limit_in_place)
    fwd_s = [False]
    try:
        for turn_deg in (-35.0, 70.0):
            if getattr(runner.rt, "stopped", False):
                break
            runner._turn_by_deg(turn_deg)
            runner._hold_fwd(True, fwd_s)
            runner.rt.sleep(0.18)
            runner._hold_fwd(False, fwd_s)
            runner.est.predict_motion(0.18, move_forward=1.0)
            runner._publish("pickup", status=f"sweep:{tree_id}", rem=rem, target_id=tree_id)
            runner._pickup_in_place(3)
    finally:
        runner._hold_fwd(False, fwd_s)
