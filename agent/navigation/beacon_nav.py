"""3D visual-servoing auto-navigation for 《星布谷地》(Petit Planet).

Uses the game's built-in Map -> 寻找友邻 cyan bullseye beacon (`◎`):
- Proportional closed-loop camera steering (`relative_camera`) keeps the beacon centered.
- With the Auto-Sprint option on, toggles sprint (`LShift`) by watching the bottom-right golden sprint glow.
- Auto-jumps (`Space`) whenever the right-side yellow jump prompt `[␣]` pops up or on low ledges.
- Recovers from trees, fences, and raised pier edges/ramps (e.g. 艾莎莎尼's beach pier) via
  environment optical-motion stall detection + ocean-avoidance flank arcs.
- Stops immediately on `[F] <target>` interaction prompt; supports dialogue teleport to 星空街市.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re
import time as wall_time

import cv2
import numpy as np

from client_config import node_action_params
from daily.runtime import RESOURCE, Runtime
import game_text
from game_keys import Binding
from game_view import scale_bottom_anchored_roi
from jump_vision import JUMP_PROMPT_ROI, has_jump_prompt as _has_jump_prompt
from mouse_guard import task_movement
from navigation.controller import ForegroundInput, relative_camera
from quest.approach import prompt_names_target
from quest.npc_names import match_neighbor
from task_control import task_time


# Calibrated 1280x720 ROIs from real 《星布谷地》 screenshots.
MAP_HEADER_ROI = (900, 12, 260, 72)  # "区域负荷显示"
MAP_TABS_ROI = (50, 500, 440, 88)  # "友邻" | "设施" | "房屋"
MAP_PORTRAITS_ROI = (30, 570, 1020, 125)
MAP_PORTRAIT_Y = 628
MAP_PORTRAIT_XS = (107, 211, 315, 418, 521, 625, 729, 833, 937)
# Neighbors with an affinity bar have their name pushed up to y~315..365; service NPCs
# without one keep it at y~444..482 (upstream MaaPetit PR #33).
MAP_SELECTED_NAME_ROI = (960, 260, 310, 240)
MAP_TRACK_BTN_ROI = (960, 475, 310, 115)
MAP_TRACK_BTN_FALLBACK = (1135, 527)
MAP_CLOSE_PT = (1222, 40)

BEACON_SEARCH_ROI = (20, 40, 1240, 610)  # Covers steeply pitched-down/up cameras while excluding outer HUD strips.
BEACON_THRESHOLD = 0.82
BEACON_MIN_PATCH_STD = 32.0  # Real cyan bullseye has std ~70+; suppresses flat blue sky false positives.
BEACON_PITCH_MIN_Y = 175
BEACON_PITCH_MAX_Y = 310
BEACON_PITCH_TARGET_Y = 235
BEACON_BEHIND_Y = 555
# Line up tighter before starting to walk than while already walking (upstream PR #33).
BEACON_START_WALK_ERR_X = 95

SPRINT_GLOW_ROI = (1205, 655, 43, 40)
# No sprint until walking this long, and none for a while after overshooting the
# interact zone, so short approaches do not run past the neighbor (upstream PR #33).
SPRINT_MIN_WALK_S = 1.1
SUPPRESS_SPRINT_AFTER_NEAR_S = 4.5
ARRIVAL_SETTLE_S = 0.16

INTERACT_F_ROI = (830, 340, 50, 180)
INTERACT_F_THRESHOLD = 0.84

DIALOGUE_CHOICE_ROI = (800, 230, 440, 290)
DIALOGUE_BUBBLE_ROI = (360, 535, 560, 145)
DIALOGUE_SPEAKER_ROI = (330, 488, 250, 52)
BAZAAR_HUD_ROI = (1040, 0, 220, 105)

_LATIN_NAME_RE = re.compile(r"[A-Za-z]")
# Distance label ("0m", "12m") under the beacon, relative to the bullseye center.
BEACON_LABEL_DY = 12
BEACON_LABEL_W = 84
BEACON_LABEL_H = 34
_BEACON_METERS_RE = re.compile(r"(\d{1,3}(?:\.\d)?)\s*[mM米]")
NEAR_CHECK_GAP_S = 0.4
_ZERO_BEFORE_M_RE = re.compile(r"(?<![A-Za-z])[Oo](?=\s*[mM米])")

VK_W = ord("W")
VK_A = ord("A")
VK_S = ord("S")
VK_D = ord("D")
VK_F = ord("F")
VK_M = ord("M")
VK_SPACE = 32
VK_LSHIFT = 160

# Resident assist node for the Auto-Sprint switch. The client also sends it with
# every task, so navigation and Auto Quest follow the same switch.
AUTO_SPRINT_NODE = "MaaPetit_Assist_AutoSprint"


def auto_sprint_enabled(context) -> bool:
    if context is None:
        return False
    return bool(node_action_params(context, AUTO_SPRINT_NODE).get("value", False))


_NPC_TEMPLATES: dict[str, str] = {
    "艾莎莎尼": "nav/npc_aisashani.png",
}


def _portrait_template(target_name: str) -> str | None:
    """Portrait crop for a neighbor. English names resolve to the Chinese template key."""
    direct = _NPC_TEMPLATES.get(target_name)
    if direct:
        return direct
    for zh in game_text.keywords_for_text(target_name):
        found = _NPC_TEMPLATES.get(zh)
        if found:
            return found
    return None


def _load_bgr(rel_path: str) -> np.ndarray | None:
    path = RESOURCE / "image" / rel_path
    if not path.is_file():
        return None
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 3 else None


def _circular_mask(h: int, w: int) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r = min(h, w) / 2.0 - 0.8
    return (((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2).astype(np.uint8) * 255


def _match_template(
    frame: np.ndarray,
    tpl: np.ndarray | None,
    roi: tuple[int, int, int, int],
    *,
    threshold: float,
    mask: np.ndarray | None = None,
    min_patch_std: float = 0.0,
) -> tuple[int, int, float] | None:
    if tpl is None:
        return None
    rx, ry, rw, rh = roi
    crop = frame[ry : ry + rh, rx : rx + rw]
    th, tw = tpl.shape[:2]
    if crop.shape[0] < th or crop.shape[1] < tw:
        return None
    if mask is not None:
        res = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED, mask=mask)
    else:
        res = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
    # Masked TM_CCOEFF_NORMED can produce inf or >1.0 on uniform sky patches.
    res = np.where(np.isfinite(res) & (res <= 1.01), res, 0.0)
    for _ in range(4):
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        score = float(max_val)
        if score < threshold:
            return None
        lx, ly = int(max_loc[0]), int(max_loc[1])
        if min_patch_std > 0.0:
            patch = crop[ly : ly + th, lx : lx + tw]
            if float(np.std(patch)) < min_patch_std:
                y0, y1 = max(0, ly - th // 2), min(res.shape[0], ly + th // 2 + 1)
                x0, x1 = max(0, lx - tw // 2), min(res.shape[1], lx + tw // 2 + 1)
                res[y0:y1, x0:x1] = 0.0
                continue
        return (rx + lx + tw // 2, ry + ly + th // 2, score)
    return None


def is_in_bazaar(runtime: Runtime, frame: np.ndarray | None = None) -> bool:
    """True when top-right HUD shows `[F5] 街市导览` (inside 星空街市)."""
    img = runtime.capture() if frame is None else frame
    return runtime.find_text("街市导览", roi=BAZAAR_HUD_ROI, frame=img) is not None


def _is_map_open(runtime: Runtime, frame: np.ndarray) -> bool:
    if runtime.find_text(("区域负荷显示", "区域负荷"), roi=MAP_HEADER_ROI, frame=frame) is not None:
        return True
    return runtime.find_text(("友邻", "设施", "房屋"), roi=MAP_TABS_ROI, frame=frame) is not None


def _slot_has_portrait(frame: np.ndarray, cx: int, cy: int = MAP_PORTRAIT_Y) -> bool:
    """Check whether a map bottom-bar slot contains a portrait instead of flat bar background."""
    bg = frame[675:705, 860:1040].mean(axis=(0, 1))
    patch = frame[cy - 22 : cy + 22, cx - 22 : cx + 22]
    if patch.size == 0:
        return False
    diff = np.linalg.norm(patch.astype(np.float32) - bg, axis=2)
    return float(np.mean(diff > 30.0)) >= 0.25


MAP_OPEN_WAIT_S = 2.4
MAP_OPEN_POLL_S = 0.3


def _map_key_code(runtime: Runtime) -> int:
    """The configured Map key (MaaPetit_Key_Map), or M when it is unset or a mouse button."""
    keys = getattr(runtime, "game_keys", None)
    if keys is not None:
        try:
            binding = keys.get("map")
        except (ValueError, KeyError):
            binding = None
        if binding is not None and getattr(binding, "kind", "") == "key":
            return int(binding.code)
    return VK_M


def _pause(runtime: Runtime, seconds: float) -> None:
    sleep = getattr(runtime, "sleep", None)
    if callable(sleep):
        sleep(seconds)
    else:
        wall_time.sleep(seconds)


def _wait_for_map(runtime: Runtime, timeout_s: float | None = None) -> bool:
    wait = MAP_OPEN_WAIT_S if timeout_s is None else timeout_s
    deadline = wall_time.monotonic() + max(0.0, wait)
    while not runtime.stopped:
        frame = runtime.capture()
        if frame is not None and _is_map_open(runtime, frame):
            return True
        if wall_time.monotonic() >= deadline:
            return False
        _pause(runtime, MAP_OPEN_POLL_S)
    return False


def _log_map_miss(runtime: Runtime) -> None:
    """Record what OCR read where the map header and tabs should be."""
    ocr = getattr(runtime, "ocr", None)
    log = getattr(runtime, "log", None)
    if not callable(ocr) or not callable(log):
        return
    frame = runtime.capture()
    if frame is None:
        return
    header = " | ".join(hit.text for hit in ocr(roi=MAP_HEADER_ROI, frame=frame)) or "-"
    tabs = " | ".join(hit.text for hit in ocr(roi=MAP_TABS_ROI, frame=frame)) or "-"
    log(f"地图未识别：标题区读到「{header}」，标签区读到「{tabs}」。", detail=True)


def open_map(runtime: Runtime) -> bool:
    """Ensure the planet Map overlay is open.

    Each press is followed by a wait for the map before anything else is
    pressed: a second press while the map is still opening closes it again.
    """
    frame = runtime.capture()
    if frame is not None and _is_map_open(runtime, frame):
        return True
    if frame is not None and getattr(frame, "ndim", 0) == 3 and _is_dialogue_open(frame):
        # M during a conversation does nothing useful and may skip a line.
        return False
    key = _map_key_code(runtime)
    for attempt in range(3):
        if runtime.stopped:
            return False
        if attempt < 2:
            runtime.press_key(key, post_delay=0.3)
        else:
            runtime.press_key(27, post_delay=0.8)
            if runtime.click_text("地图", roi=(90, 140, 410, 440), post_delay=0.6) is None:
                runtime.press_key(key, post_delay=0.3)
        if _wait_for_map(runtime):
            return True
    if not runtime.stopped:
        _log_map_miss(runtime)
    return False


def _is_already_tracking_on_hud(runtime: Runtime, frame: np.ndarray, target_name: str) -> bool:
    """True when the 3D HUD left banner already shows `正在寻找<target_name>`."""
    if _is_map_open(runtime, frame) or not target_name:
        return False
    banner_roi = (15, 130, 280, 130)
    if runtime.find_text("正在寻找", roi=banner_roi, frame=frame) is None:
        return False
    keywords: list[str] = [target_name]
    if len(target_name) >= 3:
        keywords.append(target_name[:2])
        keywords.append(target_name[-2:])
    return runtime.find_text(tuple(keywords), roi=banner_roi, frame=frame) is not None


_TRACK_CANCEL_KEYWORDS = ("取消寻找", "取消追踪", "取消")
_TRACK_START_KEYWORDS = ("寻找友邻", "寻找设施", "寻找房屋", "寻找", "追踪")


def _close_map_safe(runtime: Runtime, *, max_attempts: int = 3) -> bool:
    """安全关闭大地图：优先按 `VK_M`，仅 OCR 确认仍在地图界面时才点关闭按钮防误点右上角背包。"""
    for _ in range(max(1, int(max_attempts))):
        if getattr(runtime, "stopped", False):
            return False
        frame = runtime.capture()
        if frame is None or not _is_map_open(runtime, frame):
            return True
        runtime.press_key(_map_key_code(runtime), post_delay=0.45)
        if getattr(runtime, "stopped", False):
            return False
        after_m = runtime.capture()
        if after_m is None or not _is_map_open(runtime, after_m):
            return True
        runtime.click(MAP_CLOSE_PT[0], MAP_CLOSE_PT[1], post_delay=0.45)
    final_f = runtime.capture()
    return final_f is None or not _is_map_open(runtime, final_f)


def _hit_xy(hit: object) -> tuple[int, int] | None:
    """从 OCR 命中对象提取整数点击坐标，兼容真实 Runtime 与精简测试桩。"""
    if hit is None:
        return None
    center = getattr(hit, "center", None)
    if isinstance(center, (tuple, list)) and len(center) == 2:
        return (int(round(float(center[0]))), int(round(float(center[1]))))
    box = getattr(hit, "box", None)
    if isinstance(box, (tuple, list)) and len(box) == 4:
        return (
            int(round(float(box[0]) + float(box[2]) * 0.5)),
            int(round(float(box[1]) + float(box[3]) * 0.5)),
        )
    cx, cy = getattr(hit, "cx", None), getattr(hit, "cy", None)
    if cx is not None and cy is not None:
        return (int(round(float(cx))), int(round(float(cy))))
    if isinstance(hit, (tuple, list)) and len(hit) == 2:
        return (int(round(float(hit[0]))), int(round(float(hit[1]))))
    return None


def _select_map_target(runtime: Runtime, target_name: str, *, category: str = "友邻") -> bool:
    """在已打开的大地图底部列表中选中指定目标（先模板快速匹配，再头像槽 OCR 扫描）。"""
    frame = runtime.capture()
    if category and callable(getattr(runtime, "click_text", None)):
        runtime.click_text(category, roi=MAP_TABS_ROI, post_delay=0.45, frame=frame)
        frame = runtime.capture()

    tpl_rel = _portrait_template(target_name)
    if tpl_rel:
        tpl = _load_bgr(tpl_rel)
        hit = _match_template(frame, tpl, MAP_PORTRAITS_ROI, threshold=0.80)
        if hit is not None:
            runtime.click(hit[0], hit[1], post_delay=0.6)
            check = runtime.capture()
            # 严格校验右侧已选名称命中 target_name，防止模板误点邻近居民槽位却因出现「寻找友邻」误判选中。
            if runtime.find_text(target_name, roi=MAP_SELECTED_NAME_ROI, frame=check) is not None:
                return True

    frame = runtime.capture()
    for sx in MAP_PORTRAIT_XS:
        if runtime.stopped:
            return False
        if not _slot_has_portrait(frame, sx):
            continue
        runtime.click(sx, MAP_PORTRAIT_Y, post_delay=0.45)
        check = runtime.capture()
        if runtime.find_text(target_name, roi=MAP_SELECTED_NAME_ROI, frame=check) is not None:
            return True
    return False


def _click_cancel_track_btn(runtime: Runtime, frame: np.ndarray | None) -> bool:
    """若右侧追踪按钮显示「取消寻找/取消追踪/取消」，点击并返回 True。"""
    if frame is None:
        return False
    hit = runtime.find_text(_TRACK_CANCEL_KEYWORDS, roi=MAP_TRACK_BTN_ROI, frame=frame)
    if hit is None:
        return False
    click_text_fn = getattr(runtime, "click_text", None)
    if callable(click_text_fn):
        if click_text_fn(_TRACK_CANCEL_KEYWORDS, roi=MAP_TRACK_BTN_ROI, post_delay=0.55, frame=frame) is not None:
            return True
    pt = _hit_xy(hit) or MAP_TRACK_BTN_FALLBACK
    runtime.click(pt[0], pt[1], post_delay=0.55)
    return True


def _enter_map_for_tracking(runtime: Runtime, target_name: str, *, map_already_open: bool = False) -> str:
    """Navigate's map entry, shared with Auto Quest.

    Returns ``tracking`` when the HUD already tracks ``target_name``, ``open``
    when the map is up, and ``failed`` when it could not be opened.
    """
    cur = runtime.capture()
    if map_already_open and cur is not None and _is_map_open(runtime, cur):
        return "open"
    if cur is not None and target_name and _is_already_tracking_on_hud(runtime, cur, target_name):
        return "tracking"
    return "open" if open_map(runtime) else "failed"


def start_map_tracking(
    runtime: Runtime,
    target_name: str,
    *,
    category: str = "友邻",
    map_already_open: bool = False,
) -> bool:
    """Open Map (or reuse open Map when `map_already_open=True`), select `target_name`, and start tracking."""
    entry = _enter_map_for_tracking(runtime, target_name, map_already_open=map_already_open)
    if entry == "tracking":
        return True
    if entry == "failed":
        runtime.log("未能打开地图界面，无法启动自动寻路。")
        return False

    if not _select_map_target(runtime, target_name, category=category):
        runtime.log(f"未在地图「{category}」列表中找到「{target_name}」。")
        _close_map_safe(runtime)
        return False

    # 若目标已处于追踪状态，按钮为「取消寻找」——严禁误点取消！
    btn_frame = runtime.capture()
    if runtime.find_text(_TRACK_CANCEL_KEYWORDS, roi=MAP_TRACK_BTN_ROI, frame=btn_frame) is None:
        click_text_fn = getattr(runtime, "click_text", None)
        clicked = (
            click_text_fn(_TRACK_START_KEYWORDS, roi=MAP_TRACK_BTN_ROI, post_delay=0.9, frame=btn_frame)
            if callable(click_text_fn)
            else None
        )
        if clicked is None:
            runtime.click(MAP_TRACK_BTN_FALLBACK[0], MAP_TRACK_BTN_FALLBACK[1], post_delay=0.9)

    # 此时游戏内追踪已处于激活态；若关图失败或抛错，先取消追踪再返回 False，防止青色信标孤儿残留。
    try:
        closed = _close_map_safe(runtime)
    except Exception:
        if not getattr(runtime, "stopped", False):
            try:
                cancel_map_tracking(runtime, target_name=target_name, category=category, map_already_open=True)
            except Exception:
                pass
        raise
    if not closed:
        if not getattr(runtime, "stopped", False):
            try:
                cancel_map_tracking(runtime, target_name=target_name, category=category, map_already_open=True)
            except Exception:
                pass
        return False
    return True


def cancel_map_tracking(
    runtime: Runtime,
    *,
    target_name: str | None = None,
    category: str = "友邻",
    map_already_open: bool = False,
) -> bool:
    """在大地图中取消当前「寻找友邻/追踪」信标并安全关闭地图，避免青色信标常驻 HUD。"""
    if getattr(runtime, "stopped", False):
        return False
    if map_already_open:
        cur = runtime.capture()
        if cur is None or not _is_map_open(runtime, cur):
            if not open_map(runtime):
                return False
    elif not open_map(runtime):
        return False

    canceled = False
    try:
        frame = runtime.capture()
        if _click_cancel_track_btn(runtime, frame):
            canceled = True
        if not canceled and target_name:
            if _select_map_target(runtime, target_name, category=category):
                canceled = _click_cancel_track_btn(runtime, runtime.capture())
        if not canceled:
            # 按名选人 OCR 漏字或点击后未出现取消按钮时，兜底遍历有头像槽位查找带取消按钮的目标。
            frame = runtime.capture()
            if category and callable(getattr(runtime, "click_text", None)):
                runtime.click_text(category, roi=MAP_TABS_ROI, post_delay=0.45, frame=frame)
                frame = runtime.capture()
            if frame is not None:
                for sx in MAP_PORTRAIT_XS:
                    if getattr(runtime, "stopped", False):
                        break
                    if not _slot_has_portrait(frame, sx):
                        continue
                    runtime.click(sx, MAP_PORTRAIT_Y, post_delay=0.4)
                    if _click_cancel_track_btn(runtime, runtime.capture()):
                        canceled = True
                        break
    finally:
        if not getattr(runtime, "stopped", False):
            _close_map_safe(runtime)
    return canceled


def _is_sprinting(frame: np.ndarray, *, vertical_scale: float = 1.0) -> bool:
    """检测右下角奔跑按钮的径向暖金光晕，并对比外围背景环带与内部结构对比度防晴天亮金沙滩透底误判。"""
    if frame is None or getattr(frame, "ndim", 0) != 3 or getattr(frame, "size", 0) == 0:
        return False
    h, w = frame.shape[:2]
    rx, ry, rw, rh = scale_bottom_anchored_roi(SPRINT_GLOW_ROI, vertical_scale)
    if h < ry + rh or w < rx + rw or rw <= 0 or rh <= 0:
        return False

    # 仅做一次外扩窗口 HSV 转换：外圈环带（12px）用于估计按钮背后的真实环境底色（如晴天亮金沙滩）。
    pad = 12
    ox0, oy0 = max(0, rx - pad), max(0, ry - pad)
    ox1, oy1 = min(w, rx + rw + pad), min(h, ry + rh + pad)
    ext_hsv = cv2.cvtColor(frame[oy0:oy1, ox0:ox1], cv2.COLOR_BGR2HSV)
    ix0, iy0 = rx - ox0, ry - oy0
    ix1, iy1 = ix0 + rw, iy0 + rh

    eh, es, ev = ext_hsv[:, :, 0], ext_hsv[:, :, 1], ext_hsv[:, :, 2]
    # 略收紧 S/V 门槛过滤低饱和浅黄沙滩，同时保留高饱和强金晕支路以兼容亮沙背景下的真光晕。
    gold_all = (eh >= 15) & (eh <= 36) & (es >= 75) & (ev >= 155)
    gold_hi = (eh >= 15) & (eh <= 36) & (es >= 135) & (ev >= 200)

    inner_gold_m = gold_all[iy0:iy1, ix0:ix1]
    inner_gold = float(np.mean(inner_gold_m))
    if inner_gold < 0.08:
        return False

    # 真实奔跑按钮包含光晕环 + 白色小人剪影 + 深色描边/底色；整片均匀亮金直接判为沙滩透底。
    if inner_gold >= 0.92:
        return False
    inner_s = es[iy0:iy1, ix0:ix1]
    inner_v = ev[iy0:iy1, ix0:ix1]
    if float(np.std(inner_v)) < 12.0 and float(np.std(inner_s)) < 18.0:
        return False

    outer_count = int(gold_all.size) - int(inner_gold_m.size)
    if outer_count <= 0:
        return False
    outer_mask = np.ones(gold_all.shape, dtype=bool)
    outer_mask[iy0:iy1, ix0:ix1] = False
    outer_gold_m = gold_all & outer_mask
    outer_gold = float(np.count_nonzero(outer_gold_m)) / float(outer_count)
    inner_hi_m = gold_hi[iy0:iy1, ix0:ix1]
    inner_hi = float(np.mean(inner_hi_m))
    outer_hi = float(np.count_nonzero(gold_hi & outer_mask)) / float(outer_count)
    hi_boost = inner_hi >= 0.08 and (inner_hi - outer_hi) >= 0.08

    # 外围存在大片暖金沙滩（含斜向海沙交界）时，要求按钮内金光在饱和度/亮度上显著强于外围沙滩，防半透明透底误报。
    if outer_gold >= 0.20:
        if hi_boost:
            return True
        if (inner_gold - outer_gold) < 0.08:
            return False
        in_s_med = float(np.median(inner_s[inner_gold_m]))
        out_s_med = float(np.median(es[outer_gold_m]))
        in_v_med = float(np.median(inner_v[inner_gold_m]))
        out_v_med = float(np.median(ev[outer_gold_m]))
        return (in_s_med - out_s_med) >= 18.0 or (in_v_med - out_v_med) >= 16.0

    return (inner_gold - outer_gold) >= 0.08 or hi_boost


def sprint_button_state(frame: np.ndarray | None, *, vertical_scale: float = 1.0) -> bool | None:
    """确认跑步图标存在后判定金色光晕。图标缺失或被遮挡时返回 None。"""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        return None

    rx, ry, rw, rh = scale_bottom_anchored_roi((1202, 640, 44, 55), vertical_scale)
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return None

    hsv = cv2.cvtColor(frame[ry:ry + rh, rx:rx + rw], cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    cream = (value >= 185) & (saturation <= 75) & (
        (saturation <= 26) | ((hue >= 14) & (hue <= 42))
    )
    _, _, stats, centers = cv2.connectedComponentsWithStats(cream.astype(np.uint8))
    expected_y = 720 - 51 * vertical_scale
    for (_, _, width, height, area), (cx, cy) in zip(stats[1:], centers[1:]):
        if (
            23 <= width <= 39
            and 27 * vertical_scale <= height <= 46 * vertical_scale
            and 0.28 * width * height <= area <= 0.65 * width * height
            and abs(rx + cx - 1223) <= 9
            and abs(ry + cy - expected_y) <= 7
        ):
            return _is_sprinting(frame, vertical_scale=vertical_scale)
    return None


def _ocean_mask(bgr: np.ndarray) -> np.ndarray:
    """Detect saturated ocean water while rejecting night grass and dark plaza tiles."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return (
        (hsv[:, :, 0] >= 94)
        & (hsv[:, :, 0] <= 114)
        & (hsv[:, :, 1] >= 145)
        & (hsv[:, :, 2] >= 95)
    )


def _shoreline_water_metrics(frame: np.ndarray) -> tuple[float, float, float]:
    """Return `(left_ratio, right_ratio, total_ratio)` of shoreline ocean in the lower screen (`y=440..700`).

    Sampling strictly below the horizon (`y >= 440`) eliminates night/day blue sky pollution and
    cleanly distinguishes left-corner water (`L >> R`), right-corner water (`R >> L`), and dry sand (`total ~ 0.003`).
    """
    ocean = _ocean_mask(frame[440:700, :])
    left_w = float(np.mean(ocean[:, 20:540]))
    right_w = float(np.mean(ocean[:, 740:1260]))
    total_w = float(np.mean(ocean[:, 20:1260]))
    return (left_w, right_w, total_w)


def _water_side_bias(frame: np.ndarray) -> int:
    """Return +1 to flank right (water on left), -1 to flank left (water on right), or 0 if ambiguous/inland."""
    left_w, right_w, total_w = _shoreline_water_metrics(frame)
    if total_w >= 0.10:
        if left_w - right_w >= 0.04:
            return 1
        if right_w - left_w >= 0.04:
            return -1
    if left_w - right_w >= 0.06:
        return 1
    if right_w - left_w >= 0.06:
        return -1
    # Dry-beach fallback: inspect mid-lower ocean band (ignore frames dominated by blue sky on both sides).
    ocean_mid = _ocean_mask(frame[280:460, :])
    ml = float(np.mean(ocean_mid[:, 40:540]))
    mr = float(np.mean(ocean_mid[:, 740:1240]))
    if ml < 0.45 and mr < 0.45:
        if ml - mr >= 0.07:
            return 1
        if mr - ml >= 0.07:
            return -1
    return 0


def _scene_motion(prev: np.ndarray | None, curr: np.ndarray) -> float:
    """Measure static-world scrolling speed beside the character while ignoring ocean wave shimmer."""
    if prev is None or prev.shape != curr.shape:
        return 99.0
    # Sample mid+lower left/right scenery (pier deck, crates, trees, ground) outside the center player sprite.
    strips = (
        (prev[240:620, 60:450], curr[240:620, 60:450]),
        (prev[240:620, 830:1220], curr[240:620, 830:1220]),
    )
    scores: list[float] = []
    for p_crop, c_crop in strips:
        diff = cv2.absdiff(p_crop, c_crop).mean(axis=2)
        non_ocean = ~_ocean_mask(c_crop)
        if int(np.count_nonzero(non_ocean)) >= 3000:
            scores.append(float(np.mean(diff[non_ocean])))
        else:
            scores.append(float(np.mean(diff)))
    return float(sum(scores) / len(scores)) if scores else 99.0


def _sky_band_ratios(frame: np.ndarray) -> tuple[float, float]:
    """Return `(sky_top, sky_mid)` ratios across `y=60..200` and `y=200..380` (day & night sky)."""
    hsv = cv2.cvtColor(frame[60:380, 120:1160], cv2.COLOR_BGR2HSV)
    sky = (
        ((hsv[:, :, 0] >= 94) & (hsv[:, :, 0] <= 116) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 165))
        | ((hsv[:, :, 0] >= 100) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] >= 105) & (hsv[:, :, 2] >= 55))
    )
    return (float(np.mean(sky[:140, :])), float(np.mean(sky[140:, :])))


def _compute_pitch_dy(frame: np.ndarray, by: int, err_x: float, pitch_sign: int) -> int:
    """Closed-loop vertical pitch adjustment anchored to BOTH the beacon and sky horizon.

    Prevents tilting upward into the sky when standing directly below an elevated NPC
    (e.g. 1m under 艾莎莎尼 at the foot of the pier) where `by` stays high even at level pitch.
    Standard non-inverted third-person PC camera (`pitch_sign = +1`):
    - `dy < 0` (mouse up) tilts camera UP toward horizon -> beacon moves DOWN (`by` increases).
    - `dy > 0` (mouse down) tilts camera DOWN toward ground -> beacon moves UP (`by` decreases).
    """
    sky_top, sky_mid = _sky_band_ratios(frame)
    # 1. Hard sky-gazing guard: if sky fills the middle band, always pitch back DOWN to see ground/pier/water.
    if sky_mid >= 0.48:
        step = int(max(32, min(85, (sky_mid - 0.30) * 140.0)))
        return step * pitch_sign
    # 2. Only pitch UP if the camera is genuinely pitched down toward the floor (very little sky in top band).
    if by < BEACON_PITCH_MIN_Y and sky_top < 0.28 and sky_mid < 0.15:
        step = int(max(18, min(85, (BEACON_PITCH_TARGET_Y - by) * 0.42)))
        return -step * pitch_sign
    # 3. Pitch DOWN if beacon is low ahead while plenty of sky is visible above.
    if BEACON_PITCH_MAX_Y < by <= BEACON_BEHIND_Y and abs(err_x) <= 210 and sky_top >= 0.35:
        step = int(max(18, min(85, (by - BEACON_PITCH_TARGET_Y) * 0.40)))
        return step * pitch_sign
    return 0


def _is_dialogue_open(frame: np.ndarray) -> bool:
    """Fast warm-cream dialogue bubble check matching exploration.py."""
    rx, ry, rw, rh = DIALOGUE_BUBBLE_ROI
    roi = frame[ry : ry + rh, rx : rx + rw]
    b, g, r = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    cream = (r >= 220) & (g >= 210) & (b >= 175) & (r >= b)
    return float(np.mean(cream)) >= 0.55


_CJK_SPEAKER_RE = re.compile(r"^[\u4e00-\u9fff]{2,5}$")
_SPEAKER_SENTENCE_PUNCT = frozenset("。！？!?，,、；;…")
_NON_SPEAKER_LABELS = frozenset({
    "请输入", "取消", "确认", "确定", "跳过", "继续", "对话", "提示", "自动", "历史", "关闭", "返回",
})


def dialogue_speaker_compatible(runtime: Runtime, frame: np.ndarray, target_name: str) -> bool:
    """False only when the open dialogue's name plate clearly shows someone other than the target.

    An empty or unreadable plate counts as compatible (upstream MaaPetit PR #33).
    """
    ocr_fn = getattr(runtime, "ocr", None)
    if not target_name or not callable(ocr_fn):
        return True
    hits = ocr_fn(roi=DIALOGUE_SPEAKER_ROI, frame=frame)
    texts = [str(getattr(h, "text", "")).strip() for h in (hits or ()) if str(getattr(h, "text", "")).strip()]
    if not texts:
        return True
    if any(prompt_names_target(text, target_name) == "target" for text in texts):
        return True
    other = ""
    for text in texts:
        hit = match_neighbor(text, navigable_only=False)
        if hit is not None and prompt_names_target(hit.name, target_name) != "target":
            other = hit.name
            break
        compact = "".join(text.split())
        if any(ch in _SPEAKER_SENTENCE_PUNCT for ch in compact):
            continue
        cleaned = compact.strip("[]【】()（）·:：-—「」『』")
        if cleaned not in _NON_SPEAKER_LABELS and _CJK_SPEAKER_RE.match(cleaned):
            other = cleaned
            break
    if not other:
        return True
    log_fn = getattr(runtime, "log", None)
    if callable(log_fn):
        log_fn(f"寻路中止：当前已打开非目标友邻「{other}」的对话（目标「{target_name}」）。")
    return False


class BeaconNavigator:
    """Closed-loop 3D visual-servoing navigator tracking 《星布谷地》's cyan bullseye beacon."""

    def __init__(self, runtime: Runtime, *, sprint: bool | None = None):
        self.runtime = runtime
        self.sprint = auto_sprint_enabled(getattr(runtime, "context", None)) if sprint is None else bool(sprint)
        self._beacon_tpl = _load_bgr("nav/beacon_bullseye.png")
        self._beacon_mask = (
            _circular_mask(*self._beacon_tpl.shape[:2]) if self._beacon_tpl is not None else None
        )
        self._f_tpl = _load_bgr("exploration/interact_f.png")

    def detect_beacon(self, frame: np.ndarray) -> tuple[int, int, float] | None:
        return _match_template(
            frame,
            self._beacon_tpl,
            BEACON_SEARCH_ROI,
            threshold=BEACON_THRESHOLD,
            mask=self._beacon_mask,
            min_patch_std=BEACON_MIN_PATCH_STD,
        )

    def beacon_meters(
        self, frame: np.ndarray, beacon: tuple[int, int, float] | None = None,
    ) -> float | None:
        """Distance printed under the cyan beacon (``0m`` counts), or ``None`` when unreadable."""
        beacon = beacon if beacon is not None else self.detect_beacon(frame)
        if beacon is None:
            return None
        bx, by, _ = beacon
        roi = (max(0, bx - BEACON_LABEL_W // 2), max(0, by + BEACON_LABEL_DY), BEACON_LABEL_W, BEACON_LABEL_H)
        for hit in self.runtime.ocr(roi=roi, frame=frame) or ():
            meters = parse_beacon_meters(str(getattr(hit, "text", "")))
            if meters is not None:
                return meters
        return None

    def detect_target_interact(self, frame: np.ndarray, target_name: str) -> bool:
        """True when `[F] <target_name>` interaction capsule is visible."""
        f_hit = _match_template(frame, self._f_tpl, INTERACT_F_ROI, threshold=INTERACT_F_THRESHOLD)
        if f_hit is None:
            return False
        _, fy, _ = f_hit
        pill_roi = (862, max(0, fy - 24), 250, 48)
        if not target_name:
            return True
        if _LATIN_NAME_RE.search(target_name):
            # Latin names are compared whole (with one-letter OCR slack): two-letter
            # slices such as "Mo"/"ai" for Mobai match almost any prompt text.
            hits = self.runtime.ocr(roi=pill_roi, frame=frame)
            text = " ".join(str(getattr(hit, "text", "")).strip() for hit in hits or ())
            return prompt_names_target(text, target_name) == "target"
        # Match full name or 2-char slice for mild OCR noise tolerance (e.g. 艾莎莎尼 -> 莎莎尼).
        keywords: list[str] = [target_name]
        if len(target_name) >= 3:
            keywords.append(target_name[:2])
            keywords.append(target_name[-2:])
        return self.runtime.find_text(tuple(keywords), roi=pill_roi, frame=frame) is not None

    def _tap_key(self, adapter: ForegroundInput, vk: int, hold_s: float = 0.05) -> None:
        if self.runtime.stopped or not adapter.foreground():
            return
        try:
            self.runtime.controller.post_key_down(vk).wait()
            wall_time.sleep(hold_s)
        finally:
            self.runtime.controller.post_key_up(vk).wait()

    def _flank_unstick(
        self,
        adapter: ForegroundInput,
        direction: int,
        back_s: float,
        side_s: float,
        target_name: str,
        *,
        pitch_nudge_dy: int = 0,
        clear_shoreline_water: bool = False,
        max_back_s: float = 0.0,
        allow_post_back_reorient: bool = True,
    ) -> tuple[bool, int]:
        """Back cleanly inland (`S`), then run strictly 90-deg perpendicular (`D`/`A`, no `W`).

        Re-checks ocean side from the unobstructed dry-beach view *after* backing up `S`,
        so both left-corner (flank right `D`) and right-corner (flank left `A`) traps pick
        the true ramp direction accurately.
        Returns `(arrived, actual_direction)`.
        """
        back_b = Binding("key", VK_S)
        hard_back_limit = max(back_s, max_back_s) if clear_shoreline_water else back_s
        actual_dir = 1 if direction >= 0 else -1

        adapter.release()
        try:
            # 1. Back straight out onto dry open ground (long enough to clear the entire 5m pier bridge wall).
            adapter._down(back_b)
            back_start = wall_time.monotonic()
            dry_since: float | None = None
            while True:
                if self.runtime.stopped:
                    return (False, actual_dir)
                elapsed = wall_time.monotonic() - back_start
                if elapsed >= hard_back_limit:
                    break
                frame = self.runtime.capture()
                if self.detect_target_interact(frame, target_name):
                    return (True, actual_dir)
                if clear_shoreline_water:
                    _, _, water_tot = _shoreline_water_metrics(frame)
                    if water_tot < 0.05:
                        if dry_since is None:
                            dry_since = wall_time.monotonic()
                        elif elapsed >= back_s and wall_time.monotonic() - dry_since >= 0.70:
                            break
                    else:
                        dry_since = None
                elif elapsed >= back_s:
                    break
                wall_time.sleep(0.10)
            adapter._up(back_b)

            if pitch_nudge_dy != 0:
                relative_camera(self.runtime.controller, 0, pitch_nudge_dy)
                wall_time.sleep(0.06)

            # Re-evaluate ocean side from the clear dry-beach vantage point after backing away from the pier wall.
            if allow_post_back_reorient:
                post_frame = self.runtime.capture()
                if self.detect_target_interact(post_frame, target_name):
                    return (True, actual_dir)
                post_bias = _water_side_bias(post_frame)
                if post_bias != 0:
                    actual_dir = post_bias

            # 2. Pure 90-deg lateral run (`D` for +1 right, `A` for -1 left; ZERO `W`) across dry sand.
            side_b = Binding("key", VK_D if actual_dir >= 0 else VK_A)
            adapter._down(side_b)
            side_start = wall_time.monotonic()
            prev_side_frame = self.runtime.capture()
            prev_side_at = side_start
            side_stall_ticks = 0
            while wall_time.monotonic() - side_start < side_s:
                if self.runtime.stopped:
                    return (False, actual_dir)
                frame = self.runtime.capture()
                if self.detect_target_interact(frame, target_name):
                    return (True, actual_dir)
                if _has_jump_prompt(frame, vertical_scale=self.runtime.capture_vertical_scale):
                    self._tap_key(adapter, VK_SPACE)
                now = wall_time.monotonic()
                if now - prev_side_at >= 0.30:
                    if _scene_motion(prev_side_frame, frame) < 1.8:
                        side_stall_ticks += 1
                        if side_stall_ticks >= 3:
                            break
                    else:
                        side_stall_ticks = 0
                    prev_side_frame = frame
                    prev_side_at = now
                wall_time.sleep(0.10)
            adapter._up(side_b)

            # 3. Gently turn camera back toward the target so the main loop lines up straight up the ramp.
            relative_camera(self.runtime.controller, -190 if actual_dir >= 0 else 190, 0)
            wall_time.sleep(0.08)
        finally:
            adapter.release()
        return (False, actual_dir)

    def navigate_to(
        self,
        target_name: str,
        *,
        timeout_s: float = 65.0,
        arrival_check_fn: Callable[[np.ndarray], bool] | None = None,
        near_arrival_m: float | None = None,
    ) -> bool:
        """Steer (and with Auto-Sprint, sprint) toward the active cyan tracking beacon until `[F] <target_name>` appears.

        With ``near_arrival_m``, two beacon labels in a row at or under that distance
        also count as arrival, and so does such a label when time runs out. A
        neighbor who keeps walking shows the prompt only for a moment; the caller's
        approach step does the last turn and step.
        """
        with task_movement():
            return self._navigate(
                target_name, timeout_s=timeout_s, arrival_check_fn=arrival_check_fn, near_arrival_m=near_arrival_m,
            )

    def _navigate(
        self,
        target_name: str,
        *,
        timeout_s: float,
        arrival_check_fn: Callable[[np.ndarray], bool] | None,
        near_arrival_m: float | None = None,
    ) -> bool:
        if self._beacon_tpl is None:
            self.runtime.log("缺少寻路信标模板（nav/beacon_bullseye.png），无法执行自动寻路。")
            return False

        self.runtime._foreground_guard(require_foreground=True)
        adapter = self.runtime._foreground_input()
        fwd_b = Binding("key", VK_W)

        deadline = task_time.monotonic() + max(15.0, float(timeout_s))
        nav_started_at = wall_time.monotonic()
        last_arrival_chk_at = 0.0
        last_err_x: float = 0.0
        pitch_sign: int = 1
        pending_pitch: tuple[int, int] | None = None  # (dy_sent, prev_by)
        wrong_pitch_streak = 0
        last_sprint_toggle = 0.0
        last_jump_at = 0.0
        last_unstick_at = 0.0
        prev_motion_frame: np.ndarray | None = None
        prev_motion_at = 0.0
        free_motion_since: float | None = None
        stall_ticks = 0
        flank_attempts = 0
        last_flank_dir = 0
        same_dir_fails = 0
        lost_sweeps = 0
        behind_ticks = 0
        walking_forward = False
        walk_started_at = 0.0
        suppress_sprint_until = 0.0
        last_sprint_cancel_at = -1e9
        last_beacon_at = 0.0
        nudged_after_loss = False
        last_near_check_at = 0.0
        near_reads = 0

        try:
            while not self.runtime.stopped and task_time.monotonic() < deadline:
                self.runtime._foreground_guard(require_foreground=True)
                frame = self.runtime.capture()
                vertical_scale = self.runtime.capture_vertical_scale

                # A conversation already open counts as arrival only with a compatible name plate.
                if _is_dialogue_open(frame):
                    adapter.release()
                    return dialogue_speaker_compatible(self.runtime, frame, target_name)

                # 1. Arrival check: `[F] <target_name>` visible. While moving, stop and look
                # again: momentum can carry the character out of the interact zone.
                if self.detect_target_interact(frame, target_name):
                    if walking_forward:
                        adapter.release()
                        walking_forward = False
                        prev_motion_frame = None
                        free_motion_since = None
                        wall_time.sleep(ARRIVAL_SETTLE_S)
                        settled = self.runtime.capture()
                        if _is_dialogue_open(settled):
                            return dialogue_speaker_compatible(self.runtime, settled, target_name)
                        if self.detect_target_interact(settled, target_name):
                            return True
                        suppress_sprint_until = wall_time.monotonic() + SUPPRESS_SPRINT_AFTER_NEAR_S
                        continue
                    adapter.release()
                    return True

                # 2. 可选提前到达回调（如内陆返海看到下视野近岸海面）与跳跃提示检测。
                now = wall_time.monotonic()
                if (
                    callable(arrival_check_fn)
                    and (now - nav_started_at) >= 3.0
                    and (now - last_arrival_chk_at) >= 0.8
                ):
                    last_arrival_chk_at = now
                    if arrival_check_fn(frame):
                        adapter.release()
                        return True
                if now - last_jump_at >= 0.55 and _has_jump_prompt(
                    frame, vertical_scale=self.runtime.capture_vertical_scale
                ):
                    self._tap_key(adapter, VK_SPACE)
                    last_jump_at = now

                # 3. Locate cyan bullseye beacon.
                beacon = self.detect_beacon(frame)
                if beacon is None:
                    if walking_forward:
                        adapter._up(fwd_b)
                        walking_forward = False
                    # The beacon fades right next to the neighbor: if it was just centered and
                    # there is no water ahead, walk the last ~0.8 m slowly instead of sweeping.
                    if (
                        not nudged_after_loss
                        and last_beacon_at > 0.0
                        and (now - last_beacon_at) <= 2.0
                        and abs(last_err_x) <= 140.0
                        and _shoreline_water_metrics(frame)[2] < 0.08
                    ):
                        nudged_after_loss = True
                        suppress_sprint_until = now + SUPPRESS_SPRINT_AFTER_NEAR_S
                        last_sprint_cancel_at = -1e9
                        if _is_sprinting(frame, vertical_scale=vertical_scale):
                            self._tap_key(adapter, VK_LSHIFT, hold_s=0.04)
                            last_sprint_toggle = now
                            last_sprint_cancel_at = now
                        adapter._down(fwd_b)
                        try:
                            for _ in range(2):
                                if self.runtime.stopped:
                                    break
                                wall_time.sleep(0.12)
                                probe = self.runtime.capture()
                                if _is_dialogue_open(probe) or self.detect_target_interact(probe, target_name):
                                    break
                        finally:
                            adapter._up(fwd_b)
                        wall_time.sleep(0.14)
                        settled = self.runtime.capture()
                        if _is_dialogue_open(settled):
                            adapter.release()
                            return dialogue_speaker_compatible(self.runtime, settled, target_name)
                        if self.detect_target_interact(settled, target_name):
                            adapter.release()
                            return True
                        prev_motion_frame = None
                        free_motion_since = None
                        pending_pitch = None
                        continue
                    lost_sweeps += 1
                    if lost_sweeps > 12:
                        # If tracking banner vanished, maybe we already arrived right next to NPC.
                        if self.runtime.find_text("正在寻找", roi=(15, 130, 260, 120), frame=frame) is None:
                            if _is_dialogue_open(frame):
                                return dialogue_speaker_compatible(self.runtime, frame, target_name)
                            return self.detect_target_interact(frame, target_name)
                        lost_sweeps = 0
                    # Combine horizontal sweep with gentle vertical pitch recovery in case camera stared at floor/sky.
                    sweep_dy = 0
                    if lost_sweeps in (1, 2):
                        sweep_dy = -90 * pitch_sign
                    elif lost_sweeps in (4, 5):
                        sweep_dy = 90 * pitch_sign
                    relative_camera(self.runtime.controller, 280, sweep_dy)
                    wall_time.sleep(0.14)
                    prev_motion_frame = None
                    pending_pitch = None
                    continue
                lost_sweeps = 0
                last_beacon_at = now
                nudged_after_loss = False
                bx, by, _ = beacon
                err_x = float(bx - 640)

                if near_arrival_m is not None and now - last_near_check_at >= NEAR_CHECK_GAP_S:
                    last_near_check_at = now
                    meters = self.beacon_meters(frame, beacon)
                    near_reads = near_reads + 1 if meters is not None and meters <= near_arrival_m else 0
                    if near_reads >= 2:
                        adapter.release()
                        self.runtime.log(f"信标显示 {meters:g} 米，视为已到达。")
                        return True

                # Auto-verify camera Y-axis polarity (handles inverted vertical mouse settings gracefully).
                if pending_pitch is not None:
                    sent_dy, prev_by = pending_pitch
                    pending_pitch = None
                    if abs(err_x) <= 200 and 110 <= prev_by <= 515:
                        delta_by = by - prev_by
                        expected_dir = -1 if (sent_dy * pitch_sign) > 0 else 1
                        if delta_by * expected_dir <= -18:
                            wrong_pitch_streak += 1
                            if wrong_pitch_streak >= 2:
                                pitch_sign = -pitch_sign
                                wrong_pitch_streak = 0
                        elif delta_by * expected_dir >= 10:
                            wrong_pitch_streak = 0

                # 4. Large heading error or beacon at bottom edge (behind player or camera looking at sky): turn in place.
                # Line up tighter before starting off than mid-walk, so walking does not stop and start.
                align_limit = 240 if walking_forward else BEACON_START_WALK_ERR_X
                if abs(err_x) > align_limit or by > BEACON_BEHIND_Y:
                    if walking_forward:
                        adapter._up(fwd_b)
                        walking_forward = False
                    if by > BEACON_BEHIND_Y:
                        behind_ticks += 1
                        # Nudge pitch down once in case camera is staring at sky; keep yawing if target is truly behind.
                        dx = 300 if err_x >= 0 else -300
                        dy = 75 * pitch_sign if behind_ticks == 1 else 0
                    else:
                        behind_ticks = 0
                        dx = int(max(-360, min(360, err_x * 0.48)))
                        min_step = 120 if abs(err_x) > 150 else 75
                        if abs(dx) < min_step:
                            dx = min_step if err_x >= 0 else -min_step
                        dy = _compute_pitch_dy(frame, by, err_x, pitch_sign)
                    relative_camera(self.runtime.controller, dx, dy)
                    last_err_x = err_x
                    prev_motion_frame = None
                    free_motion_since = None
                    wall_time.sleep(0.11)
                    continue
                behind_ticks = 0

                # 5. Proportional fine camera yaw + closed-loop vertical pitch while running forward.
                dx = 0
                if abs(err_x) > 34:
                    gain = 0.20 if (last_err_x * err_x < 0 and abs(last_err_x) < 220) else 0.34
                    cand_dx = int(max(-190, min(190, err_x * gain)))
                    if abs(cand_dx) >= 12:
                        dx = cand_dx
                dy = _compute_pitch_dy(frame, by, err_x, pitch_sign)
                if dx != 0 or dy != 0:
                    relative_camera(self.runtime.controller, dx, dy)
                    if abs(dy) >= 24 and abs(dx) <= 90 and 115 <= by <= 510:
                        pending_pitch = (dy, by)
                last_err_x = err_x

                # 6. Hold W to run toward the beacon. After a near miss, leave sprint first.
                sprinting = _is_sprinting(frame, vertical_scale=vertical_scale)
                if now < suppress_sprint_until and sprinting and (now - last_sprint_cancel_at) >= 0.45:
                    self._tap_key(adapter, VK_LSHIFT, hold_s=0.04)
                    last_sprint_toggle = now
                    last_sprint_cancel_at = now
                    sprinting = False
                if not walking_forward:
                    adapter._down(fwd_b)
                    walking_forward = True
                    walk_started_at = now
                    prev_motion_frame = frame
                    prev_motion_at = now
                    free_motion_since = None
                    stall_ticks = 0

                # 7. With Auto-Sprint on, enable sprint via LShift (toggle) on open runs, staying controlled right after pier unsticking.
                if (
                    self.sprint
                    and not sprinting
                    and (now - walk_started_at) >= SPRINT_MIN_WALK_S
                    and now >= suppress_sprint_until
                    and now - last_sprint_toggle >= 1.8
                    and now - last_unstick_at >= 3.0
                    and flank_attempts == 0
                    and by < 275
                ):
                    self._tap_key(adapter, VK_LSHIFT, hold_s=0.04)
                    last_sprint_toggle = now

                # 8. Static-world stall detection (no false triggers on open runs; deep inland retreat at pier L-corner).
                if now - prev_motion_at >= 0.30:
                    motion = _scene_motion(prev_motion_frame, frame)
                    prev_motion_frame = frame
                    prev_motion_at = now
                    if motion < 2.2:
                        stall_ticks += 1
                        free_motion_since = None
                    else:
                        stall_ticks = 0
                        if motion > 4.5:
                            if free_motion_since is None:
                                free_motion_since = now
                            elif now - free_motion_since >= 7.0:
                                # Only reset unstick memory after genuine sustained progress (not 2s return into same pier).
                                flank_attempts = 0
                                same_dir_fails = 0
                        else:
                            free_motion_since = None

                    _, _, shore_water = _shoreline_water_metrics(frame)
                    water_bias = _water_side_bias(frame)
                    in_pier_water = shore_water >= 0.10
                    near_pier = in_pier_water or water_bias != 0

                    if stall_ticks == 3 and not near_pier:
                        # Inland quick recovery: try jumping over a small bush/ledge before flanking.
                        self._tap_key(adapter, VK_SPACE)
                        last_jump_at = now
                    elif stall_ticks >= (4 if near_pier else 5):
                        # Persistent blocker:
                        # - Symmetrically supports BOTH left-side (water on left -> D right) and
                        #   right-side (water on right -> A left) pier corners!
                        # - Re-checks ocean side after backing out of the clipped pier corner onto dry sand.
                        # - Guarantees direction flip if the same side fails twice or water bias is ambiguous.
                        flank_attempts += 1
                        force_flip = same_dir_fails >= 2 and last_flank_dir != 0
                        if force_flip:
                            direction = -last_flank_dir
                        elif water_bias != 0:
                            direction = water_bias
                        elif last_flank_dir != 0:
                            direction = -last_flank_dir
                        else:
                            direction = 1

                        speed_scale = 0.65 if _is_sprinting(frame, vertical_scale=vertical_scale) else 1.0
                        if in_pier_water:
                            back_s = (1.75, 2.25, 2.50, 2.75)[min(flank_attempts - 1, 3)] * speed_scale
                            max_back_s = (2.85, 3.35, 3.60, 3.90)[min(flank_attempts - 1, 3)] * speed_scale
                            side_s = (1.65, 2.35, 1.95, 2.90)[min(flank_attempts - 1, 3)] * speed_scale
                        elif near_pier:
                            back_s = (1.20, 1.70, 2.00, 2.20)[min(flank_attempts - 1, 3)] * speed_scale
                            max_back_s = back_s
                            side_s = (1.55, 2.25, 1.90, 2.80)[min(flank_attempts - 1, 3)] * speed_scale
                        else:
                            back_s = (0.70, 1.05, 1.30, 1.15)[min(flank_attempts - 1, 3)] * speed_scale
                            max_back_s = back_s
                            side_s = (1.25, 1.85, 1.65, 2.35)[min(flank_attempts - 1, 3)] * speed_scale

                        sky_top, sky_mid = _sky_band_ratios(frame)
                        if sky_mid >= 0.42:
                            pitch_nudge = 85 * pitch_sign
                        elif by < 140 and sky_top < 0.25 and sky_mid < 0.15:
                            pitch_nudge = -45 * pitch_sign
                        else:
                            pitch_nudge = 0
                        walking_forward = False
                        arrived, used_dir = self._flank_unstick(
                            adapter,
                            direction,
                            back_s,
                            side_s,
                            target_name,
                            pitch_nudge_dy=pitch_nudge,
                            clear_shoreline_water=in_pier_water,
                            max_back_s=max_back_s,
                            allow_post_back_reorient=not force_flip,
                        )
                        if arrived:
                            wall_time.sleep(ARRIVAL_SETTLE_S)
                            settled = self.runtime.capture()
                            if _is_dialogue_open(settled):
                                return dialogue_speaker_compatible(self.runtime, settled, target_name)
                            if self.detect_target_interact(settled, target_name):
                                return True
                            suppress_sprint_until = wall_time.monotonic() + SUPPRESS_SPRINT_AFTER_NEAR_S
                            last_sprint_cancel_at = -1e9
                            last_unstick_at = wall_time.monotonic()
                            stall_ticks = 0
                            prev_motion_frame = None
                            free_motion_since = None
                            continue
                        if used_dir == last_flank_dir:
                            same_dir_fails += 1
                        else:
                            last_flank_dir = used_dir
                            same_dir_fails = 1
                        last_unstick_at = wall_time.monotonic()
                        stall_ticks = 0
                        prev_motion_frame = None
                        free_motion_since = None
                        continue

                wall_time.sleep(0.10)
        finally:
            adapter.release()
        if near_arrival_m is not None and not self.runtime.stopped:
            meters = self.beacon_meters(self.runtime.capture())
            if meters is not None and meters <= near_arrival_m:
                self.runtime.log(f"寻路超时，但信标显示 {meters:g} 米，视为已到达。")
                return True
        return False


def parse_beacon_meters(text: str) -> float | None:
    """``0m`` / ``12 m`` / ``3米`` under the beacon. Unlike the ring label, 0 is a real reading."""
    match = _BEACON_METERS_RE.search(_ZERO_BEFORE_M_RE.sub("0", text or ""))
    return float(match.group(1)) if match else None


_QUEST_TRACK_KEYWORDS = ("追踪", "Track", "追蹤", "追跡")
# Map view above the neighbor portraits and below the header.
_MAP_PIN_ROI = (100, 80, 1080, 400)
# Gold of the quest pin's ring (hue about 40-60 degrees); orange player arrow and lime grass fall outside.
_PIN_HSV_LO = (17, 140, 170)
_PIN_HSV_HI = (32, 255, 255)
_PIN_MIN_PX = 12
_PIN_MAX_PX = 56


def find_map_quest_pin(frame: np.ndarray | None) -> tuple[int, int] | None:
    """Center of the quest pin on the open map: a round gold ring with a hollow (dark) middle.

    Lime grass and sand sit next to gold in hue, and grass patches are far larger
    than the pin, so blobs are scored by roundness and a dark middle, not by size.
    """
    if frame is None or getattr(frame, "ndim", 0) != 3:
        return None
    x0, y0, width, height = _MAP_PIN_ROI
    crop = frame[y0 : min(frame.shape[0], y0 + height), x0 : min(frame.shape[1], x0 + width)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gold = cv2.inRange(hsv, _PIN_HSV_LO, _PIN_HSV_HI)
    contours, _ = cv2.findContours(gold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: tuple[float, int, int] | None = None
    for contour in contours:
        bx, by, bw, bh = cv2.boundingRect(contour)
        if not (_PIN_MIN_PX <= bw <= _PIN_MAX_PX and _PIN_MIN_PX <= bh <= _PIN_MAX_PX):
            continue
        if not 0.7 <= bw / float(bh) <= 1.4:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0:
            continue
        roundness = 4.0 * np.pi * float(cv2.contourArea(contour)) / (perimeter * perimeter)
        if roundness < 0.55:
            continue
        cx, cy = bx + bw // 2, by + bh // 2
        r = max(1, min(bw, bh) // 6)
        middle = (slice(cy - r, cy + r + 1), slice(cx - r, cx + r + 1))
        if float((gold[middle] > 0).mean()) > 0.5:
            continue
        ring_v = float(hsv[by : by + bh, bx : bx + bw, 2][gold[by : by + bh, bx : bx + bw] > 0].mean())
        darkness = max(0.0, 1.0 - float(hsv[middle][..., 2].mean()) / max(ring_v, 1.0))
        score = roundness + 0.5 * darkness
        if best is None or score > best[0]:
            best = (score, x0 + cx, y0 + cy)
    return (best[1], best[2]) if best is not None else None


def _click_yellow_map_pin(runtime: Runtime) -> bool:
    """Click the quest pin on the open map, if one is visible."""
    pin = find_map_quest_pin(runtime.capture())
    if pin is None:
        runtime.log("地图上没有找到任务图标（金色圆环）。")
        return False
    runtime.click(pin[0], pin[1], post_delay=0.7)
    return True


def start_active_quest_tracking(runtime: Runtime) -> bool:
    """Open the map and turn on tracking for the current quest, then close it.

    Same steps as Nav_CustomNpc (open map, select a target, press Track) except
    the target is the quest pin or an already-offered Track button, not a
    neighbor portrait. Does not click Cancel if tracking is already on.
    """
    if _enter_map_for_tracking(runtime, "") == "failed":
        runtime.log("未能打开地图界面，无法追踪当前任务。")
        return False
    frame = runtime.capture()
    if runtime.find_text(_TRACK_CANCEL_KEYWORDS, roi=MAP_TRACK_BTN_ROI, frame=frame) is not None:
        runtime.log("地图上的任务追踪已经开着，直接跟随青色信标。")
        return _close_map_safe(runtime)
    _click_yellow_map_pin(runtime)
    frame = runtime.capture()
    clicked = None
    if callable(getattr(runtime, "click_text", None)):
        clicked = runtime.click_text(
            _QUEST_TRACK_KEYWORDS, roi=MAP_TRACK_BTN_ROI, post_delay=0.7, frame=frame,
        )
    if clicked is None and runtime.find_text(_QUEST_TRACK_KEYWORDS, roi=MAP_TRACK_BTN_ROI, frame=frame) is None:
        runtime.log("地图上没有找到任务追踪按钮或任务图标。")
        _close_map_safe(runtime)
        return False
    if clicked is None:
        runtime.click(MAP_TRACK_BTN_FALLBACK[0], MAP_TRACK_BTN_FALLBACK[1], post_delay=0.7)
    runtime.log("已打开地图并开始追踪当前任务。")
    return _close_map_safe(runtime)


def follow_active_quest_beacon(
    runtime: Runtime,
    *,
    timeout_s: float = 70.0,
    arrival_check_fn: Callable[[np.ndarray], bool] | None = None,
) -> str:
    """Track the active quest from the map, then walk the cyan beacon.

    Returns ``reached``, ``map_track_failed``, or ``timeout``.
    """
    if not start_active_quest_tracking(runtime):
        return "map_track_failed"
    if BeaconNavigator(runtime).navigate_to(
        "", timeout_s=timeout_s, arrival_check_fn=arrival_check_fn,
    ):
        runtime.log("已跟随任务信标到达。")
        return "reached"
    runtime.log("跟随任务信标超时。")
    return "timeout"


def navigate_to_named_neighbor(
    runtime: Runtime,
    target_name: str,
    *,
    timeout_s: float = 70.0,
    category: str = "友邻",
    near_arrival_m: float | None = None,
) -> str:
    """Open the map, track ``target_name``, and walk the cyan bullseye.

    This is the Nav_CustomNpc path. The bullseye is a cyan map beacon, not the
    yellow quest ring, so the two detectors stay separate.

    Returns ``reached``, ``map_track_failed``, or ``timeout``.
    """
    runtime.log(f"开始自动寻路寻找友邻「{target_name}」……")
    if not start_map_tracking(runtime, target_name, category=category):
        return "map_track_failed"
    if BeaconNavigator(runtime).navigate_to(target_name, timeout_s=timeout_s, near_arrival_m=near_arrival_m):
        runtime.log(f"【自动寻路】已到达「{target_name}」身边。")
        return "reached"
    runtime.log(f"【自动寻路】未能在限时内到达「{target_name}」，请检查周边地形。")
    return "timeout"


def travel_to_bazaar(runtime: Runtime, *, timeout_s: float = 70.0) -> bool:
    """Navigate to 艾莎莎尼 via Map beacon tracking, talk to her, and teleport to 星空街市."""
    frame = runtime.capture()
    if is_in_bazaar(runtime, frame):
        runtime.log("当前已在星空街市，无需重复传送。")
        return True

    runtime.log("开始自动寻路前往星空街市（地图追踪 → 艾莎莎尼 → 对话传送）……")
    if not start_map_tracking(runtime, "艾莎莎尼", category="友邻"):
        return False

    nav = BeaconNavigator(runtime)
    if not nav.navigate_to("艾莎莎尼", timeout_s=timeout_s):
        runtime.log("自动寻路未能靠近艾莎莎尼，请检查是否被复杂地形阻挡。")
        return False

    # Interact with 艾莎莎尼 and choose option 1 ("去星空街市，逛街！"), then advance dialogue to depart.
    runtime.press_key(VK_F, post_delay=0.95)
    selected_bazaar = False
    for _ in range(16):
        if runtime.stopped:
            return False
        frame = runtime.capture()
        if is_in_bazaar(runtime, frame):
            runtime.log("已到达星空街市。")
            return True

        # Look for the top bazaar teleport option first.
        opt = runtime.find_text(("去星空街市", "星空街市", "逛街"), roi=DIALOGUE_CHOICE_ROI, frame=frame)
        if opt is not None:
            runtime.click_box(opt.box, post_delay=0.95)
            selected_bazaar = True
            continue
        if (
            not selected_bazaar
            and runtime.find_text(("有其他的事", "没什么事", "再见"), roi=DIALOGUE_CHOICE_ROI, frame=frame) is not None
        ):
            # Fallback to the top option capsule center if OCR missed its text.
            runtime.click(980, 326, post_delay=0.95)
            selected_bazaar = True
            continue

        if _is_dialogue_open(frame):
            runtime.press_key(VK_F, post_delay=0.7)
            continue

        if selected_bazaar:
            # Waiting for teleport cutscene / loading screen to finish.
            if runtime.wait_for_text("街市导览", roi=BAZAAR_HUD_ROI, timeout=22.0) is not None:
                runtime.log("已成功传送到达星空街市。")
                return True
            break

        # Dialogue didn't open yet: try F once more if prompt is still present.
        if nav.detect_target_interact(frame, "艾莎莎尼"):
            runtime.press_key(VK_F, post_delay=0.9)
        else:
            runtime.sleep(0.5)

    arrived = is_in_bazaar(runtime, runtime.capture())
    if arrived:
        runtime.log("已成功传送到达星空街市。")
    else:
        runtime.log("与艾莎莎尼对话后未检测到到达星空街市，请检查画面状态。")
    return arrived
