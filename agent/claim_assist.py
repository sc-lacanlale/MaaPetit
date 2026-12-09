"""Shared zero-OCR pre-screen & claiming helpers for 足迹手册 and 万象收藏.

Kept in a registration-free module so both standalone daily claim tasks
(`agent/action/claim_tasks.py`) and resident assist (`agent/daily/exploration.py`)
share the exact same calibrated ROIs, cached templates, and safe claiming loops
without re-running `@agent_action`.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import time as wall_time

import cv2
import numpy as np

from daily.runtime import RESOURCE
from game_text import text_has_any

# Calibrated 1280x720 ROIs for 足迹手册 (Loomi Footprints).
FOOTPRINTS_HEADER_ROI = (30, 15, 260, 75)
FOOTPRINTS_HEADER_KEYWORDS = ("足迹手册", "络米足迹", "常驻")
FOOTPRINTS_TOP_TABS_ROI = (25, 10, 425, 68)
FOOTPRINTS_DAILY_TAB_BADGE_ROI = (260, 0, 220, 68)
FOOTPRINTS_DAILY_HINT_ROI = (20, 175, 920, 115)
FOOTPRINTS_DAILY_ANIM_ROI = (40, 180, 1180, 460)
FOOTPRINTS_DAILY_REWARD_ROI = (860, 400, 400, 240)
FOOTPRINTS_HUD_ENTRY_ROI = (900, 0, 380, 100)
FOOTPRINTS_HUD_BADGE_ROI = (880, 0, 400, 44)
FOOTPRINTS_HUD_BADGE_THRESHOLD = 0.68
FOOTPRINTS_HUD_ENTRY_KEYWORDS = ("络米足迹", "足迹", "足跡", "Footprints", "Loomi")
FOOTPRINTS_HUD_FORBID_KEYWORDS = ("街市导览", "导览", "活动中心", "活动", "星海唤舟", "星湾", "星球建设", "背包")
FOOTPRINTS_HUD_MAIN_KEYWORDS = ("星湾", "络米足迹", "背包", "街市导览", "Footprints", "Backpack")
FOOTPRINTS_HUD_CLOSE_X_ROI = (1150, 0, 130, 100)
FOOTPRINTS_HUD_CLOSE_X_FALLBACK = (1222, 40)
FOOTPRINTS_SIDEBAR_ROI = (40, 68, 105, 632)
FOOTPRINTS_CARDS_ROI = (140, 100, 1030, 610)
FOOTPRINTS_JUMP_UP_ROI = (1135, 145, 115, 105)
FOOTPRINTS_JUMP_UP_PT = (1191, 191)
FOOTPRINTS_JUMP_DOWN_ROI = (1135, 590, 115, 115)
FOOTPRINTS_JUMP_DOWN_PT = (1191, 650)
FOOTPRINTS_SCROLL_PT = (640, 380)
FOOTPRINTS_SCROLL_WHEEL_DELTA = -120
FOOTPRINTS_SCROLL_WHEEL_STEPS = 4
FOOTPRINTS_SCROLL_START = (640, 540)
FOOTPRINTS_SCROLL_END = (640, 240)
FOOTPRINTS_SCROLL_DURATION_MS = 160
FOOTPRINTS_SCROLL_END_HOLD_MS = 300
FOOTPRINTS_SCROLL_POST_DELAY = 0.25

# Calibrated 1280x720 ROIs for 万象收藏 (Encyclopedia).
ENCYCLOPEDIA_HEADER_ROI = (20, 15, 220, 75)
ENCYCLOPEDIA_MAIN_BADGE_ROI = (10, 80, 1250, 620)
ENCYCLOPEDIA_MAIN_TARGETS: tuple[tuple[str, int, int], ...] = (
    ("植物", 584, 238),
    ("杂物", 1014, 244),
    ("家具", 258, 478),
    ("服饰", 872, 399),
    ("生物", 598, 535),
    ("菜肴", 995, 577),
    ("当前收藏值", 147, 655),
)
ENCYCLOPEDIA_TOP_PILL_ROI = (340, 6, 600, 76)
ENCYCLOPEDIA_MILESTONE_BAR_ROI = (280, 608, 940, 98)
ENCYCLOPEDIA_CAPSULE_ROI = (50, 605, 280, 95)
ENCYCLOPEDIA_CAPSULE_PT = (180, 656)
ENCYCLOPEDIA_GROUP_GIFT_ROI = (1110, 82, 85, 535)
# Full category content viewport (above bottom 收集度 capsule/bar at y>=608, covering both
# right-side per-group chests at x~=1140 and all 6 columns of grid-card badges such as 服饰->套装).
ENCYCLOPEDIA_CONTENT_GIFT_ROI = (60, 82, 1165, 526)
ENCYCLOPEDIA_SCROLL_DIFF_ROI = (60, 85, 1160, 520)
ENCYCLOPEDIA_SCROLL_PT = (640, 380)
ENCYCLOPEDIA_SCROLL_WHEEL_DELTA = -120
ENCYCLOPEDIA_SCROLL_WHEEL_STEPS = 5
ENCYCLOPEDIA_SCROLL_START = (640, 540)
ENCYCLOPEDIA_SCROLL_END = (640, 180)
ENCYCLOPEDIA_SCROLL_POST_DELAY = 0.25
ENCYCLOPEDIA_MAX_SCROLL_STEPS = 16
ENCYCLOPEDIA_RETURN_PT = (1222, 40)
ENCYCLOPEDIA_CATEGORY_HEADER_ROI = (70, 15, 220, 75)
ENCYCLOPEDIA_CATEGORY_KEYWORDS = ("生物", "植物", "杂物", "家具", "服饰", "菜肴")
# New-record tally splash ("有XX条新的万象记录" / "其中包含XX条稀有记录") & settlement confirm pill ("确认").
ENCYCLOPEDIA_SETTLE_CONFIRM_ROI = (860, 610, 360, 100)
ENCYCLOPEDIA_SETTLE_TEXT_ROI = (260, 180, 760, 260)
ENCYCLOPEDIA_SETTLE_KEYWORDS = ("新的万象记录", "万象记录", "稀有记录")

# Shared reward overlay detection.
REWARD_POPUP_PROMPT_KEYWORDS = ("点击屏幕继续", "点击空白处继续", "点击任意位置继续", "点击继续")
REWARD_POPUP_TITLE_KEYWORDS = ("获得物品", "恭喜获得")
REWARD_POPUP_PROMPT_ROI = (420, 560, 440, 150)
REWARD_POPUP_TITLE_ROI = (480, 110, 320, 95)

# Union ROI covering all Footprints and Encyclopedia orange gift badges in one pass.
BADGE_SCAN_ROI = (10, 0, 1250, 706)
_ORANGE_BADGE_LOWER = np.array([2, 130, 160], dtype=np.uint8)
_ORANGE_BADGE_UPPER = np.array([20, 255, 255], dtype=np.uint8)
_ORANGE_JUMP_LOWER = np.array([3, 150, 180], dtype=np.uint8)
_ORANGE_JUMP_UPPER = np.array([16, 255, 255], dtype=np.uint8)


def _point_in_roi(pt: tuple[int, int], roi: tuple[int, int, int, int]) -> bool:
    rx, ry, rw, rh = roi
    return rx <= pt[0] < rx + rw and ry <= pt[1] < ry + rh


def filter_badges_in_roi(
    badges: list[tuple[int, int]],
    roi: tuple[int, int, int, int],
    *,
    prioritize_sub_x: int | None = None,
) -> list[tuple[int, int]]:
    """Filter pre-scanned badge centers to `roi` with optional sidebar sub-category ordering."""
    matched = [pt for pt in badges if _point_in_roi(pt, roi)]
    if prioritize_sub_x is not None:
        matched.sort(key=lambda pt: (0 if pt[0] < prioritize_sub_x else 1, pt[1]))
    else:
        matched.sort(key=lambda pt: (pt[0], pt[1]))
    return matched


def find_gift_badges_roi(
    frame: np.ndarray | None,
    tpl: np.ndarray | None,
    roi: tuple[int, int, int, int],
    *,
    threshold: float = 0.76,
    prioritize_sub_x: int | None = None,
) -> list[tuple[int, int]]:
    """Detect deduplicated orange gift badges inside `roi`."""
    if frame is None or tpl is None or frame.ndim != 3:
        return []
    rx, ry, rw, rh = roi
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return []
    crop = frame[ry : ry + rh, rx : rx + rw]
    th, tw = tpl.shape[:2]
    if crop.shape[0] < th or crop.shape[1] < tw:
        return []
    # Fast half-res orange pre-filter: a 20x20 gift badge has ~203 orange px (~50 at 0.5x).
    half = crop[::2, ::2]
    hsv = cv2.cvtColor(half, cv2.COLOR_BGR2HSV)
    if int(cv2.countNonZero(cv2.inRange(hsv, _ORANGE_BADGE_LOWER, _ORANGE_BADGE_UPPER))) < 14:
        return []
    res = cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.where(res >= threshold)
    if ys.size == 0:
        return []
    raw_hits = sorted(
        ((float(res[y, x]), rx + int(x) + tw // 2, ry + int(y) + th // 2) for y, x in zip(ys, xs)),
        reverse=True,
    )
    deduped: list[tuple[int, int]] = []
    for _, px, py in raw_hits:
        if all(abs(px - hx) > 16 or abs(py - hy) > 16 for hx, hy in deduped):
            deduped.append((px, py))
    if prioritize_sub_x is not None:
        deduped.sort(key=lambda pt: (0 if pt[0] < prioritize_sub_x else 1, pt[1]))
    else:
        deduped.sort(key=lambda pt: (pt[0], pt[1]))
    return deduped


def has_orange_jump_btn(frame: np.ndarray | None, roi: tuple[int, int, int, int]) -> bool:
    """Detect the floating orange gift jump arrow on the right edge of 足迹手册."""
    if frame is None or frame.ndim != 3:
        return False
    rx, ry, rw, rh = roi
    if frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return False
    hsv = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, _ORANGE_JUMP_LOWER, _ORANGE_JUMP_UPPER)
    return int(cv2.countNonZero(mask)) >= 220


def frame_changed(prev: np.ndarray | None, curr: np.ndarray, roi: tuple[int, int, int, int]) -> bool:
    if prev is None or prev.shape != curr.shape:
        return True
    rx, ry, rw, rh = roi
    diff = cv2.absdiff(prev[ry : ry + rh, rx : rx + rw], curr[ry : ry + rh, rx : rx + rw])
    return float(np.mean(diff)) > 2.5


def encyclopedia_main_target(bx: int, by: int) -> tuple[str, int, int]:
    """Map an orange gift badge on 万象收藏 main desk to its parent button center (never click the badge!)."""
    best: tuple[float, str, int, int] | None = None
    for name, cx, cy in ENCYCLOPEDIA_MAIN_TARGETS:
        if cx <= bx + 18 and cy >= by - 18:
            dist = ((bx - cx) ** 2 + (by - cy) ** 2) ** 0.5
            if dist <= 150.0 and (best is None or dist < best[0]):
                best = (dist, name, cx, cy)
    if best is not None:
        return (best[1], best[2], best[3])
    return ("分类", max(40, bx - 46), min(680, by + 30))


def is_encyclopedia_bar_expanded(frame: np.ndarray | None) -> bool:
    """Expanded bottom milestone progress bar fills (380..1160, 640..688) with dark brown."""
    if frame is None or frame.ndim != 3 or frame.shape[0] < 688 or frame.shape[1] < 1160:
        return False
    hsv = cv2.cvtColor(frame[640:688, 380:1160], cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 2] < 95)) >= 0.55


def is_encyclopedia_top_tab_selected(frame: np.ndarray | None, tab_x: int) -> bool:
    """Selected top sub-tab circle shows bright yellow in its lower half (y=45..63)."""
    if frame is None or frame.ndim != 3 or frame.shape[0] < 63:
        return False
    x1 = max(0, tab_x - 14)
    x2 = min(frame.shape[1], tab_x + 14)
    patch = frame[45:63, x1:x2]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 32) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 180)
    return float(np.mean(mask)) >= 0.18


class CollectionAssistVision:
    """Cached zero-OCR pre-screen for 足迹手册 and 万象收藏 resident auto-claim."""

    def __init__(self, image_root: Path = RESOURCE / "image" / "ui"):
        self._image_root = image_root
        self._badge_tpl = self._load_bgr("gift_badge.png")

    def _load_bgr(self, filename: str) -> np.ndarray | None:
        path = self._image_root / filename
        if not path.is_file():
            return None
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        return np.ascontiguousarray(raw) if raw is not None and raw.ndim == 3 else None

    @property
    def ready(self) -> bool:
        return self._badge_tpl is not None

    @property
    def badge_template(self) -> np.ndarray | None:
        return self._badge_tpl

    def scan_gift_badges(self, frame: np.ndarray | None, *, threshold: float = 0.76) -> list[tuple[int, int]]:
        """Run a single deduplicated orange gift-badge scan across the shared UI union ROI."""
        return find_gift_badges_roi(frame, self._badge_tpl, BADGE_SCAN_ROI, threshold=threshold)

    def has_footprints_cue(
        self,
        frame: np.ndarray | None,
        *,
        badges: list[tuple[int, int]] | None = None,
    ) -> bool:
        """Fast zero-OCR pre-check for claimable 足迹手册 cues (jump arrows or sidebar/daily badges)."""
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return False
        if has_orange_jump_btn(frame, FOOTPRINTS_JUMP_UP_ROI) or has_orange_jump_btn(
            frame, FOOTPRINTS_JUMP_DOWN_ROI
        ):
            return True
        all_badges = self.scan_gift_badges(frame) if badges is None else badges
        if not all_badges:
            return False
        return bool(
            filter_badges_in_roi(all_badges, FOOTPRINTS_SIDEBAR_ROI)
            or filter_badges_in_roi(all_badges, FOOTPRINTS_DAILY_TAB_BADGE_ROI)
            or filter_badges_in_roi(all_badges, FOOTPRINTS_DAILY_REWARD_ROI)
        )

    def has_encyclopedia_cue(
        self,
        frame: np.ndarray | None,
        *,
        badges: list[tuple[int, int]] | None = None,
    ) -> bool:
        """Fast zero-OCR pre-check for claimable 万象收藏 cues (main desk or category badges)."""
        if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or frame.shape[1] < 1280:
            return False
        all_badges = self.scan_gift_badges(frame) if badges is None else badges
        if not all_badges:
            return False
        return bool(
            filter_badges_in_roi(all_badges, ENCYCLOPEDIA_MAIN_BADGE_ROI)
            or filter_badges_in_roi(all_badges, ENCYCLOPEDIA_TOP_PILL_ROI)
            or filter_badges_in_roi(all_badges, ENCYCLOPEDIA_MILESTONE_BAR_ROI)
            or filter_badges_in_roi(all_badges, ENCYCLOPEDIA_CAPSULE_ROI)
            or filter_badges_in_roi(all_badges, ENCYCLOPEDIA_CONTENT_GIFT_ROI)
        )

    @staticmethod
    def header_signature(frame: np.ndarray | None, roi: tuple[int, int, int, int]) -> np.ndarray | None:
        if frame is None or frame.ndim != 3:
            return None
        rx, ry, rw, rh = roi
        if rw <= 0 or rh <= 0 or frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
            return None
        gray = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (32, 12), interpolation=cv2.INTER_AREA).astype(np.int16)

    @staticmethod
    def sig_changed(prev: np.ndarray | None, curr: np.ndarray | None) -> bool:
        if prev is None or curr is None:
            return True
        return float(np.abs(prev - curr).mean()) >= 4.0


def has_reward_popup(runtime, frame: np.ndarray | None, *, include_title: bool = True) -> bool:
    """Detect modal reward overlays strictly in centered prompt/title zones."""
    if frame is None:
        return False
    if runtime.find_text(REWARD_POPUP_PROMPT_KEYWORDS, roi=REWARD_POPUP_PROMPT_ROI, frame=frame) is not None:
        return True
    if include_title and runtime.find_text(REWARD_POPUP_TITLE_KEYWORDS, roi=REWARD_POPUP_TITLE_ROI, frame=frame) is not None:
        return True
    return False


def dismiss_reward_popup(
    runtime,
    screen_anchor: tuple[str, ...],
    anchor_roi: tuple[int, int, int, int],
    *,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> bool:
    """Dismiss reward overlays until the underlying screen anchor reappears."""
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    stopped = is_stopped or (lambda: runtime.stopped)

    dismissed = False
    for _ in range(4):
        if stopped():
            return dismissed
        frame = cap()
        if frame is None:
            return dismissed
        if has_reward_popup(runtime, frame, include_title=False):
            clk(640, 675, 0.55)
            dismissed = True
            continue
        if runtime.find_text(screen_anchor, roi=anchor_roi, frame=frame) is not None:
            return dismissed
        clk(640, 675, 0.55)
        dismissed = True
    return dismissed


def dismiss_encyclopedia_reward(
    runtime,
    *,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> bool:
    """Dismiss the 获得物品 / 点击屏幕继续 overlay inside 万象收藏."""
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    stopped = is_stopped or (lambda: runtime.stopped)

    dismissed = False
    for _ in range(4):
        if stopped():
            return dismissed
        frame = cap()
        if frame is None:
            return dismissed
        if has_reward_popup(runtime, frame):
            clk(640, 675, 0.65)
            dismissed = True
            continue
        break
    return dismissed


def wait_daily_orbit_badge(
    runtime,
    badge_tpl: np.ndarray | None,
    *,
    max_wait: float = 4.5,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> tuple[np.ndarray | None, list[tuple[int, int]]]:
    """Wait for unread-distance and orbit fill animations on 「每日」 to settle and yield the reward badge."""
    cap = capture_fn or runtime.capture
    slp = sleep_fn or (lambda s: (runtime.sleep(s), True)[1])
    now = now_fn or wall_time.monotonic
    stopped = is_stopped or (lambda: runtime.stopped)

    deadline = now() + max_wait
    prev_frame: np.ndarray | None = None
    quiet_polls = 0
    frame = cap()
    while not stopped() and frame is not None:
        badges = find_gift_badges_roi(frame, badge_tpl, FOOTPRINTS_DAILY_REWARD_ROI, threshold=0.78)
        if badges:
            return (frame, badges)
        tab_has_badge = bool(
            find_gift_badges_roi(frame, badge_tpl, FOOTPRINTS_DAILY_TAB_BADGE_ROI, threshold=0.78)
        )
        animating = prev_frame is None or frame_changed(prev_frame, frame, FOOTPRINTS_DAILY_ANIM_ROI)
        if tab_has_badge or animating:
            quiet_polls = 0
        else:
            quiet_polls += 1
            if quiet_polls >= 2:
                return (frame, [])
        if now() >= deadline:
            if tab_has_badge:
                runtime.log("「每日」页签显示待领角标，但未在等待时间内检测到右侧奖励气泡角标。", detail=True)
            return (frame, [])
        prev_frame = frame
        if slp(0.35) is False:
            return (frame, [])
        frame = cap()
    return (frame, [])


def claim_footprints_daily_orbit(
    runtime,
    badge_tpl: np.ndarray | None,
    *,
    only_if_badged: bool = False,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> int:
    """Switch to 「每日」 tab (when unlocked) and claim all ready orbit reward bubbles."""
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    stopped = is_stopped or (lambda: runtime.stopped)

    frame = cap()
    if frame is None:
        return 0
    daily_tab = runtime.find_text("每日", roi=FOOTPRINTS_TOP_TABS_ROI, frame=frame, exact=True)
    if daily_tab is None:
        return 0

    on_daily = (
        runtime.find_text(("每日足迹行为", "今日已走过星球"), roi=FOOTPRINTS_DAILY_HINT_ROI, frame=frame)
        is not None
    )
    if only_if_badged and not on_daily:
        has_tab_badge = bool(
            find_gift_badges_roi(frame, badge_tpl, FOOTPRINTS_DAILY_TAB_BADGE_ROI, threshold=0.78)
        )
        if not has_tab_badge:
            return 0

    if not on_daily:
        x, y, w, h = daily_tab.box
        clk(x + w // 2, y + h // 2, 0.75)

    claimed_daily = 0
    stall_count = 0
    for round_idx in range(15):
        if stopped():
            break
        wait_sec = 4.8 if round_idx == 0 else 2.4
        frame, badges = wait_daily_orbit_badge(
            runtime,
            badge_tpl,
            max_wait=wait_sec,
            capture_fn=cap,
            sleep_fn=sleep_fn,
            now_fn=now_fn,
            is_stopped=stopped,
        )
        if frame is None or not badges:
            break
        bx, by = badges[0]
        click_x = max(860, bx - 44)
        click_y = min(680, by + 36)
        clk(click_x, click_y, 0.8)
        dismissed = dismiss_reward_popup(
            runtime,
            FOOTPRINTS_HEADER_KEYWORDS,
            FOOTPRINTS_HEADER_ROI,
            capture_fn=cap,
            click_fn=clk,
            is_stopped=stopped,
        )
        after_frame = cap()
        if after_frame is None:
            break
        after_badges = find_gift_badges_roi(after_frame, badge_tpl, FOOTPRINTS_DAILY_REWARD_ROI, threshold=0.78)
        if dismissed or not after_badges or frame_changed(frame, after_frame, FOOTPRINTS_DAILY_REWARD_ROI):
            claimed_daily += 1
            stall_count = 0
        else:
            stall_count += 1
            if stall_count >= 2:
                break
    return claimed_daily


def claim_footprints_current_page(
    runtime,
    badge_tpl: np.ndarray | None,
    *,
    resident_mode: bool = False,
    max_rounds: int = 40,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    scroll_fn: Callable[[int, int, int, int, float], bool] | None = None,
    swipe_fn: Callable[[int, int, int, int, int, float], bool] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> tuple[int, int]:
    """Claim permanent milestones and daily orbit rewards on an already-open 足迹手册 page.

    In `resident_mode=True`:
    - If the user is on 「每日」, claims daily orbit rewards first without forcing a switch away
      unless permanent badges also exist.
    - Stops immediately if the user leaves 足迹手册.
    - Never closes the page when done.
    """
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    scr = scroll_fn
    if scr is None and swipe_fn is None and hasattr(runtime, "scroll"):
        scr = lambda x, y, dy, st, d: runtime.scroll(x, y, dy=dy, steps=st, post_delay=d)
    swp = swipe_fn or (
        lambda x1, y1, x2, y2, dur, d: runtime.swipe(
            x1, y1, x2, y2, duration_ms=dur, end_hold_ms=FOOTPRINTS_SCROLL_END_HOLD_MS, post_delay=d
        )
    )
    stopped = is_stopped or (lambda: runtime.stopped)

    claimed_perm = 0
    claimed_daily = 0

    frame = cap()
    if frame is None:
        return (0, 0)
    on_daily_initially = (
        runtime.find_text(("每日足迹行为", "今日已走过星球"), roi=FOOTPRINTS_DAILY_HINT_ROI, frame=frame)
        is not None
    )
    if on_daily_initially:
        if resident_mode:
            claimed_daily += claim_footprints_daily_orbit(
                runtime,
                badge_tpl,
                only_if_badged=False,
                capture_fn=cap,
                click_fn=clk,
                sleep_fn=sleep_fn,
                now_fn=now_fn,
                is_stopped=stopped,
            )
            return (claimed_perm, claimed_daily)
        perm_tab = runtime.find_text("常驻", roi=FOOTPRINTS_TOP_TABS_ROI, frame=frame, exact=True)
        if perm_tab is not None:
            x, y, w, h = perm_tab.box
            clk(x + w // 2, y + h // 2, 0.7)

    consecutive_jumps = 0
    scroll_steps = 0
    just_scrolled = False
    last_jump_frame: np.ndarray | None = None
    last_scroll_frame: np.ndarray | None = None
    tried_badges: list[tuple[int, int]] = []

    for _ in range(max_rounds):
        if stopped():
            break
        frame = cap()
        if frame is None:
            break
        if resident_mode and runtime.find_text(
            FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, frame=frame
        ) is None:
            if has_reward_popup(runtime, frame):
                dismiss_reward_popup(
                    runtime,
                    FOOTPRINTS_HEADER_KEYWORDS,
                    FOOTPRINTS_HEADER_ROI,
                    capture_fn=cap,
                    click_fn=clk,
                    is_stopped=stopped,
                )
                continue
            break

        # 1. Claim all visible golden 领取 cards first.
        hit = runtime.find_text("领取", roi=FOOTPRINTS_CARDS_ROI, frame=frame, exact=True)
        if hit is not None:
            x, y, w, h = hit.box
            clk(x + w // 2, y + h // 2, 0.75)
            dismiss_reward_popup(
                runtime,
                FOOTPRINTS_HEADER_KEYWORDS,
                FOOTPRINTS_HEADER_ROI,
                capture_fn=cap,
                click_fn=clk,
                is_stopped=stopped,
            )
            claimed_perm += 1
            consecutive_jumps = 0
            scroll_steps = 0
            just_scrolled = False
            last_jump_frame = None
            last_scroll_frame = None
            tried_badges.clear()
            continue

        # 2. Primary navigation: click right-side floating orange gift jump button (up or down).
        has_up = has_orange_jump_btn(frame, FOOTPRINTS_JUMP_UP_ROI)
        has_down = has_orange_jump_btn(frame, FOOTPRINTS_JUMP_DOWN_ROI)
        jump_stalled = last_jump_frame is not None and not frame_changed(
            last_jump_frame, frame, FOOTPRINTS_CARDS_ROI
        )
        if (has_up or has_down) and consecutive_jumps < 5 and not jump_stalled:
            if just_scrolled and has_up:
                pt = FOOTPRINTS_JUMP_UP_PT
            elif has_down:
                pt = FOOTPRINTS_JUMP_DOWN_PT
            else:
                pt = FOOTPRINTS_JUMP_UP_PT
            last_jump_frame = frame
            clk(pt[0], pt[1], 0.75)
            consecutive_jumps += 1
            just_scrolled = False
            scroll_steps = 0
            last_scroll_frame = None
            continue

        badges = find_gift_badges_roi(
            frame, badge_tpl, FOOTPRINTS_SIDEBAR_ROI, threshold=0.78, prioritize_sub_x=102
        )
        if not badges and not (has_up or has_down):
            break

        # 3. Prefer instant zero-inertia mouse wheel scroll over the cards viewport;
        #    fall back to fast ease-out drag + end-hold only if wheel scroll is unavailable.
        can_scroll = scroll_steps < 5 and frame_changed(last_scroll_frame, frame, FOOTPRINTS_CARDS_ROI)
        if can_scroll:
            last_scroll_frame = frame
            scrolled = False
            if scr is not None:
                scrolled = bool(
                    scr(
                        FOOTPRINTS_SCROLL_PT[0],
                        FOOTPRINTS_SCROLL_PT[1],
                        FOOTPRINTS_SCROLL_WHEEL_DELTA,
                        FOOTPRINTS_SCROLL_WHEEL_STEPS,
                        FOOTPRINTS_SCROLL_POST_DELAY,
                    )
                )
            if not scrolled:
                swp(
                    FOOTPRINTS_SCROLL_START[0],
                    FOOTPRINTS_SCROLL_START[1],
                    FOOTPRINTS_SCROLL_END[0],
                    FOOTPRINTS_SCROLL_END[1],
                    FOOTPRINTS_SCROLL_DURATION_MS,
                    FOOTPRINTS_SCROLL_POST_DELAY,
                )
            scroll_steps += 1
            just_scrolled = True
            last_jump_frame = None
            continue

        # 4. Fallback: switch to the next sidebar category/sub-category carrying an orange gift badge.
        next_badge: tuple[int, int] | None = None
        for cand in badges:
            if all(abs(cand[0] - tb[0]) > 14 or abs(cand[1] - tb[1]) > 14 for tb in tried_badges):
                next_badge = cand
                break
        if next_badge is None:
            break

        bx, by = next_badge
        tried_badges.append((bx, by))
        consecutive_jumps = 0
        scroll_steps = 0
        just_scrolled = False
        last_jump_frame = None
        last_scroll_frame = None
        target_x = max(30, bx - 32)
        target_y = min(690, by + 20)
        clk(target_x, target_y, 0.75)

    if not stopped():
        claimed_daily += claim_footprints_daily_orbit(
            runtime,
            badge_tpl,
            only_if_badged=resident_mode,
            capture_fn=cap,
            click_fn=clk,
            sleep_fn=sleep_fn,
            now_fn=now_fn,
            is_stopped=stopped,
        )

    return (claimed_perm, claimed_daily)


def is_encyclopedia_main_header(runtime, frame: np.ndarray | None) -> bool:
    """Return True only on the 万象收藏 main desk header (never on the 万象收藏值 sub-page)."""
    if frame is None:
        return False
    hit = runtime.find_text("万象收藏", roi=ENCYCLOPEDIA_HEADER_ROI, frame=frame)
    if hit is None:
        return False
    return "收藏值" not in (getattr(hit, "text", "") or "")


def is_encyclopedia_value_header(runtime, frame: np.ndarray | None) -> bool:
    """Return True on the 万象收藏值 milestone sub-page header."""
    if frame is None:
        return False
    hit = runtime.find_text("万象收藏", roi=ENCYCLOPEDIA_HEADER_ROI, frame=frame)
    if hit is None:
        return False
    return "收藏值" in (getattr(hit, "text", "") or "")


def _frame_animating(prev: np.ndarray | None, curr: np.ndarray) -> bool:
    """Detect full-screen transitions or localized progress-bar animations on settlement screens."""
    if prev is None or prev.shape != curr.shape:
        return True
    fh, fw = curr.shape[:2]
    margin_x = min(40, fw // 10)
    margin_y = min(40, fh // 10)
    a = prev[margin_y : fh - margin_y, margin_x : fw - margin_x]
    b = curr[margin_y : fh - margin_y, margin_x : fw - margin_x]
    if a.size == 0:
        return False
    diff = cv2.absdiff(a, b)
    if float(np.mean(diff)) > 1.0:
        return True
    max_ch = np.max(diff, axis=2)
    return int(np.count_nonzero(max_ch > 20)) >= 150


def _find_encyclopedia_settle_confirm(runtime, frame: np.ndarray | None):
    if frame is None or frame.ndim != 3:
        return None
    confirm_roi = _right_anchored_roi(frame, ENCYCLOPEDIA_SETTLE_CONFIRM_ROI)
    return runtime.find_text("确认", roi=confirm_roi, frame=frame, exact=True)


def _settle_encyclopedia_value_intro(
    runtime,
    *,
    max_wait: float = 15.0,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> np.ndarray | None:
    """Wait through the new-record tally splash & breakdown 「确认」 screen until 万象收藏值 is ready."""
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    slp = sleep_fn or (lambda s: (runtime.sleep(s), True)[1])
    now = now_fn or wall_time.monotonic
    stopped = is_stopped or (lambda: runtime.stopped)

    deadline = now() + max_wait
    prev_frame: np.ndarray | None = None
    quiet_polls = 0
    splash_static_polls = 0
    confirm_clicks = 0

    frame = cap()
    while not stopped() and frame is not None:
        if is_encyclopedia_main_header(runtime, frame) or is_encyclopedia_value_header(runtime, frame):
            return frame
        if has_reward_popup(runtime, frame):
            dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
            prev_frame = None
            quiet_polls = 0
            splash_static_polls = 0
            frame = cap()
            continue

        confirm_hit = _find_encyclopedia_settle_confirm(runtime, frame)
        if confirm_hit is not None and confirm_clicks < 4:
            x, y, w, h = confirm_hit.box
            clk(x + w // 2, y + h // 2, 0.9)
            confirm_clicks += 1
            if hasattr(runtime, "log"):
                runtime.log("检测到万象收藏值新增记录结算界面，已自动点击「确认」。", detail=True)
            prev_frame = None
            quiet_polls = 0
            splash_static_polls = 0
            frame = cap()
            continue

        animating = prev_frame is not None and _frame_animating(prev_frame, frame)
        splash_hit = runtime.find_text(
            ENCYCLOPEDIA_SETTLE_KEYWORDS,
            roi=ENCYCLOPEDIA_SETTLE_TEXT_ROI,
            frame=frame,
        )
        if splash_hit is not None:
            quiet_polls = 0
            if animating:
                splash_static_polls = 0
            else:
                splash_static_polls += 1
                if splash_static_polls >= 5:
                    fh, fw = frame.shape[:2]
                    clk(fw // 2, min(fh - 40, 660), 0.7)
                    splash_static_polls = 0
                    prev_frame = None
                    frame = cap()
                    continue
        elif animating or prev_frame is None:
            quiet_polls = 0
        else:
            quiet_polls += 1
            if quiet_polls >= 4:
                return frame

        if now() >= deadline:
            return frame
        prev_frame = frame
        if slp(0.35) is False:
            return frame
        frame = cap()
    return frame


def claim_encyclopedia_collection_value_page(
    runtime,
    badge_tpl: np.ndarray | None,
    *,
    return_to_main: bool = True,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
    max_settle_wait: float = 15.0,
) -> int:
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    stopped = is_stopped or (lambda: runtime.stopped)

    claimed = 0
    frame = _settle_encyclopedia_value_intro(
        runtime,
        max_wait=max_settle_wait,
        capture_fn=cap,
        click_fn=clk,
        sleep_fn=sleep_fn,
        now_fn=now_fn,
        is_stopped=stopped,
    )
    for step in range(8):
        if stopped():
            break
        if step > 0:
            frame = cap()
        if frame is None:
            break
        if is_encyclopedia_main_header(runtime, frame):
            break
        if has_reward_popup(runtime, frame):
            dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
            continue
        if not is_encyclopedia_value_header(runtime, frame):
            confirm_hit = _find_encyclopedia_settle_confirm(runtime, frame)
            if confirm_hit is not None:
                x, y, w, h = confirm_hit.box
                clk(x + w // 2, y + h // 2, 0.9)
                frame = _settle_encyclopedia_value_intro(
                    runtime,
                    max_wait=max_settle_wait,
                    capture_fn=cap,
                    click_fn=clk,
                    sleep_fn=sleep_fn,
                    now_fn=now_fn,
                    is_stopped=stopped,
                )
                continue
        hit = runtime.find_text(
            ("一键领取", "全部领取", "领取全部", "领取奖励", "领取"),
            roi=(100, 90, 1080, 600),
            frame=frame,
            exact=True,
        )
        if hit is not None:
            x, y, w, h = hit.box
            clk(x + w // 2, y + h // 2, 0.75)
            dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
            claimed += 1
            continue
        badges = find_gift_badges_roi(frame, badge_tpl, (80, 90, 1120, 600), threshold=0.76)
        if badges:
            bx, by = badges[0]
            clk(max(60, bx - 24), min(685, by + 20), 0.75)
            dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
            claimed += 1
            continue
        break

    if return_to_main:
        for _ in range(3):
            if stopped():
                break
            frame = cap()
            if frame is None:
                break
            if is_encyclopedia_main_header(runtime, frame):
                break
            if has_reward_popup(runtime, frame):
                dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
                continue
            if not is_encyclopedia_value_header(runtime, frame):
                confirm_hit = _find_encyclopedia_settle_confirm(runtime, frame)
                if confirm_hit is not None:
                    x, y, w, h = confirm_hit.box
                    clk(x + w // 2, y + h // 2, 0.9)
                    continue
            clk(ENCYCLOPEDIA_RETURN_PT[0], ENCYCLOPEDIA_RETURN_PT[1], 0.75)
    return claimed


def claim_encyclopedia_category_page(
    runtime,
    badge_tpl: np.ndarray | None,
    *,
    return_to_main: bool = True,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    scroll_fn: Callable[[int, int, int, int, float], bool] | None = None,
    swipe_fn: Callable[[int, int, int, int, int, float], bool] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> int:
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    scr = scroll_fn
    if scr is None and swipe_fn is None and hasattr(runtime, "scroll"):
        scr = lambda x, y, dy, st, d: runtime.scroll(x, y, dy=dy, steps=st, post_delay=d)
    swp = swipe_fn or (
        lambda x1, y1, x2, y2, dur, d: runtime.swipe(
            x1, y1, x2, y2, duration_ms=dur, end_hold_ms=FOOTPRINTS_SCROLL_END_HOLD_MS, post_delay=d
        )
    )
    stopped = is_stopped or (lambda: runtime.stopped)

    claimed = 0
    tried_tabs: list[int] = []
    tried_content_badges: list[tuple[int, int]] = []
    expanded_bar_this_tab = False
    scroll_steps = 0
    last_scroll_frame: np.ndarray | None = None

    for _ in range(50):
        if stopped():
            break
        frame = cap()
        if frame is None:
            break
        if is_encyclopedia_main_header(runtime, frame):
            break
        if has_reward_popup(runtime, frame):
            dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
            continue

        # 1. Expanded bottom milestone bar -> click golden ticket circle center (bottom-left of badge).
        bar_expanded = is_encyclopedia_bar_expanded(frame)
        if bar_expanded:
            bar_badges = find_gift_badges_roi(frame, badge_tpl, ENCYCLOPEDIA_MILESTONE_BAR_ROI, threshold=0.76)
            if bar_badges:
                bx, by = bar_badges[0]
                clk(max(80, bx - 24), min(690, by + 20), 0.8)
                dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
                claimed += 1
                continue
        else:
            # Only expand the collapsed bottom-left 收集度 capsule immediately when the capsule
            # itself displays an orange gift badge (avoids needlessly expanding an empty tab).
            capsule_badges = find_gift_badges_roi(frame, badge_tpl, ENCYCLOPEDIA_CAPSULE_ROI, threshold=0.76)
            if capsule_badges:
                expanded_bar_this_tab = True
                clk(ENCYCLOPEDIA_CAPSULE_PT[0], ENCYCLOPEDIA_CAPSULE_PT[1], 0.65)
                continue

        # 2. Content-area gift icons carrying an orange gift badge (covers both far-right per-group
        #    chests at x~=1140 and multi-column grid cards such as 服饰->套装 across all 6 columns).
        content_badges = find_gift_badges_roi(frame, badge_tpl, ENCYCLOPEDIA_CONTENT_GIFT_ROI, threshold=0.76)
        untried_content = next(
            (
                pt
                for pt in content_badges
                if all(abs(pt[0] - tb[0]) > 14 or abs(pt[1] - tb[1]) > 14 for tb in tried_content_badges)
            ),
            None,
        )
        if untried_content is not None:
            bx, by = untried_content
            tried_content_badges.append(untried_content)
            clk(max(70, bx - 16), min(605, by + 16), 0.8)
            dismissed = dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
            if not dismissed:
                post_frame = cap()
                claim_btn = (
                    runtime.find_text(
                        ("一键领取", "领取奖励", "领取"),
                        roi=(100, 90, 1080, 600),
                        frame=post_frame,
                        exact=True,
                    )
                    if post_frame is not None
                    else None
                )
                if claim_btn is not None:
                    cx, cy, cw, ch = claim_btn.box
                    clk(cx + cw // 2, cy + ch // 2, 0.8)
                    dismiss_encyclopedia_reward(runtime, capture_fn=cap, click_fn=clk, is_stopped=stopped)
            claimed += 1
            continue

        # 3. Top center sub-tab pill for sub-tabs carrying an orange gift badge.
        top_badges = find_gift_badges_roi(frame, badge_tpl, ENCYCLOPEDIA_TOP_PILL_ROI, threshold=0.76)
        selected_has_badge = False
        next_tab: tuple[int, int] | None = None
        for bx, by in top_badges:
            tab_x = max(360, bx - 18)
            tab_y = max(44, min(62, by + 20))
            if is_encyclopedia_top_tab_selected(frame, tab_x):
                selected_has_badge = True
                continue
            if all(abs(tab_x - tx) > 22 for tx in tried_tabs):
                next_tab = (tab_x, tab_y)
                break

        # 4. If the currently active sub-tab itself still carries a badge (e.g., capsule badge
        #    missed or set/group reward lies below the fold or behind the bottom-left capsule),
        #    try expanding 收集度 once, then scroll all the way to the bottom until content stops moving.
        if selected_has_badge:
            if (
                not bar_expanded
                and not expanded_bar_this_tab
                and runtime.find_text("收集度", roi=ENCYCLOPEDIA_CAPSULE_ROI, frame=frame) is not None
            ):
                expanded_bar_this_tab = True
                clk(ENCYCLOPEDIA_CAPSULE_PT[0], ENCYCLOPEDIA_CAPSULE_PT[1], 0.65)
                continue
            if scroll_steps < ENCYCLOPEDIA_MAX_SCROLL_STEPS and frame_changed(
                last_scroll_frame, frame, ENCYCLOPEDIA_SCROLL_DIFF_ROI
            ):
                last_scroll_frame = frame
                scrolled = False
                if scr is not None:
                    scrolled = bool(
                        scr(
                            ENCYCLOPEDIA_SCROLL_PT[0],
                            ENCYCLOPEDIA_SCROLL_PT[1],
                            ENCYCLOPEDIA_SCROLL_WHEEL_DELTA,
                            ENCYCLOPEDIA_SCROLL_WHEEL_STEPS,
                            ENCYCLOPEDIA_SCROLL_POST_DELAY,
                        )
                    )
                if not scrolled:
                    swp(
                        ENCYCLOPEDIA_SCROLL_START[0],
                        ENCYCLOPEDIA_SCROLL_START[1],
                        ENCYCLOPEDIA_SCROLL_END[0],
                        ENCYCLOPEDIA_SCROLL_END[1],
                        FOOTPRINTS_SCROLL_DURATION_MS,
                        ENCYCLOPEDIA_SCROLL_POST_DELAY,
                    )
                scroll_steps += 1
                tried_content_badges.clear()
                continue

        if next_tab is not None:
            tried_tabs.append(next_tab[0])
            tried_content_badges.clear()
            expanded_bar_this_tab = False
            scroll_steps = 0
            last_scroll_frame = None
            clk(next_tab[0], next_tab[1], 0.85)
            continue

        break

    if return_to_main:
        for _ in range(3):
            if stopped():
                break
            frame = cap()
            if frame is None:
                break
            if is_encyclopedia_main_header(runtime, frame):
                break
            clk(ENCYCLOPEDIA_RETURN_PT[0], ENCYCLOPEDIA_RETURN_PT[1], 0.8)
    return claimed


def claim_encyclopedia_main_page(
    runtime,
    badge_tpl: np.ndarray | None,
    *,
    resident_mode: bool = False,
    capture_fn: Callable[[], np.ndarray | None] | None = None,
    click_fn: Callable[[int, int, float], bool] | None = None,
    scroll_fn: Callable[[int, int, int, int, float], bool] | None = None,
    swipe_fn: Callable[[int, int, int, int, int, float], bool] | None = None,
    sleep_fn: Callable[[float], bool] | None = None,
    now_fn: Callable[[], float] | None = None,
    is_stopped: Callable[[], bool] | None = None,
) -> int:
    """Claim all badged categories & collection-value rewards from 万象收藏 main desk."""
    cap = capture_fn or runtime.capture
    clk = click_fn or (lambda x, y, d: runtime.click(x, y, post_delay=d))
    stopped = is_stopped or (lambda: runtime.stopped)

    claimed = 0
    tried_main_targets: set[str] = set()
    for _ in range(8):
        if stopped():
            break
        frame = cap()
        if frame is None:
            break
        if not is_encyclopedia_main_header(runtime, frame):
            if resident_mode:
                break
            clk(ENCYCLOPEDIA_RETURN_PT[0], ENCYCLOPEDIA_RETURN_PT[1], 0.8)
            continue
        badges = find_gift_badges_roi(frame, badge_tpl, ENCYCLOPEDIA_MAIN_BADGE_ROI, threshold=0.76)
        next_target: tuple[str, int, int] | None = None
        for bx, by in badges:
            name, tx, ty = encyclopedia_main_target(bx, by)
            key = f"{name}:{tx // 20}:{ty // 20}"
            if key not in tried_main_targets:
                tried_main_targets.add(key)
                next_target = (name, tx, ty)
                break
        if next_target is None:
            break

        name, tx, ty = next_target
        clk(tx, ty, 0.95)
        if name == "当前收藏值":
            claimed += claim_encyclopedia_collection_value_page(
                runtime,
                badge_tpl,
                return_to_main=True,
                capture_fn=cap,
                click_fn=clk,
                sleep_fn=sleep_fn,
                now_fn=now_fn,
                is_stopped=stopped,
            )
        else:
            claimed += claim_encyclopedia_category_page(
                runtime,
                badge_tpl,
                return_to_main=True,
                capture_fn=cap,
                click_fn=clk,
                scroll_fn=scroll_fn,
                swipe_fn=swipe_fn,
                is_stopped=stopped,
            )
    return claimed


@dataclass
class HudFootprintsClaimState:
    """Mutable per-session state & anti-loop cooldown for HUD-triggered Footprints auto-claim."""

    cooldown_until: float = 0.0
    attempts: int = 0
    total_claimed_perm: int = 0
    total_claimed_daily: int = 0

    @property
    def total_claimed(self) -> int:
        return self.total_claimed_perm + self.total_claimed_daily


@dataclass(frozen=True)
class HudFootprintsClaimResult:
    """Outcome of a single `maybe_claim_hud_footprints` check/execution."""

    triggered: bool = False
    claimed_perm: int = 0
    claimed_daily: int = 0
    returned_to_hud: bool = True
    reason: str = ""

    @property
    def total_claimed(self) -> int:
        return self.claimed_perm + self.claimed_daily


def _right_anchored_roi(frame: np.ndarray, roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Anchor a 1280x720 right-edge ROI to the live frame's right edge (supports 16:9 / 16:10 / 21:9)."""
    fh, fw = frame.shape[:2]
    rx, ry, rw, rh = roi
    right_margin = max(0, 1280 - (rx + rw))
    nx = max(0, fw - right_margin - rw)
    nw = min(rw, fw - nx)
    nh = min(rh, max(0, fh - ry))
    return (nx, ry, nw, nh)


def find_hud_footprints_badge(
    runtime,
    frame: np.ndarray | None,
    badge_tpl: np.ndarray | None,
    *,
    threshold: float = FOOTPRINTS_HUD_BADGE_THRESHOLD,
) -> tuple[int, int] | None:
    """Detect a claimable orange gift badge specifically on the top-right 「络米足迹」 HUD button.

    Two-stage detection:
    1. Zero-OCR fast path: scan only the narrow top-right HUD badge strip (`y=0..44`) for
       `gift_badge.png`. Returns `None` in <1ms with zero OCR whenever no gift badge is shown.
    2. Label verification: only when a gift badge is found, OCR the tight label region directly
       beneath that badge to confirm it belongs to 「络米足迹」 (works regardless of whether
       「星球建设」 shifted the slot left, and strictly rejects 「活动中心」 or Bazaar 「街市导览」).

    Returns the safe button click center `(cx, cy)` when confirmed, else `None`.
    """
    if frame is None or badge_tpl is None or frame.ndim != 3:
        return None
    fh, fw = frame.shape[:2]
    if fh < 90 or fw < 420:
        return None
    badge_roi = _right_anchored_roi(frame, FOOTPRINTS_HUD_BADGE_ROI)
    badges = find_gift_badges_roi(frame, badge_tpl, badge_roi, threshold=threshold)
    if not badges:
        return None

    for bx, by in badges:
        lx = max(0, bx - 60)
        ly = max(0, by + 24)
        lw = min(76, fw - lx)
        lh = min(44, fh - ly)
        if lw < 24 or lh < 16:
            continue
        hit = runtime.find_text(FOOTPRINTS_HUD_ENTRY_KEYWORDS, roi=(lx, ly, lw, lh), frame=frame)
        if hit is None:
            continue
        matched_text = str(getattr(hit, "text", "") or "")
        if text_has_any(matched_text, FOOTPRINTS_HUD_FORBID_KEYWORDS):
            continue
        click_x = max(20, min(fw - 20, bx - 24))
        click_y = max(20, min(fh - 20, by + 22))
        return (click_x, click_y)
    return None


def _is_footprints_main_hud(runtime, frame: np.ndarray | None) -> bool:
    if frame is None or frame.ndim != 3:
        return False
    if runtime.find_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, frame=frame) is not None:
        return False
    hud_roi = _right_anchored_roi(frame, FOOTPRINTS_HUD_ENTRY_ROI)
    return runtime.find_text(FOOTPRINTS_HUD_MAIN_KEYWORDS, roi=hud_roi, frame=frame) is not None


def _close_footprints_to_main_hud(runtime) -> bool:
    """Close 足迹手册 (and any trailing reward popup) and confirm return to main HUD."""
    for attempt in range(5):
        if runtime.stopped:
            return False
        frame = runtime.capture()
        if frame is None:
            return False
        if has_reward_popup(runtime, frame):
            runtime.click(640, 675, post_delay=0.55)
            continue
        if _is_footprints_main_hud(runtime, frame):
            return True
        if attempt < 3:
            runtime.press_key(27, post_delay=0.65)
        else:
            fh, fw = frame.shape[:2]
            cx = max(20, fw - (1280 - FOOTPRINTS_HUD_CLOSE_X_FALLBACK[0]))
            runtime.click(cx, FOOTPRINTS_HUD_CLOSE_X_FALLBACK[1], post_delay=0.7)
    return _is_footprints_main_hud(runtime, runtime.capture())


def maybe_claim_hud_footprints(
    runtime,
    frame: np.ndarray | None,
    vision: CollectionAssistVision | None,
    state: HudFootprintsClaimState,
    *,
    adapter=None,
    now_fn: Callable[[], float] = wall_time.monotonic,
    after_claim_cooldown_s: float = 25.0,
    zero_claim_cooldown_s: float = 300.0,
    open_fail_cooldown_s: float = 180.0,
) -> HudFootprintsClaimResult:
    """Check the top-right HUD for a claimable 「络米足迹」 badge and claim rewards at a safe idle boundary.

    Designed for auto-fishing idle checkpoints (after finishing a catch and dismissing popups):
    - Zero OCR cost when no gift badge is present in the top-right HUD.
    - Respects anti-loop cooldowns after claiming, 0-claim checks, or failed opens.
    - Reuses `claim_footprints_current_page` (permanent milestones + daily orbit rewards) and
      closes cleanly back to the main HUD before returning.
    """
    if runtime.stopped or vision is None or not vision.ready or frame is None:
        return HudFootprintsClaimResult(triggered=False, reason="not_ready")

    now = float(now_fn())
    if now < state.cooldown_until:
        return HudFootprintsClaimResult(triggered=False, reason="cooldown")

    entry_pt = find_hud_footprints_badge(runtime, frame, vision.badge_template)
    if entry_pt is None:
        return HudFootprintsClaimResult(triggered=False, reason="no_badge")

    if adapter is not None:
        try:
            adapter.release()
        except Exception:
            pass

    state.attempts += 1
    opened = False
    use_bg = bool(getattr(runtime, "_use_background_input", lambda: False)())
    if not use_bg:
        runtime.press_key(ord("L"), post_delay=0.9)
        opened = (
            runtime.wait_for_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, timeout=2.0)
            is not None
        )
    if not opened and not runtime.stopped:
        runtime.click(entry_pt[0], entry_pt[1], post_delay=1.0)
        opened = (
            runtime.wait_for_text(FOOTPRINTS_HEADER_KEYWORDS, roi=FOOTPRINTS_HEADER_ROI, timeout=2.5)
            is not None
        )

    if not opened:
        returned = _close_footprints_to_main_hud(runtime) if not runtime.stopped else False
        state.cooldown_until = float(now_fn()) + open_fail_cooldown_s
        runtime.log("检测到右上角「络米足迹」角标但未能打开界面，已跳过并暂缓检测。", detail=True)
        return HudFootprintsClaimResult(
            triggered=True,
            returned_to_hud=returned,
            reason="open_failed",
        )

    claimed_perm, claimed_daily = claim_footprints_current_page(
        runtime,
        vision.badge_template,
        resident_mode=False,
    )
    returned = _close_footprints_to_main_hud(runtime) if not runtime.stopped else False

    total = claimed_perm + claimed_daily
    state.total_claimed_perm += claimed_perm
    state.total_claimed_daily += claimed_daily

    if total > 0:
        state.cooldown_until = float(now_fn()) + after_claim_cooldown_s
        if claimed_daily > 0:
            runtime.log(
                f"检测到右上角「络米足迹」可领奖，已顺手领取 {total} 项（常驻 {claimed_perm}，每日 {claimed_daily}），继续钓鱼。"
            )
        else:
            runtime.log(f"检测到右上角「络米足迹」可领奖，已顺手领取 {total} 项奖励，继续钓鱼。")
        return HudFootprintsClaimResult(
            triggered=True,
            claimed_perm=claimed_perm,
            claimed_daily=claimed_daily,
            returned_to_hud=returned,
            reason="claimed",
        )

    state.cooldown_until = float(now_fn()) + zero_claim_cooldown_s
    runtime.log("打开「络米足迹」后未检测到可领奖励，5 分钟内暂停重复检测。", detail=True)
    return HudFootprintsClaimResult(
        triggered=True,
        claimed_perm=0,
        claimed_daily=0,
        returned_to_hud=returned,
        reason="nothing_claimed",
    )
