"""自动砍树/摇果专用 3D 视觉与提示识别（零 `@agent_action`，全任意分辨率同比缩放）。

基于 `#122` 6 张 `1920×1080` (`1.5000×`) 实机截图量化标定：
- 左键摇树松树剪影 + 右侧深色圆锁 `🔒`：**双判据**（核心暗占比 + 外圈含右半环亮白描边光环），防黑夜阴影误报。
- 3D 树干圆柱：兼容向光棕褐树皮与冬季背光冷灰树皮，兼顾整段与上半核心段垂直各向异性（防底部横根/雪影干扰）。
- 砍击命中反馈：综合帧差晃动脉冲、树干金色砍痕增量与 `[F] 拾取` 提示。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from fishing_vision import BAG_FULL_KEYWORDS, CENTER_TOAST_ROI, NO_STAMINA_KEYWORDS
from tool_vision import (
    ACTION_ICON_REL_TAB, ACTION_ICON_ROI, DEFAULT_TOOLS_IMAGE_ROOT, ToolTabAnchor, ToolWheelVision,
    extract_white_silhouette, frame_scale_720, normalize_frame_720, scale_roi_720,
)

SHAKE_LOCK_CORE_REL_TAB = (-33.3, 78.0, 14.7, 18.0)
SHAKE_LOCK_RING_REL_TAB = (-38.7, 72.0, 26.7, 30.7)
SHAKE_LOCK_MASK_REL_TAB = (-37.5, 72.5, 25.0, 28.0)

SHAKE_ICON_CC_THRESHOLD = 0.60
LOCK_DARK_V_MAX = 115
LOCK_DARK_RATIO_MIN = 0.35
LOCK_HALO_V_MIN = 180
LOCK_HALO_S_MAX = 70
LOCK_HALO_CONTRAST_MIN = 65.0
LOCK_HALO_RATIO_MIN = 0.22

STOP_PRODUCING_KEYWORDS = ("不再产出", "今日已达上限", "明天再来", "没有木材", "无法继续砍伐", "已砍完", "今日已摇过", "没有果实")
SHAKE_INTERACT_KEYWORDS = ("摇树", "摇晃", "摇落")

_SHAKE_TPL_CACHE: dict[Path, np.ndarray | None] = {}
_DEFAULT_TV_CACHE: list[ToolWheelVision] = []


def _default_tv() -> ToolWheelVision:
    if not _DEFAULT_TV_CACHE:
        _DEFAULT_TV_CACHE.append(ToolWheelVision())
    return _DEFAULT_TV_CACHE[0]


def _load_shake_tpl(tools_root: Path = DEFAULT_TOOLS_IMAGE_ROOT) -> np.ndarray | None:
    path = Path(tools_root) / "shake_action_icon.png"
    if path not in _SHAKE_TPL_CACHE:
        raw = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE) if path.is_file() else None
        _SHAKE_TPL_CACHE[path] = ((raw >= 128).astype(np.uint8) * 255) if (raw is not None and raw.size > 0) else None
    return _SHAKE_TPL_CACHE[path]


@dataclass(frozen=True)
class ShakePromptStatus:
    visible: bool
    locked: bool
    icon_score: float
    lock_dark_ratio: float
    lock_halo_ratio: float


@dataclass(frozen=True)
class TrunkCandidate:
    cx: float
    cy: float
    base_y: float
    width: float
    height: float
    score: float
    offset_x_norm: float
    kind: str
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass(frozen=True)
class ChopFeedback:
    hit: bool
    canopy_motion: float
    scar_delta: float
    pickup_seen: bool


def _measure_lock_badge(frame: np.ndarray, anc: ToolTabAnchor) -> tuple[float, float, bool]:
    """双判据检测深色圆锁 `🔒`：核心 `V<115` 占比 + 外圈与右半环亮白描边光环。"""
    fh, fw = frame.shape[:2]
    cx0, cy0, cw, ch = anc.rel_roi(SHAKE_LOCK_CORE_REL_TAB, fw, fh)
    rx0, ry0, rw, rh = anc.rel_roi(SHAKE_LOCK_RING_REL_TAB, fw, fh)
    if cw < 4 or ch < 4 or rw < 8 or rh < 8:
        return (0.0, 0.0, False)
    hsv = cv2.cvtColor(frame[ry0 : ry0 + rh, rx0 : rx0 + rw], cv2.COLOR_BGR2HSV)
    v_ch, s_ch = hsv[:, :, 2], hsv[:, :, 1]
    ix0, iy0 = max(0, cx0 - rx0), max(0, cy0 - ry0)
    ix1, iy1 = min(rw, ix0 + cw), min(rh, iy0 + ch)
    if ix1 <= ix0 or iy1 <= iy0:
        return (0.0, 0.0, False)

    core_v = v_ch[iy0:iy1, ix0:ix1]
    core_dark = core_v < LOCK_DARK_V_MAX
    dark_ratio = float(np.mean(core_dark))
    if dark_ratio < 0.05:
        return (round(dark_ratio, 4), 0.0, False)

    cm = np.zeros((rh, rw), dtype=np.uint8)
    cm[iy0:iy1, ix0:ix1] = core_dark.astype(np.uint8)
    s = max(0.5, anc.scale)
    ki = max(3, int(round(2.2 * s)) | 1)
    ko = max(ki + 2, int(round(6.2 * s)) | 1)
    ring = (cv2.dilate(cm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko))) > 0) & (
        cv2.dilate(cm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ki, ki))) == 0
    )
    if not np.any(ring):
        return (round(dark_ratio, 4), 0.0, False)

    core_med = float(np.median(core_v[core_dark]))
    bright = (v_ch >= LOCK_HALO_V_MIN) & (s_ch <= LOCK_HALO_S_MAX) & ((v_ch.astype(np.float32) - core_med) >= LOCK_HALO_CONTRAST_MIN)
    full_h = float(np.mean(bright[ring]))
    # 额外核验远离左侧白色松树的右半环，防止「纯黑夜背景 + 紧邻松树白剪影」误报锁定。
    right_ring = ring.copy()
    right_ring[:, : (ix0 + ix1) // 2] = False
    right_h = float(np.mean(bright[right_ring])) if np.any(right_ring) else 0.0
    halo = min(full_h, right_h)
    return (round(dark_ratio, 4), round(halo, 4), dark_ratio >= LOCK_DARK_RATIO_MIN and halo >= LOCK_HALO_RATIO_MIN)


def detect_shake_tree_prompt(
    frame: np.ndarray | None, tool_vision: ToolWheelVision | None = None, *,
    allow_cropped_search: bool = False, min_brightness: int = 195, scale_hint: float | None = None,
) -> ShakePromptStatus:
    """检测空手贴近树时的左键晃动松树剪影与右侧 `🔒` 小锁（原生任意分辨率同比缩放）。"""
    empty = ShakePromptStatus(False, False, 0.0, 0.0, 0.0)
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.size == 0:
        return empty
    tv = _default_tv() if tool_vision is None else tool_vision
    tpl_base = _load_shake_tpl(tv.tools_root)
    if tpl_base is None:
        return empty
    fh, fw = frame.shape[:2]
    anc = tv.locate_tool_tab(frame, allow_full_search=allow_cropped_search, scale_hint=scale_hint)
    if anc is None:
        if fw < 960 or fh < 540:
            return empty
        rx, ry, rw, rh = scale_roi_720(ACTION_ICON_ROI, fw, fh, anchor="bottom_right")
        lock_mask_box, scales = None, [frame_scale_720(frame) * j for j in (1.0, 0.95, 1.05, 0.90)]
    else:
        rx, ry, rw, rh = anc.rel_roi(ACTION_ICON_REL_TAB, fw, fh)
        lock_mask_box, scales = anc.rel_roi(SHAKE_LOCK_MASK_REL_TAB, fw, fh), [anc.scale * j for j in (1.0, 0.96, 1.04)]

    crop = frame[ry : ry + rh, rx : rx + rw]
    if crop.size == 0:
        return empty
    white = extract_white_silhouette(crop, min_brightness=min_brightness)
    if lock_mask_box is not None:
        lx, ly, lw, lh = lock_mask_box
        mx0, my0 = max(0, lx - rx), max(0, ly - ry)
        mx1, my1 = min(white.shape[1], lx + lw - rx), min(white.shape[0], ly + lh - ry)
        if mx1 > mx0 and my1 > my0:
            white[my0:my1, mx0:mx1] = 0

    ref_s = anc.scale if anc is not None else frame_scale_720(frame)
    if int(np.count_nonzero(white)) < max(35, int(round(100.0 * ref_s * ref_s))):
        return empty
    ch, cw = white.shape[:2]
    best = 0.0
    for s in scales:
        tw, th = max(4, int(round(tpl_base.shape[1] * s))), max(4, int(round(tpl_base.shape[0] * s)))
        if th <= ch and tw <= cw:
            tpl = (cv2.resize(tpl_base, (tw, th), interpolation=(cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR)) >= 128).astype(np.uint8) * 255
            best = max(best, float(cv2.matchTemplate(white, tpl, cv2.TM_CCOEFF_NORMED).max()))
    if best < SHAKE_ICON_CC_THRESHOLD or anc is None:
        return ShakePromptStatus(best >= SHAKE_ICON_CC_THRESHOLD, False, round(best, 4), 0.0, 0.0)
    dr, hr, locked = _measure_lock_badge(frame, anc)
    return ShakePromptStatus(True, locked, round(best, 4), dr, hr)


def _eval_aniso(abs_sx: np.ndarray, abs_sy: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> tuple[float, float]:
    if y1 <= y0 or x1 <= x0:
        return (0.0, 0.0)
    msx = float(np.mean(abs_sx[y0:y1, x0:x1]))
    msy = float(np.mean(abs_sy[y0:y1, x0:x1]))
    return (msx / max(0.8, msy), msx)


def detect_3d_tree_trunk(
    frame: np.ndarray | None, *, roi: tuple[int, int, int, int] | None = None, ignore_center_player: bool = True,
) -> TrunkCandidate | None:
    """在任意分辨率 3D 画面（或近身裁剪图）中检测正前方树干圆柱。"""
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.size == 0:
        return None
    fh, fw = frame.shape[:2]
    is_full = fw >= 960 and fh >= 540
    if roi is not None:
        rx, ry = max(0, int(roi[0])), max(0, int(roi[1]))
        rw, rh = max(1, min(fw - rx, int(roi[2]))), max(1, min(fh - ry, int(roi[3])))
    elif is_full:
        rx, ry, rw, rh = int(round(fw * 0.20)), int(round(fh * 0.04)), int(round(fw * 0.60)), int(round(fh * 0.78))
    else:
        rx, ry, rw, rh = 0, 0, fw, fh

    raw = frame[ry : ry + rh, rx : rx + rw]
    ps = min(1.0, 480.0 / float(max(1, rh)))
    crop = cv2.resize(raw, (max(16, int(round(rw * ps))), max(16, int(round(rh * ps)))), interpolation=cv2.INTER_AREA) if ps < 0.99 else raw
    if ps >= 0.99:
        ps = 1.0
    ch, cw = crop.shape[:2]
    if ch < 24 or cw < 24:
        return None

    hsv, lab = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    h_c, s_c, v_c = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    l_c, a_c = lab[:, :, 0].astype(np.float32), lab[:, :, 1].astype(np.float32)
    # 夜间/背光树干 V 可降至 ~24；中性暗树皮要求显著暗于局部背景，避免夜间雪地/地面并入大块。
    warm = (h_c >= 5) & (h_c <= 26) & (s_c >= 20) & (s_c <= 145) & (v_c >= 24) & (v_c <= 198)
    cool = (h_c >= 82) & (h_c <= 118) & (s_c >= 6) & (s_c <= 62) & (v_c >= 22) & (v_c <= 142)
    bg_v = cv2.GaussianBlur(v_c.astype(np.float32), (0, 0), sigmaX=max(12.0, cw * 0.08))
    dark_bark = (s_c <= 68) & (v_c >= 20) & (v_c <= 145) & (v_c.astype(np.float32) <= bg_v - 10.0)
    if ignore_center_player and is_full:
        y_cut, x_l, x_r = int(ch * 0.68), int(cw * 0.44), int(cw * 0.56)
        warm[y_cut:, x_l:x_r] = False
        cool[y_cut:, x_l:x_r] = False
        dark_bark[y_cut:, x_l:x_r] = False

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    abs_sx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    abs_sy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    # 仅用窄横向核 3px 做纵向闭运算连接树干砍痕缝隙，避免高分下横向粘连旁侧树根/碎木。
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, max(5, int(round(ch * 0.035)) | 1)))
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    min_w, max_w = max(5, int(round(cw * 0.022))), max(16, int(round(cw * (0.28 if is_full else 0.48))))
    min_h, min_area = max(16, int(round(ch * 0.10))), max(90, int(round(cw * ch * 0.0022)))
    lum_scale = max(0.35, min(1.0, float(np.median(v_c)) / 135.0))
    min_msx = max(2.2, 5.5 * lum_scale)
    min_cl_color = max(12.0, 18.0 * lum_scale)

    best: TrunkCandidate | None = None
    channels = (
        ("warm_bark", warm, 1.30, 1.50, 1.35, min_cl_color, 10.0),
        ("cool_bark", cool, 1.00, 1.50, 1.35, min_cl_color, 10.0),
        ("dark_bark", dark_bark, 0.85, 1.48, 1.20, 15.0, 999.0),
    )
    for kind, rmask, bonus, min_aniso, max_aspect, min_cl, min_ca in channels:
        m = cv2.morphologyEx(cv2.morphologyEx(rmask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k_close), cv2.MORPH_OPEN, k_open)
        n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(m)
        for i in range(1, n_lbl):
            bx, by, bw, bh, area = (int(stats[i, k]) for k in range(5))
            if bw < min_w or bw > max_w or bh < min_h or area < min_area:
                continue
            aspect, fill = float(bw) / max(1, bh), float(area) / max(1, bw * bh)
            min_fill = 0.30 if (aspect <= 0.45 or kind == "warm_bark") else 0.40
            if aspect > max_aspect or fill < min_fill:
                continue
            pad = max(3, int(round(bw * 0.20)))
            an_full, sx_full = _eval_aniso(abs_sx, abs_sy, max(0, bx - pad), max(0, by + 2), min(cw, bx + bw + pad), min(ch, by + bh - 2))
            aniso, msx = an_full, sx_full
            use_bx, use_by, use_bw, use_bh = bx, by, bw, bh
            if aniso < min_aniso and bh >= max(36, int(ch * 0.22)):
                # 贴近树根/树冠时顶底横向阴影会拉低整块 aniso；复核上半与中段核心垂直柱体（#122 Img3 实测 3.15）。
                sub_h = max(20, int(round(bh * 0.60)))
                for sy0 in (by, by + int(round(bh * 0.18))):
                    sy1 = min(by + bh, sy0 + sub_h)
                    if sy1 - sy0 < 16:
                        continue
                    sub_cols = np.where(np.any(lbls[sy0:sy1, bx : bx + bw] == i, axis=0))[0]
                    if sub_cols.size < min_w:
                        continue
                    tx0, tw_u = bx + int(sub_cols[0]), int(sub_cols[-1] - sub_cols[0] + 1)
                    an_u, sx_u = _eval_aniso(abs_sx, abs_sy, max(0, tx0 - 4), max(0, sy0 + 2), min(cw, tx0 + tw_u + 4), min(ch, sy1 - 2))
                    if an_u > aniso and sx_u >= min_msx:
                        aniso, msx, use_bx, use_by, use_bw, use_bh = an_u, sx_u, tx0, sy0, tw_u, sy1 - sy0
            if aniso < min_aniso or msx < min_msx:
                continue

            sw = max(4, int(round(use_bw * 0.55)))
            sl = l_c[use_by : use_by + use_bh, max(0, use_bx - sw) : use_bx]
            sr = l_c[use_by : use_by + use_bh, use_bx + use_bw : min(cw, use_bx + use_bw + sw)]
            bg_l = [float(np.median(arr)) for arr in (sl, sr) if arr.size >= 12]
            if not bg_l:
                continue
            cmask = lbls[use_by : use_by + use_bh, use_bx : use_bx + use_bw] == i
            if not np.any(cmask):
                continue
            cl = max(abs(b - float(np.median(l_c[use_by : use_by + use_bh, use_bx : use_bx + use_bw][cmask]))) for b in bg_l)
            sa_l = a_c[use_by : use_by + use_bh, max(0, use_bx - sw) : use_bx]
            sa_r = a_c[use_by : use_by + use_bh, use_bx + use_bw : min(cw, use_bx + use_bw + sw)]
            ca = max((abs(float(np.median(x)) - float(np.median(a_c[use_by : use_by + use_bh, use_bx : use_bx + use_bw][cmask]))) for x in (sa_l, sa_r) if x.size >= 12), default=0.0)
            if cl < min_cl and ca < min_ca:
                continue

            cx_f = rx + (use_bx + use_bw * 0.5) / ps
            cy_f = ry + (use_by + use_bh * 0.5) / ps
            off = max(-1.0, min(1.0, (cx_f - fw * 0.5) / max(1.0, fw * 0.5)))
            ar_u = float(use_bw) / max(1, use_bh)
            slender = 1.25 if ar_u <= 0.45 else (1.0 if ar_u <= 0.85 else 0.72)
            score = bonus * min(4.5, aniso) * (cl / 40.0 + ca / 20.0) * fill * max(0.35, 1.0 - 0.65 * abs(off)) * slender * min(1.6, 0.5 + (use_bh / ch) * 2.2)
            if best is None or score > best.score:
                best = TrunkCandidate(
                    round(cx_f, 2), round(cy_f, 2), round(ry + (use_by + use_bh) / ps, 2),
                    round(use_bw / ps, 2), round(use_bh / ps, 2), round(score, 4), round(off, 4), kind,
                    (int(round(rx + use_bx / ps)), int(round(ry + use_by / ps)), int(round(use_bw / ps)), int(round(use_bh / ps))),
                )
    return best


def detect_gold_scar_ratio(frame: np.ndarray | None, *, trunk_box: tuple[int, int, int, int] | None = None) -> float:
    """估算树干区域金色砍痕像素占比（`#122` 实测 `HSV H∈[14..24], S>=45, V>=125`）。"""
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.size == 0:
        return 0.0
    fh, fw = frame.shape[:2]
    if trunk_box is not None:
        bx, by, bw, bh = trunk_box
        x0, y0 = max(0, bx - max(2, bw // 4)), max(0, by - max(2, bh // 10))
        x1, y1 = min(fw, bx + bw + max(2, bw // 4)), min(fh, by + bh + max(2, bh // 10))
    else:
        x0, y0, x1, y1 = int(fw * 0.35), int(fh * 0.12), int(fw * 0.65), int(fh * 0.65)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    return round(float(np.mean((hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 24) & (hsv[:, :, 1] >= 48) & (hsv[:, :, 2] >= 132))), 5)


def detect_chop_hit_feedback(
    before_frame: np.ndarray | None, after_frame: np.ndarray | None, *,
    trunk_box: tuple[int, int, int, int] | None = None, pickup_hit: bool = False,
) -> ChopFeedback:
    """综合前后帧树冠/树干晃动脉冲、树干金色砍痕增量与拾取提示判断单次挥斧命中。"""
    if before_frame is None or after_frame is None or getattr(before_frame, "ndim", 0) != 3 or getattr(after_frame, "ndim", 0) != 3 or before_frame.size == 0 or after_frame.size == 0:
        return ChopFeedback(bool(pickup_hit), 0.0, 0.0, bool(pickup_hit))
    fh, fw = before_frame.shape[:2]
    aft = cv2.resize(after_frame, (fw, fh), interpolation=cv2.INTER_AREA) if after_frame.shape[:2] != (fh, fw) else after_frame
    if trunk_box is not None:
        bx, by, bw, bh = trunk_box
        x0, x1, y0, y1 = max(0, bx - bw * 2), min(fw, bx + bw * 3), max(0, by - bh), min(fh, by + bh)
    else:
        x0, y0, x1, y1 = int(fw * 0.25), int(fh * 0.08), int(fw * 0.75), int(fh * 0.68)
    mot = float(np.mean(cv2.absdiff(cv2.cvtColor(aft[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), cv2.cvtColor(before_frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)) >= 18)) if (x1 > x0 and y1 > y0) else 0.0
    sd = max(0.0, detect_gold_scar_ratio(aft, trunk_box=trunk_box) - detect_gold_scar_ratio(before_frame, trunk_box=trunk_box))
    return ChopFeedback(bool(pickup_hit or mot >= 0.035 or sd >= 0.020), round(mot, 4), round(sd, 4), bool(pickup_hit))


def _has_toast(runtime: Any, frame: np.ndarray | None, kws: tuple[str, ...]) -> bool:
    if runtime is None or frame is None or not callable(getattr(runtime, "find_text", None)):
        return False
    f7 = normalize_frame_720(frame)
    roi = scale_roi_720(CENTER_TOAST_ROI, f7.shape[1], f7.shape[0], anchor="center")
    return runtime.find_text(kws, roi=roi, frame=f7) is not None


def has_stop_producing_toast(runtime: Any, frame: np.ndarray | None) -> bool:
    return _has_toast(runtime, frame, STOP_PRODUCING_KEYWORDS)


def has_bag_full_toast(runtime: Any, frame: np.ndarray | None) -> bool:
    return _has_toast(runtime, frame, BAG_FULL_KEYWORDS)


def has_no_stamina_toast(runtime: Any, frame: np.ndarray | None) -> bool:
    return _has_toast(runtime, frame, NO_STAMINA_KEYWORDS)
