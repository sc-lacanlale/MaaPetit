"""通用 `Tab` 9 格工具轮盘与右下角 HUD 识别/切换（零 `@agent_action`，对齐 #35 Phase 0）。

原生支持任意分辨率同比缩放（`1280×720`、`1920×1080`、`2560×1440`、`3840×2160` 及全屏微缩放），
并以动态检出的 `tool_tab` 位置与尺度做相对锚定（兼容 16:10 / 21:9）。
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

RESOURCE_DIR: Path = Path(__file__).resolve().parent.parent / "resource"
DEFAULT_TOOLS_IMAGE_ROOT: Path = RESOURCE_DIR / "image" / "tools"
DEFAULT_FISHING_IMAGE_ROOT: Path = RESOURCE_DIR / "image" / "fishing"

BASE_WIDTH, BASE_HEIGHT = 1280, 720
TOOL_TAB_ROI = (1175, 570, 90, 60)
TOOL_TAB_SEARCH_ROI = (1140, 540, 140, 110)
ACTION_ICON_ROI = (1118, 632, 74, 80)
# 相对 tool_tab 左上角的 720p 宽松搜索框（覆盖 axe (-66.7,+63.3) 与 shake (-65.3,+59.3)）。
ACTION_ICON_REL_TAB = (-76.0, 48.0, 66.0, 64.0)
TAB_ICON_REL_TAB = (-6.0, -48.0, 52.0, 46.0)

WHEEL_SEARCH_ROI = (400, 140, 480, 460)
WHEEL_BADGE_ROI = (1050, 70, 220, 80)
WHEEL_CENTER_XY = (640, 360)
WHEEL_RADIUS_720 = 169.1
WHEEL_SLOT_STEP_DEG = 40.0
WHEEL_BADGE_KEYWORDS = ("工具焕新", "工具换新")

SCALE_JITTER = (1.0, 0.95, 0.90, 0.85, 1.05)
CROPPED_CANDIDATE_SCALES = (1.5, 1.0, 2.0, 0.95, 1.05, 1.45, 1.55, 1.95, 2.05, 0.85, 0.90, 1.25, 1.75, 2.5, 3.0)

TOOL_TAB_CC_THRESHOLD = 0.75
TOOL_TAB_SQ_THRESHOLD = 0.75
ACTION_ICON_CC_THRESHOLD = 0.62
TAB_ICON_CC_THRESHOLD = 0.65
WHEEL_DARK_CC_THRESHOLD = 0.62
WHEEL_SOBEL_CC_THRESHOLD = 0.52
VK_TAB = 0x09

WheelMatchMode = Literal["sobel", "dark_mask"]
RoiAnchor = Literal["proportional", "bottom_right", "top_right", "center"]


def frame_scale_720(frame: np.ndarray | None) -> float:
    """以画面高度相对 `720p` 的比例返回 UI 同比缩放系数（兼容 16:10 / 21:9）。"""
    if frame is None or getattr(frame, "ndim", 0) < 2 or frame.shape[0] <= 0:
        return 1.0
    return float(frame.shape[0]) / float(BASE_HEIGHT)


def scale_roi_720(
    roi: tuple[float, float, float, float], width: int, height: int, *, anchor: RoiAnchor = "proportional",
) -> tuple[int, int, int, int]:
    """将 `1280×720` 基准 ROI 同比映射至 `(width, height)` 并安全钳位。"""
    w, h = max(1, int(width)), max(1, int(height))
    rx, ry, rw, rh = (float(v) for v in roi)
    s = float(h) / float(BASE_HEIGHT)
    if anchor == "bottom_right":
        nw, nh = rw * s, rh * s
        nx, ny = float(w) - (BASE_WIDTH - (rx + rw)) * s - nw, float(h) - (BASE_HEIGHT - (ry + rh)) * s - nh
    elif anchor == "top_right":
        nw, nh = rw * s, rh * s
        nx, ny = float(w) - (BASE_WIDTH - (rx + rw)) * s - nw, ry * s
    elif anchor == "center":
        nw, nh = rw * s, rh * s
        nx = float(w) * 0.5 + (rx + rw * 0.5 - BASE_WIDTH * 0.5) * s - nw * 0.5
        ny = float(h) * 0.5 + (ry + rh * 0.5 - BASE_HEIGHT * 0.5) * s - nh * 0.5
    else:
        sx = float(w) / float(BASE_WIDTH)
        nx, ny, nw, nh = rx * sx, ry * s, rw * sx, rh * s
    x0 = max(0, min(w - 1, int(math.floor(nx + 1e-6))))
    y0 = max(0, min(h - 1, int(math.floor(ny + 1e-6))))
    x1 = min(w, x0 + max(1, int(round(nw))))
    y1 = min(h, y0 + max(1, int(round(nh))))
    return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def normalize_frame_720(frame: np.ndarray) -> np.ndarray:
    """将任意分辨率图像按高度等比归一化到 `720p`；已是 `720p` 时零拷贝直返。"""
    if frame is None or getattr(frame, "ndim", 0) < 2 or frame.size == 0 or frame.shape[0] == BASE_HEIGHT:
        return frame
    h, w = frame.shape[:2]
    tw = max(1, int(round(float(w) * float(BASE_HEIGHT) / float(h))))
    return cv2.resize(frame, (tw, BASE_HEIGHT), interpolation=(cv2.INTER_AREA if h > BASE_HEIGHT else cv2.INTER_LINEAR))


def map_point_720_to_frame(pt: tuple[float, float], width: int, height: int) -> tuple[int, int]:
    return (int(round(float(pt[0]) * max(1, width) / BASE_WIDTH)), int(round(float(pt[1]) * max(1, height) / BASE_HEIGHT)))


def map_point_frame_to_720(pt: tuple[float, float], width: int, height: int) -> tuple[int, int]:
    return (int(round(float(pt[0]) * BASE_WIDTH / max(1, width))), int(round(float(pt[1]) * BASE_HEIGHT / max(1, height))))

def map_center_point_720_to_frame(pt: tuple[float, float], width: int, height: int) -> tuple[int, int]:
    """居中 UI（如 Tab 轮盘）按高度等比映射，21:9/16:10 保持正圆不横向拉伸。"""
    s = float(max(1, height)) / float(BASE_HEIGHT)
    return (int(round(width * 0.5 + (float(pt[0]) - BASE_WIDTH * 0.5) * s)), int(round(height * 0.5 + (float(pt[1]) - BASE_HEIGHT * 0.5) * s)))

def map_center_point_frame_to_720(pt: tuple[float, float], width: int, height: int) -> tuple[int, int]:
    """居中 UI 逆映射回 `1280×720` 逻辑坐标（16:9 等价，21:9 防移镜欠移）。"""
    s = float(BASE_HEIGHT) / float(max(1, height))
    return (int(round(BASE_WIDTH * 0.5 + (float(pt[0]) - width * 0.5) * s)), int(round(BASE_HEIGHT * 0.5 + (float(pt[1]) - height * 0.5) * s)))


def _imread_unicode(path: Path, flags: int) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        img = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), flags)
        return img if (img is not None and img.size > 0) else None
    except (OSError, cv2.error):
        return None


def _resize_template(tpl: np.ndarray, scale: float, *, binary: bool = False) -> np.ndarray:
    if abs(scale - 1.0) < 1e-4:
        return tpl
    nw, nh = max(4, int(round(tpl.shape[1] * scale))), max(4, int(round(tpl.shape[0] * scale)))
    out = cv2.resize(tpl, (nw, nh), interpolation=(cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR))
    return ((out >= 128).astype(np.uint8) * 255) if binary else out


def extract_white_silhouette(crop: np.ndarray, *, min_brightness: int = 195, max_saturation: int = 60) -> np.ndarray:
    """提取右下角动作按钮的皮肤无关白色剪影二值掩膜（`0/255`）。"""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return ((hsv[:, :, 2] >= int(min_brightness)) & (hsv[:, :, 1] <= int(max_saturation))).astype(np.uint8) * 255


def extract_wheel_dark_glyph(crop: np.ndarray, *, scale: float = 1.0) -> np.ndarray:
    """提取轮盘亮底上的深色实心工具剪影掩膜（供 `dark_mask` 模板匹配）。"""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    bright = (hsv[:, :, 2] >= 170).astype(np.uint8) * 255
    k = max(3, int(round(15 * max(0.5, scale))) | 1)
    dil = cv2.dilate(bright, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return ((hsv[:, :, 2] < 135) & (dil > 0)).astype(np.uint8) * 255


def sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    """计算 3×3 Sobel 梯度幅值；对轮盘黄底选中/米白未选中与浅棕描边空手均稳健。"""
    g32 = gray.astype(np.float32)
    return cv2.magnitude(cv2.Sobel(g32, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g32, cv2.CV_32F, 0, 1, ksize=3))


def is_wheel_slot_highlighted(frame: np.ndarray, slot_xy: tuple[float, float], *, scale: float | None = None) -> bool:
    """判断 `Tab` 工具轮盘 `slot_xy` 处是否呈现亮金黄色选中底色（原生同比缩放）。"""
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.size == 0:
        return False
    h, w = frame.shape[:2]
    s = frame_scale_720(frame) if scale is None else max(0.35, float(scale))
    rad = max(16, int(round(48.0 * s)))
    cx, cy = int(round(float(slot_xy[0]))), int(round(float(slot_xy[1])))
    x0, y0, x1, y1 = max(0, cx - rad), max(0, cy - rad), min(w, cx + rad), min(h, cy + rad)
    if x1 <= x0 or y1 <= y0:
        return False
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    gold = (hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] >= 95) & (hsv[:, :, 2] >= 185)
    return int(np.count_nonzero(gold)) >= max(120, int(round(900.0 * s * s)))


def resolve_tool_ring_vk(runtime: Any) -> int:
    """解析玩家配置的工具轮盘虚拟键码，默认回退 `VK_TAB`。"""
    gk = getattr(runtime, "game_keys", None)
    if gk is not None:
        try:
            b = gk.get("tool_ring")
            if getattr(b, "kind", None) == "key" and 0 < int(b.code) < 256:
                return int(b.code)
        except (AttributeError, KeyError, TypeError, ValueError):
            pass
    return VK_TAB


@dataclass(frozen=True)
class ToolSpec:
    """单个轮盘工具的声明式规格（便于 #35 后续一行扩展新工具）。"""

    tool_id: str
    display_name: str
    slot_angle_deg: float
    wheel_template: str | None = None
    wheel_mode: WheelMatchMode = "sobel"
    wheel_threshold: float = WHEEL_SOBEL_CC_THRESHOLD
    action_template: str | None = None
    action_threshold: float = ACTION_ICON_CC_THRESHOLD
    tab_template: str | None = None
    tab_threshold: float = TAB_ICON_CC_THRESHOLD
    labels: tuple[str, ...] = ()


DEFAULT_TOOL_SPECS: dict[str, ToolSpec] = {
    "rod": ToolSpec("rod", "钓竿", 0.0, "wheel_rod_icon.png", "dark_mask", WHEEL_DARK_CC_THRESHOLD, "rod_action_icon.png", ACTION_ICON_CC_THRESHOLD, None, TAB_ICON_CC_THRESHOLD, ("钓竿", "鱼竿")),
    "axe": ToolSpec("axe", "镐斧", 120.0, "wheel_axe_icon.png", "sobel", WHEEL_SOBEL_CC_THRESHOLD, "axe_action_icon.png", ACTION_ICON_CC_THRESHOLD, "axe_tab_icon.png", TAB_ICON_CC_THRESHOLD, ("镐斧", "斧头", "斧")),
    "hand": ToolSpec("hand", "空手", 320.0, "wheel_hand_icon.png", "sobel", WHEEL_SOBEL_CC_THRESHOLD, None, ACTION_ICON_CC_THRESHOLD, "hand_tab_icon.png", TAB_ICON_CC_THRESHOLD, ("空手",)),
}


@dataclass(frozen=True)
class ToolTabAnchor:
    """动态检出的 `[Tab]` 圆角胶囊锚点（原始帧像素坐标与实测缩放比）。"""

    x: int
    y: int
    w: int
    h: int
    scale: float
    cc_score: float
    sq_score: float
    detected: bool = True

    def rel_roi(self, rel_720: tuple[float, float, float, float], fw: int, fh: int) -> tuple[int, int, int, int]:
        dx, dy, rw, rh = rel_720
        s = self.scale
        x0 = max(0, min(fw - 1, int(math.floor(self.x + dx * s))))
        y0 = max(0, min(fh - 1, int(math.floor(self.y + dy * s))))
        x1 = max(x0 + 1, min(fw, int(math.ceil(self.x + (dx + rw) * s))))
        y1 = max(y0 + 1, min(fh, int(math.ceil(self.y + (dy + rh) * s))))
        return (x0, y0, x1 - x0, y1 - y0)


def _is_full_frame(frame: np.ndarray) -> bool:
    return frame.shape[1] >= 960 and frame.shape[0] >= 540


def _candidate_scales(frame: np.ndarray, *, scale_hint: float | None = None, allow_cropped: bool = False) -> list[float]:
    if scale_hint is not None and scale_hint > 0.1:
        raw = [float(scale_hint) * j for j in (1.0, 0.96, 1.04, 0.92)]
    elif _is_full_frame(frame) and not allow_cropped:
        raw = [frame_scale_720(frame) * j for j in SCALE_JITTER]
    else:
        raw = list(CROPPED_CANDIDATE_SCALES)
    out: list[float] = []
    for s in raw:
        sr = round(float(s), 4)
        if 0.35 <= sr <= 4.5 and sr not in out:
            out.append(sr)
    return out


class ToolWheelVision:
    """多分辨率通用的 `Tab` 工具轮盘与右下角 HUD 识别器。"""

    def __init__(
        self, *, tools_root: Path | str = DEFAULT_TOOLS_IMAGE_ROOT,
        fishing_root: Path | str = DEFAULT_FISHING_IMAGE_ROOT,
        specs: Mapping[str, ToolSpec] | None = None, fullscreen: bool = False,
    ) -> None:
        self.tools_root, self.fishing_root, self.fullscreen = Path(tools_root), Path(fishing_root), bool(fullscreen)
        self.specs: dict[str, ToolSpec] = dict(DEFAULT_TOOL_SPECS if specs is None else specs)
        self._tool_tab = self._load_image("tool_tab.png", cv2.IMREAD_COLOR)
        self._wheel_tpls: dict[str, np.ndarray] = {}
        self._action_tpls: dict[str, np.ndarray] = {}
        self._tab_tpls: dict[str, np.ndarray] = {}
        self._scaled_cache: dict[tuple[str, float], np.ndarray] = {}
        for tid, sp in self.specs.items():
            if sp.wheel_template and (im := self._load_image(sp.wheel_template, cv2.IMREAD_GRAYSCALE)) is not None:
                self._wheel_tpls[tid] = im
            if sp.action_template and (im := self._load_image(sp.action_template, cv2.IMREAD_GRAYSCALE)) is not None:
                self._action_tpls[tid] = (im >= 128).astype(np.uint8) * 255
            if sp.tab_template and (im := self._load_image(sp.tab_template, cv2.IMREAD_COLOR)) is not None:
                self._tab_tpls[tid] = im

    def _load_image(self, filename: str, flags: int) -> np.ndarray | None:
        for root in (self.tools_root, self.fishing_root):
            if (img := _imread_unicode(root / filename, flags)) is not None:
                return img
        return None

    def _get_scaled(self, key: str, base: np.ndarray, scale: float, *, binary: bool = False) -> np.ndarray:
        ck = (key, round(float(scale), 4))
        if ck not in self._scaled_cache:
            self._scaled_cache[ck] = _resize_template(base, ck[1], binary=binary)
        return self._scaled_cache[ck]

    @property
    def tool_tab_ready(self) -> bool:
        return self._tool_tab is not None

    def is_tool_ready(self, tool_id: str) -> bool:
        return tool_id in self._action_tpls or tool_id in self._tab_tpls or tool_id in self._wheel_tpls

    def locate_tool_tab(
        self, frame: np.ndarray | None, *, allow_full_search: bool = False, scale_hint: float | None = None,
    ) -> ToolTabAnchor | None:
        """在任意分辨率帧（或 HUD 裁剪图）中多尺度定位 `[Tab]` 胶囊。"""
        if self._tool_tab is None or frame is None or getattr(frame, "ndim", 0) != 3 or frame.size == 0:
            return None
        fh, fw = frame.shape[:2]
        full = _is_full_frame(frame)
        rx, ry, rw, rh = scale_roi_720(TOOL_TAB_SEARCH_ROI, fw, fh, anchor="bottom_right") if (full and not allow_full_search) else (0, 0, fw, fh)
        crop = frame[ry : ry + rh, rx : rx + rw]
        ch, cw = crop.shape[:2]
        best: ToolTabAnchor | None = None
        for s in _candidate_scales(frame, scale_hint=scale_hint, allow_cropped=(not full or allow_full_search)):
            tpl = self._get_scaled("tool_tab", self._tool_tab, s)
            th, tw = tpl.shape[:2]
            if ch < th or cw < tw:
                continue
            _, mv, _, ml = cv2.minMaxLoc(cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED))
            cc = float(mv)
            if best is not None and cc <= best.cc_score:
                continue
            lx, ly = int(ml[0]), int(ml[1])
            sq = 1.0 - float(cv2.matchTemplate(crop[ly : ly + th, lx : lx + tw], tpl, cv2.TM_SQDIFF_NORMED)[0, 0])
            best = ToolTabAnchor(rx + lx, ry + ly, tw, th, s, cc, sq, detected=True)
            if cc >= 0.96 and sq >= 0.95:
                break
        if best is not None and best.cc_score >= TOOL_TAB_CC_THRESHOLD and best.sq_score >= TOOL_TAB_SQ_THRESHOLD:
            return best
        return None

    def is_tool_visible(self, frame: np.ndarray | None, runtime: Any = None, *, allow_ocr: bool = False, allow_full_search: bool = False) -> bool:
        if frame is None or getattr(frame, "size", 0) == 0:
            return False
        if self.locate_tool_tab(frame, allow_full_search=allow_full_search) is not None:
            return True
        if allow_ocr and runtime is not None and callable(getattr(runtime, "ocr", None)):
            f720 = normalize_frame_720(frame)
            roi = scale_roi_720(TOOL_TAB_ROI, f720.shape[1], f720.shape[0], anchor="bottom_right")
            return any("tab" in str(getattr(h, "text", "")).lower() for h in (runtime.ocr(roi=roi, frame=f720) or ()))
        return False

    def action_icon_score(
        self, frame: np.ndarray | None, tool_id: str, *, roi: tuple[int, int, int, int] | None = None,
        min_brightness: int = 195, anchor: ToolTabAnchor | None = None, allow_full_search: bool = False,
    ) -> float:
        base = self._action_tpls.get(tool_id)
        if base is None or frame is None or getattr(frame, "ndim", 0) != 3 or frame.size == 0:
            return 0.0
        fh, fw = frame.shape[:2]
        anc = anchor if anchor is not None else self.locate_tool_tab(frame, allow_full_search=allow_full_search)
        if roi is not None:
            rx, ry, rw, rh = roi
            scales = _candidate_scales(frame, scale_hint=(anc.scale if anc is not None else None))
        elif anc is not None:
            rx, ry, rw, rh = anc.rel_roi(ACTION_ICON_REL_TAB, fw, fh)
            scales = [round(anc.scale * j, 4) for j in (1.0, 0.96, 1.04)]
        elif _is_full_frame(frame):
            rx, ry, rw, rh = scale_roi_720(ACTION_ICON_ROI, fw, fh, anchor="bottom_right")
            scales = _candidate_scales(frame)
        else:
            return 0.0
        crop = frame[ry : ry + rh, rx : rx + rw]
        if crop.size == 0:
            return 0.0
        white = extract_white_silhouette(crop, min_brightness=min_brightness)
        ref_s = anc.scale if anc is not None else frame_scale_720(frame)
        if int(np.count_nonzero(white)) < max(30, int(round(80.0 * ref_s * ref_s))):
            return 0.0
        ch, cw = white.shape[:2]
        best = 0.0
        for s in scales:
            tpl = self._get_scaled(f"act:{tool_id}", base, s, binary=True)
            if tpl.shape[0] <= ch and tpl.shape[1] <= cw:
                best = max(best, float(cv2.matchTemplate(white, tpl, cv2.TM_CCOEFF_NORMED).max()))
        return best

    def tab_icon_score(
        self, frame: np.ndarray | None, tool_id: str, *, anchor: ToolTabAnchor | None = None, allow_full_search: bool = False,
    ) -> float:
        base = self._tab_tpls.get(tool_id)
        if base is None or frame is None or getattr(frame, "ndim", 0) != 3 or frame.size == 0:
            return 0.0
        anc = anchor if anchor is not None else self.locate_tool_tab(frame, allow_full_search=allow_full_search)
        if anc is None:
            return 0.0
        rx, ry, rw, rh = anc.rel_roi(TAB_ICON_REL_TAB, frame.shape[1], frame.shape[0])
        crop = frame[ry : ry + rh, rx : rx + rw]
        ch, cw = crop.shape[:2]
        best = 0.0
        for j in (1.0, 0.96, 1.04):
            tpl = self._get_scaled(f"tab:{tool_id}", base, anc.scale * j)
            if tpl.shape[0] <= ch and tpl.shape[1] <= cw:
                best = max(best, float(cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED).max()))
        return best

    def is_tool_equipped(self, frame: np.ndarray | None, tool_id: str, *, allow_full_search: bool = False) -> bool:
        spec = self.specs.get(tool_id)
        if spec is None or frame is None or getattr(frame, "size", 0) == 0:
            return False
        anc = self.locate_tool_tab(frame, allow_full_search=allow_full_search)
        if tool_id == "axe":
            return (
                self.action_icon_score(frame, "axe", anchor=anc, allow_full_search=allow_full_search) >= spec.action_threshold
                or self.tab_icon_score(frame, "axe", anchor=anc, allow_full_search=allow_full_search) >= spec.tab_threshold
            )
        if tool_id == "hand":
            hand_tab = self.tab_icon_score(frame, "hand", anchor=anc, allow_full_search=allow_full_search)
            if hand_tab < spec.tab_threshold:
                return False
            axe_act = self.action_icon_score(frame, "axe", anchor=anc, allow_full_search=allow_full_search)
            rod_act = self.action_icon_score(frame, "rod", anchor=anc, allow_full_search=allow_full_search)
            axe_tab = self.tab_icon_score(frame, "axe", anchor=anc, allow_full_search=allow_full_search)
            return axe_act < ACTION_ICON_CC_THRESHOLD and rod_act < ACTION_ICON_CC_THRESHOLD and hand_tab > axe_tab + 0.12
        if tool_id in self._action_tpls and self.action_icon_score(frame, tool_id, anchor=anc, allow_full_search=allow_full_search) >= spec.action_threshold:
            return True
        return tool_id in self._tab_tpls and self.tab_icon_score(frame, tool_id, anchor=anc, allow_full_search=allow_full_search) >= spec.tab_threshold

    def find_wheel_slot_with_score(
        self, frame: np.ndarray | None, tool_id: str, *, native_coords: bool = False,
        scale_hint: float | None = None, allow_full_search: bool = False,
    ) -> tuple[tuple[int, int], float] | None:
        """定位已打开 `Tab` 轮盘内的目标工具槽位中心及匹配分（`sobel` 双态通用且防零方差假 `1.0`）。"""
        spec, base = self.specs.get(tool_id), self._wheel_tpls.get(tool_id)
        if spec is None or base is None or frame is None or getattr(frame, "ndim", 0) != 3 or frame.size == 0:
            return None
        fh, fw = frame.shape[:2]
        full = _is_full_frame(frame)
        rx, ry, rw, rh = scale_roi_720(WHEEL_SEARCH_ROI, fw, fh, anchor="center") if (full and not allow_full_search) else (0, 0, fw, fh)
        crop = frame[ry : ry + rh, rx : rx + rw]
        ch, cw = crop.shape[:2]
        scales = _candidate_scales(frame, scale_hint=scale_hint, allow_cropped=(not full or allow_full_search))
        best_val, best_pt, best_s = -1.0, None, 1.0

        if spec.wheel_mode == "sobel":
            # HSV-V 通道梯度幅值对亮黄选中底与米白未选中底双态几乎不变。
            feat_crop = sobel_magnitude(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 2])
            for s in scales:
                tpl = self._get_scaled(f"whl:{tool_id}", base, s)
                th, tw = tpl.shape[:2]
                if th > ch or tw > cw:
                    continue
                st = sobel_magnitude(tpl)
                res = cv2.matchTemplate(feat_crop, st, cv2.TM_CCOEFF_NORMED)
                # 屏蔽纯平坦零梯度死区，防止 OpenCV float32 TM_CCOEFF_NORMED 除零舍入返回假 1.0。
                energy = cv2.boxFilter(feat_crop, cv2.CV_32F, (tw, th), anchor=(0, 0), normalize=True)
                valid_e = energy[: res.shape[0], : res.shape[1]]
                min_e = max(1.5, float(np.mean(st)) * 0.15)
                res[(~np.isfinite(res)) | (valid_e < min_e)] = -1.0
                _, mv, _, ml = cv2.minMaxLoc(res)
                if float(mv) > best_val:
                    best_val, best_s = float(mv), s
                    best_pt = (rx + int(ml[0]) + tw // 2, ry + int(ml[1]) + th // 2)
                    if best_val >= 0.80:
                        break
        else:
            for s in scales:
                tpl = self._get_scaled(f"whl_bin:{tool_id}", base, s, binary=True)
                th, tw = tpl.shape[:2]
                if th > ch or tw > cw:
                    continue
                glyph = extract_wheel_dark_glyph(crop, scale=s)
                if int(np.count_nonzero(glyph)) < max(40, int(round(120.0 * s * s))):
                    continue
                _, mv, _, ml = cv2.minMaxLoc(cv2.matchTemplate(glyph, tpl, cv2.TM_CCOEFF_NORMED))
                if float(mv) > best_val:
                    best_val, best_s = float(mv), s
                    best_pt = (rx + int(ml[0]) + tw // 2, ry + int(ml[1]) + th // 2)
                    if best_val >= 0.85:
                        break

        if best_pt is None or best_val < spec.wheel_threshold:
            return None
        if native_coords:
            return (best_pt, best_val)
        use_full_map = full and not allow_full_search
        return (map_center_point_frame_to_720(best_pt, fw, fh) if use_full_map else (int(round(best_pt[0] / best_s)), int(round(best_pt[1] / best_s))), best_val)

    def find_wheel_slot(self, frame: np.ndarray | None, tool_id: str, *, native_coords: bool = False, scale_hint: float | None = None, allow_full_search: bool = False) -> tuple[int, int] | None:
        hit = self.find_wheel_slot_with_score(frame, tool_id, native_coords=native_coords, scale_hint=scale_hint, allow_full_search=allow_full_search)
        return None if hit is None else hit[0]

    def default_slot_xy(self, tool_id: str, *, frame_shape: tuple[int, ...] | None = None, native_coords: bool = False) -> tuple[int, int]:
        """按 9 格 `40°` 轮盘默认角度推算槽位中心（`0°=12:00`）。"""
        spec = self.specs.get(tool_id)
        ang = math.radians(0.0 if spec is None else spec.slot_angle_deg)
        pt = (WHEEL_CENTER_XY[0] + WHEEL_RADIUS_720 * math.sin(ang), WHEEL_CENTER_XY[1] - WHEEL_RADIUS_720 * math.cos(ang))
        if native_coords and frame_shape is not None and len(frame_shape) >= 2:
            return map_center_point_720_to_frame(pt, int(frame_shape[1]), int(frame_shape[0]))
        return (int(round(pt[0])), int(round(pt[1])))

    is_wheel_slot_highlighted = staticmethod(is_wheel_slot_highlighted)


def ensure_tool_equipped(
    runtime: Any, adapter: Any, vision: ToolWheelVision, tool_id: str, *,
    frame: np.ndarray | None = None, max_attempts: int = 2,
    dismiss_popup_fn: Callable[[Any, np.ndarray], tuple[bool, np.ndarray | None]] | None = None,
) -> bool:
    """通用 `Tab` 工具轮盘自动切工具（支持长按/切换双模式、锁指针/自由光标及任意分辨率）。"""
    spec = vision.specs.get(tool_id)
    label = tool_id if spec is None else spec.display_name
    if spec is None or not vision.is_tool_ready(tool_id):
        runtime.log(f"工具「{label}」({tool_id}) 缺少识别模板，请先补充 resource/image/tools/ 模板或手动切换。")
        return False

    curr = runtime.capture() if frame is None else frame
    if curr is not None and vision.is_tool_equipped(curr, tool_id):
        return True
    if curr is not None and vision.tool_tab_ready and not vision.is_tool_visible(curr) and dismiss_popup_fn is not None:
        cleared, refreshed = dismiss_popup_fn(runtime, curr)
        if cleared and refreshed is not None and vision.is_tool_equipped(refreshed, tool_id):
            return True

    # 保持原局部导入路径，兼容既有单测 `mock.patch("navigation.controller.relative_camera")` 锚点。
    from navigation.controller import relative_camera

    tool_vk = resolve_tool_ring_vk(runtime)
    has_ft = callable(getattr(runtime, "find_text", None))

    def _badge(img: np.ndarray) -> bool:
        if not has_ft:
            return False
        f7 = normalize_frame_720(img)
        return runtime.find_text(WHEEL_BADGE_KEYWORDS, roi=scale_roi_720(WHEEL_BADGE_ROI, f7.shape[1], f7.shape[0], anchor="top_right"), frame=f7) is not None
    def _selected(img: np.ndarray, s720: tuple[int, int]) -> bool:
        if is_wheel_slot_highlighted(img, map_center_point_720_to_frame(s720, img.shape[1], img.shape[0])):
            return True
        if spec.labels and has_ft:
            f7 = normalize_frame_720(img)
            return runtime.find_text(spec.labels, roi=scale_roi_720((max(0, s720[0] - 80), max(0, s720[1] - 95), 160, 72), f7.shape[1], f7.shape[0], anchor="center"), frame=f7) is not None
        return False
    def _locate(img: np.ndarray) -> tuple[int, int]:
        if (found := vision.find_wheel_slot(img, tool_id, native_coords=False)) is not None:
            return found
        if spec.labels and has_ft:
            f7 = normalize_frame_720(img)
            hit = runtime.find_text(spec.labels, roi=scale_roi_720(WHEEL_SEARCH_ROI, f7.shape[1], f7.shape[0], anchor="center"), frame=f7)
            box = getattr(hit, "box", None) if hit is not None else None
            if box is not None and len(box) == 4:
                return map_center_point_frame_to_720((box[0] + box[2] * 0.5, box[1] + box[3] * 0.5), f7.shape[1], f7.shape[0])
        return vision.default_slot_xy(tool_id)

    for _ in range(max(1, int(max_attempts))):
        if getattr(runtime, "stopped", False):
            return False
        adapter.check()
        tab_held, slot_720 = False, vision.default_slot_xy(tool_id)
        try:
            if adapter.controller.post_key_down(tool_vk).wait().succeeded:
                adapter.held.add(tool_vk)
                tab_held = True
            runtime.sleep(0.28)
            wf = runtime.capture()
            if wf is None or (not _badge(wf) and vision.find_wheel_slot(wf, tool_id) is None):
                runtime.sleep(0.20)
                wf = runtime.capture()
                if wf is None or (not _badge(wf) and vision.find_wheel_slot(wf, tool_id) is None):
                    continue
            slot_720 = _locate(wf)
            vx = int(slot_720[0] - WHEEL_CENTER_XY[0])
            vy = round((slot_720[1] - WHEEL_CENTER_XY[1]) / getattr(runtime, "capture_vertical_scale", 1.0))
            relative_camera(runtime.controller, vx, vy)
            runtime.sleep(0.15)
            sel = runtime.capture()
            if sel is not None and not _selected(sel, slot_720):
                relative_camera(runtime.controller, int(round(vx * 1.4)), int(round(vy * 1.4)))
                runtime.sleep(0.12)
                sel = runtime.capture()
            if sel is not None and not _selected(sel, slot_720):
                f7w = max(1, int(round(sel.shape[1] * BASE_HEIGHT / max(1, sel.shape[0]))))
                mx, my = map_center_point_720_to_frame(slot_720, f7w, BASE_HEIGHT)
                runtime.move(mx, my)
                runtime.sleep(0.14)
        finally:
            if tab_held:
                adapter.release_key(tool_vk)
        runtime.sleep(0.42)
        after = runtime.capture()
        if after is not None and _badge(after):
            f7w = max(1, int(round(after.shape[1] * BASE_HEIGHT / max(1, after.shape[0]))))
            cx, cy = map_center_point_720_to_frame(slot_720, f7w, BASE_HEIGHT)
            runtime.click(cx, cy, post_delay=0.42)
            after = runtime.capture()
            if after is not None and _badge(after):
                runtime.controller.post_click_key(tool_vk).wait()
                runtime.sleep(0.25)
                after = runtime.capture()
        if after is not None and vision.is_tool_equipped(after, tool_id):
            runtime.log(f"已自动通过工具轮盘切换为「{label}」。", detail=True)
            return True
    runtime.log(f"未能自动切换为「{label}」，请确认工具轮盘中已配置或手动切换后重试。")
    return False
