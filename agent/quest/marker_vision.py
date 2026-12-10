"""Find Petit Planet's quest marker: a yellow ring, a dark inner band, and a light center.

Measured on the English client (native-scale crop):

- Ring: about 40 px across and 6 px thick. RGB (255, 233, 114), OpenCV HSV
  about (25, 141, 255). Hue 20–32, saturation 100–200, value above 220.
- Inside that, a darker band RGB (158, 146, 88), then a nearly white center
  RGB (234, 231, 214), HSV (26, 22, 234). The center is light, not a black dot.
- A pale-yellow arrow just outside the ring (RGB 255, 241, 161) points at the
  quest. Its angle is 0° to the right and positive downward.

Beige stone and yellow-green grass sit outside this saturation and hue, and a
candidate still has to be round, the right size, and light in the middle.
Distance text under the ring is optional; a missing ``Nm`` label is not a miss.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path
import re

import cv2
import numpy as np


_DISTANCE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*m\b", re.IGNORECASE)
# 720p-short-side capture. A 40 px ring is radius ~20; thickness pushes the
# outer edge a little past that, so 15–30 px covers the measured marker.
# A 40 px native ring shrinks when the capture is scaled to a 720 px short side.
_RADIUS_MIN_720 = 8.0
_RADIUS_MAX_720 = 32.0
_RING_HSV_LOW = (20, 100, 220)
_RING_HSV_HIGH = (32, 200, 255)
# Arrow saturation sits just under the ring (measured S 94).
_ARROW_HSV_LOW = (20, 50, 220)
_ARROW_HSV_HIGH = (32, 120, 255)
_DEBUG_DIR = Path(__file__).resolve().parents[2] / "debug" / "quest"


@dataclass(frozen=True)
class QuestMarker:
    x: int
    y: int
    radius: int
    score: float
    arrow_angle_deg: float | None = None

    @property
    def distance_roi(self) -> tuple[int, int, int, int]:
        """Box under the ring where a distance label is drawn, when the game shows one."""
        width = max(72, self.radius * 6)
        height = max(28, self.radius * 2)
        left = max(0, self.x - width // 2)
        top = self.y + self.radius + 2
        return (left, top, width, height)


def parse_distance_meters(text: str) -> float | None:
    """Read a distance label such as ``5m`` or ``12.5 m``. ``0`` is not a distance."""
    if not text:
        return None
    match = _DISTANCE_RE.search(text.replace("O", "0"))
    if match is None:
        return None
    value = float(match.group(1))
    if value <= 0 or value > 999:
        return None
    return value


def _scale(frame_height: int) -> float:
    return max(0.5, float(frame_height) / 720.0)


def _radius_limits(frame_height: int) -> tuple[int, int]:
    scale = _scale(frame_height)
    return (
        max(8, int(round(_RADIUS_MIN_720 * scale))),
        max(12, int(round(_RADIUS_MAX_720 * scale))),
    )


def _light_center(hsv: np.ndarray, cx: float, cy: float, radius: float) -> bool:
    """True when the middle is the pale core, not yellow paint or a dark hole."""
    inner = max(2, int(round(radius * 0.18)))
    x = int(round(cx))
    y = int(round(cy))
    patch = hsv[max(0, y - inner) : y + inner + 1, max(0, x - inner) : x + inner + 1]
    if patch.size == 0:
        return False
    saturation = float(patch[:, :, 1].mean())
    value = float(patch[:, :, 2].mean())
    # Light core, not the yellow paint of a HUD icon. Slightly dim centers still pass.
    return saturation <= 100.0 and value >= 150.0


def _arrow_angle(hsv: np.ndarray, cx: float, cy: float, radius: float) -> float | None:
    """Degrees from the ring center to the pale arrow. 0 is right, positive is down."""
    pale = cv2.inRange(hsv, _ARROW_HSV_LOW, _ARROW_HSV_HIGH)
    height, width = pale.shape[:2]
    yy, xx = np.ogrid[:height, :width]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    band = (dist >= radius + 3.0) & (dist <= radius + max(18.0, radius * 1.3))
    pale[~band] = 0
    ys, xs = np.nonzero(pale)
    if xs.size < 8:
        return None
    angle = math.degrees(math.atan2(float(ys.mean()) - cy, float(xs.mean()) - cx))
    return angle


def _hud_rects(width: int, height: int) -> tuple[tuple[int, int, int, int], ...]:
    """Tracker, top-right buttons, and the bottom corners. Scaled from 1280×720."""
    sx = width / 1280.0
    sy = height / 720.0

    def box(x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
        return (int(x * sx), int(y * sy), int(w * sx), int(h * sy))

    return (
        box(0, 0, 500, 220),      # ping, quest title, yellow step line
        box(1020, 0, 260, 140),   # X / E
        box(0, 590, 230, 130),    # cursor hint
        box(1060, 480, 220, 240), # Tab
    )


def _mask_hud(yellow: np.ndarray) -> None:
    height, width = yellow.shape[:2]
    for x, y, w, h in _hud_rects(width, height):
        yellow[y : y + h, x : x + w] = 0


def _in_hud(x: float, y: float, width: int, height: int) -> bool:
    for left, top, w, h in _hud_rects(width, height):
        if left <= x < left + w and top <= y < top + h:
            return True
    return False


def _ring_coverage(mask: np.ndarray, cx: float, cy: float, radius: float) -> float:
    """Share of the circumference that is actually yellow. This is the score basis."""
    height, width = mask.shape[:2]
    hits = 0
    total = 0
    for deg in range(0, 360, 12):
        ang = math.radians(deg)
        for delta in (-2.0, 0.0, 2.0):
            x = int(round(cx + (radius + delta) * math.cos(ang)))
            y = int(round(cy + (radius + delta) * math.sin(ang)))
            total += 1
            if 0 <= x < width and 0 <= y < height and mask[y, x]:
                hits += 1
    if total == 0:
        return 0.0
    return hits / float(total)


def _consider(
    hsv: np.ndarray,
    yellow: np.ndarray,
    *,
    cx: float,
    cy: float,
    radius: float,
    circularity: float,
    r_min: int,
    r_max: int,
) -> QuestMarker | None:
    height, width = hsv.shape[:2]
    if _in_hud(cx, cy, width, height):
        return None
    if radius < r_min or radius > r_max or circularity < 0.45:
        return None
    if not _light_center(hsv, cx, cy, radius):
        return None
    coverage = _ring_coverage(yellow, cx, cy, radius)
    if coverage < 0.28:
        return None
    arrow = _arrow_angle(hsv, cx, cy, radius)
    # Coverage of the yellow circumference times roundness. Not a fixed fallback.
    score = coverage * max(circularity, 0.5)
    return QuestMarker(int(round(cx)), int(round(cy)), int(round(radius)), score, arrow)


def analyze_quest_marker(frame: np.ndarray) -> tuple[QuestMarker | None, np.ndarray]:
    """Return the best marker and the yellow-ring mask (empty when the frame is unusable)."""
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[0] < 200 or frame.shape[1] < 200:
        empty = np.zeros((1, 1), dtype=np.uint8)
        return None, empty
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, _RING_HSV_LOW, _RING_HSV_HIGH)
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _mask_hud(yellow)
    r_min, r_max = _radius_limits(frame.shape[0])
    found: list[QuestMarker] = []
    contours, _ = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < 60:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0:
            continue
        circularity = 4.0 * math.pi * area / (perimeter * perimeter)
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        marker = _consider(
            hsv, yellow, cx=cx, cy=cy, radius=radius, circularity=circularity,
            r_min=r_min, r_max=r_max,
        )
        if marker is not None:
            found.append(marker)
    if not found:
        circles = cv2.HoughCircles(
            yellow,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(16, r_min * 2),
            param1=80,
            param2=10,
            minRadius=r_min,
            maxRadius=r_max,
        )
        if circles is not None:
            for cx, cy, radius in circles[0]:
                marker = _consider(
                    hsv, yellow, cx=float(cx), cy=float(cy), radius=float(radius),
                    circularity=0.85, r_min=r_min, r_max=r_max,
                )
                if marker is not None:
                    found.append(marker)
    if not found:
        return None, yellow
    center_x = frame.shape[1] / 2.0
    def rank(item: QuestMarker) -> float:
        offset = abs(item.x - center_x) / max(1.0, center_x)
        return item.score - 0.15 * offset
    best = max(found, key=rank)
    return best, yellow


def find_quest_marker(frame: np.ndarray) -> QuestMarker | None:
    """Return the yellow-ring marker closest to the horizontal center, if any."""
    marker, _mask = analyze_quest_marker(frame)
    return marker


def format_marker_log(marker: QuestMarker | None, *, sweep: int, sweeps: int) -> tuple[str, str]:
    """Chinese and English lines for one detection tick."""
    if marker is None:
        return (
            f"任务标记：未找到，中心无，半径无，得分 0，箭头无（环视 {sweep}/{sweeps}）。",
            f"Quest marker: not found, center n/a, radius n/a, score 0, arrow n/a (sweep {sweep}/{sweeps}).",
        )
    arrow_zh = "无" if marker.arrow_angle_deg is None else f"{marker.arrow_angle_deg:.0f}°"
    arrow_en = "none" if marker.arrow_angle_deg is None else f"{marker.arrow_angle_deg:.0f}°"
    return (
        f"任务标记：找到了，中心 ({marker.x}, {marker.y})，半径 {marker.radius}，得分 {marker.score:.2f}，箭头 {arrow_zh}。",
        f"Quest marker: found at ({marker.x}, {marker.y}), radius {marker.radius} px, score {marker.score:.2f}, arrow {arrow_en}.",
    )


def save_quest_debug(frame: np.ndarray, mask: np.ndarray, reason: str) -> str | None:
    """Write the frame and yellow mask under ``debug/quest/``. Returns a short path note."""
    try:
        _DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        safe = re.sub(r"[^a-z0-9_-]+", "-", reason.lower()).strip("-") or "miss"
        stem = f"{stamp}-{safe}"
        frame_path = _DEBUG_DIR / f"{stem}.png"
        mask_path = _DEBUG_DIR / f"{stem}-mask.png"
        if frame is None or not cv2.imwrite(str(frame_path), frame):
            return None
        cv2.imwrite(str(mask_path), mask if mask is not None else np.zeros((1, 1), np.uint8))
        return f"debug/quest/{stem}.png and debug/quest/{stem}-mask.png"
    except (OSError, cv2.error):
        return None
