"""Find Petit Planet's quest marker: a yellow ring, a dark inner band, and a light dot.

Measured on a live English-client frame at 1280×720 (ring left of a tree, see
``tests/fixtures/quest/first_day_dinner_720p.jpg``). Radii are fractions of the
ring's outer radius R, about 14 px at 720p:

- Light dot, r < 0.18R: RGB (234, 231, 214), HSV (26, 22, 234).
- Dark band, 0.21R–0.54R: neutral grey RGB (71, 69, 64), HSV (21, 25, 71). Blurred
  or downscaled captures lift it toward RGB (158, 146, 88); it stays well under
  the ring's brightness either way.
- Yellow ring, 0.6R–0.96R: RGB (255, 233, 114), HSV (25, 138–141, 255).
- Arrow: a solid triangle of the same yellow (sometimes paler, RGB 255, 241, 161)
  at 1.6R–2.2R that points at the quest. 0° is right, positive angles point down.

A candidate has to show all of these rings in order. Scoring the band profile
instead of the yellow at the enclosing radius is what separates the real marker
(score about 0.9) from leaves, fruit, and HUD paint (under 0.6). Distance text
under the ring is optional; a missing ``Nm`` label is not a miss.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import math
from pathlib import Path
import re

import cv2
import numpy as np


_DISTANCE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*m\b", re.IGNORECASE)
# Outer radius at a 720 px short side. The ring is screen-space UI and measures
# 14 px live; the margin covers rounding at other display scales.
_RADIUS_MIN_720 = 9.0
_RADIUS_MAX_720 = 24.0
_RING_HSV_LOW = (20, 100, 200)
_RING_HSV_HIGH = (32, 200, 255)
_PALE_HSV_LOW = (20, 50, 220)
_PALE_HSV_HIGH = (32, 120, 255)
# Below this the candidate is not acted on. The live ring scores about 0.9.
MIN_MARKER_SCORE = 0.6
_DEBUG_DIR = Path(__file__).resolve().parents[2] / "debug" / "quest"


@dataclass(frozen=True)
class QuestMarker:
    x: int
    y: int
    radius: int
    score: float
    arrow_angle_deg: float | None = None
    parts: dict[str, float] = field(default_factory=dict, compare=False, hash=False)

    @property
    def distance_roi(self) -> tuple[int, int, int, int]:
        """Box under the ring where a distance label is drawn, when the game shows one."""
        width = max(72, self.radius * 6)
        height = max(28, self.radius * 2)
        left = max(0, self.x - width // 2)
        top = self.y + self.radius + 2
        return (left, top, width, height)

    def as_dict(self) -> dict:
        return {
            "x": self.x,
            "y": self.y,
            "radius": self.radius,
            "score": round(self.score, 3),
            "arrow_angle_deg": None if self.arrow_angle_deg is None else round(self.arrow_angle_deg, 1),
            "parts": {key: round(value, 3) for key, value in self.parts.items()},
        }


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


_ANGLES = np.radians(np.arange(0, 360, 10, dtype=np.float32))


def _ring_samples(cx: float, cy: float, radius: float, shape) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = shape[:2]
    xs = np.rint(cx + radius * np.cos(_ANGLES)).astype(int)
    ys = np.rint(cy + radius * np.sin(_ANGLES)).astype(int)
    inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    return xs[inside], ys[inside], inside


def _fraction(mask: np.ndarray, cx: float, cy: float, fractions: tuple[float, ...], outer: float) -> float:
    hits = 0
    total = 0
    for fraction in fractions:
        xs, ys, inside = _ring_samples(cx, cy, outer * fraction, mask.shape)
        total += int(inside.size)
        hits += int(np.count_nonzero(mask[ys, xs]))
    return hits / float(total) if total else 0.0


def _profile(hsv: np.ndarray, yellow: np.ndarray, cx: float, cy: float, outer: float) -> dict[str, float]:
    """Share of each expected band that looks right, each in 0..1."""
    value = hsv[:, :, 2]
    saturation = hsv[:, :, 1]
    ring = _fraction(yellow, cx, cy, (0.68, 0.78, 0.88), outer)
    ring_value = 255.0
    xs, ys, _inside = _ring_samples(cx, cy, outer * 0.78, hsv.shape)
    if xs.size:
        lit = value[ys, xs][yellow[ys, xs] > 0]
        if lit.size:
            ring_value = float(np.median(lit))
    dark = ((value.astype(np.float32) <= ring_value * 0.72) & (yellow == 0)).astype(np.uint8)
    band = _fraction(dark, cx, cy, (0.33, 0.43), outer)
    outside = 1.0 - _fraction(yellow, cx, cy, (1.18, 1.32), outer)
    core = max(1, int(round(outer * 0.12)))
    x, y = int(round(cx)), int(round(cy))
    patch_s = saturation[max(0, y - core) : y + core + 1, max(0, x - core) : x + core + 1]
    patch_v = value[max(0, y - core) : y + core + 1, max(0, x - core) : x + core + 1]
    if patch_v.size == 0:
        dot = 0.0
    else:
        light = (patch_s <= 100) & (patch_v >= 150) & (patch_v.astype(np.float32) >= ring_value * 0.6)
        dot = float(np.mean(light))
    return {"ring": ring, "band": band, "dot": dot, "outside": outside}


def _score(parts: dict[str, float]) -> float:
    if parts["ring"] < 0.75 or parts["band"] < 0.6 or parts["dot"] < 0.5 or parts["outside"] < 0.7:
        return 0.0
    return 0.4 * parts["ring"] + 0.25 * parts["band"] + 0.15 * parts["dot"] + 0.2 * parts["outside"]


def _arrow_angle(hsv: np.ndarray, yellow: np.ndarray, cx: float, cy: float, radius: float) -> float | None:
    """Degrees from the ring center to the arrow triangle. 0 is right, positive is down.

    Only a compact blob of triangle size counts, so yellow scenery that spills
    into the search band does not drag the angle.
    """
    height, width = yellow.shape[:2]
    reach = int(math.ceil(radius * 2.6)) + 2
    x0, x1 = max(0, int(cx) - reach), min(width, int(cx) + reach + 1)
    y0, y1 = max(0, int(cy) - reach), min(height, int(cy) + reach + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    pale = cv2.inRange(hsv[y0:y1, x0:x1], _PALE_HSV_LOW, _PALE_HSV_HIGH)
    paint = cv2.bitwise_or(pale, yellow[y0:y1, x0:x1])
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    band = ((dist >= radius * 1.3) & (dist <= radius * 2.6)).astype(np.uint8)
    paint = cv2.bitwise_and(paint, paint, mask=band)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(paint, connectivity=8)
    best = None
    best_err = None
    for index in range(1, count):
        area = float(stats[index, cv2.CC_STAT_AREA])
        if area < max(8.0, 0.15 * radius * radius) or area > 2.5 * radius * radius:
            continue
        bx, by = centroids[index]
        gx, gy = bx + x0, by + y0
        err = abs(math.hypot(gx - cx, gy - cy) - 1.9 * radius)
        if err > 0.6 * radius:
            continue
        if best_err is None or err < best_err:
            best, best_err = (gx, gy), err
    if best is None:
        return None
    return math.degrees(math.atan2(best[1] - cy, best[0] - cx))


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
    parts = _profile(hsv, yellow, cx, cy, radius)
    parts["round"] = float(circularity)
    score = _score(parts) * min(1.0, max(circularity, 0.6) / 0.85)
    if score <= 0.0:
        return None
    arrow = _arrow_angle(hsv, yellow, cx, cy, radius)
    return QuestMarker(int(round(cx)), int(round(cy)), int(round(radius)), score, arrow, parts)


def _yellow_mask(hsv: np.ndarray) -> np.ndarray:
    yellow = cv2.inRange(hsv, _RING_HSV_LOW, _RING_HSV_HIGH)
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _mask_hud(yellow)
    return yellow


def find_marker_candidates(frame: np.ndarray) -> tuple[list[QuestMarker], np.ndarray]:
    """Every ring-shaped candidate with its score (strongest first) and the yellow mask."""
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[0] < 200 or frame.shape[1] < 200:
        return [], np.zeros((1, 1), dtype=np.uint8)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yellow = _yellow_mask(hsv)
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
        moments = cv2.moments(contour)
        if moments["m00"] > 0:
            # The enclosing circle drifts toward stray yellow; the filled-area
            # centroid lands on the light dot.
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
            radius = max(math.sqrt(area / math.pi), radius * 0.9)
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
    found.sort(key=lambda item: item.score, reverse=True)
    return found, yellow


def analyze_quest_marker(
    frame: np.ndarray, *, min_score: float = MIN_MARKER_SCORE,
) -> tuple[QuestMarker | None, np.ndarray]:
    """Return the best marker at or above ``min_score`` and the yellow-ring mask."""
    found, yellow = find_marker_candidates(frame)
    return pick_marker(found, frame.shape[1], min_score=min_score), yellow


def pick_marker(
    candidates: list[QuestMarker], frame_width: int, *, min_score: float = MIN_MARKER_SCORE,
) -> QuestMarker | None:
    """Highest score at or above ``min_score``; ties lean toward the screen center."""
    found = [item for item in candidates if item.score >= min_score]
    if not found:
        return None
    center_x = frame_width / 2.0

    def rank(item: QuestMarker) -> float:
        offset = abs(item.x - center_x) / max(1.0, center_x)
        return item.score - 0.05 * offset

    return max(found, key=rank)


def find_quest_marker(frame: np.ndarray) -> QuestMarker | None:
    """Return the strongest yellow-ring marker, if any passes the score floor."""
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
