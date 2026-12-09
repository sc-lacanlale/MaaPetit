"""Find Petit Planet's on-screen quest marker: a yellow ring around a black dot.

The ring is detected by color, not by a cropped template. A real
``quest_marker_en.png`` from the English client can replace this later;
until then the hue and the dark center are the whole detector.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

import cv2
import numpy as np


_DISTANCE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*m\b", re.IGNORECASE)
# World view, leaving a margin for the top-left quest tracker and the bottom HUD.
MARKER_ROI = (40, 70, 1200, 520)


@dataclass(frozen=True)
class QuestMarker:
    x: int
    y: int
    radius: int
    score: float

    @property
    def distance_roi(self) -> tuple[int, int, int, int]:
        """Tight box under the ring where the ``5m`` label is drawn."""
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


def find_quest_marker(frame: np.ndarray) -> QuestMarker | None:
    """Return the yellow-ring marker closest to the horizontal center, if any."""
    if frame is None or frame.ndim != 3 or frame.shape[0] < 200 or frame.shape[1] < 200:
        return None
    x0, y0, width, height = MARKER_ROI
    y1 = min(frame.shape[0], y0 + height)
    x1 = min(frame.shape[1], x0 + width)
    crop = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (16, 130, 150), (40, 255, 255))
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    best: QuestMarker | None = None
    center_x = crop.shape[1] / 2.0
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < 80 or area > 4500:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0:
            continue
        circularity = 4.0 * math.pi * area / (perimeter * perimeter)
        if circularity < 0.45:
            continue
        bx, by, bw, bh = cv2.boundingRect(contour)
        if bw < 10 or bh < 10 or bw > 90 or bh > 90:
            continue
        ratio = bw / float(bh)
        if ratio < 0.65 or ratio > 1.5:
            continue
        cx = bx + bw // 2
        cy = by + bh // 2
        inner = max(2, min(bw, bh) // 6)
        patch = gray[max(0, cy - inner) : cy + inner, max(0, cx - inner) : cx + inner]
        if patch.size == 0 or float(patch.mean()) > 85:
            continue
        # Prefer a marker already near the middle of the view.
        offset = abs(cx - center_x) / max(1.0, center_x)
        score = circularity - 0.15 * offset
        marker = QuestMarker(x0 + cx, y0 + cy, max(bw, bh) // 2, score)
        if best is None or marker.score > best.score:
            best = marker
    return best
