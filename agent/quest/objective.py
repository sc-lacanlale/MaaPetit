"""Pick the quest step line out of the top-left tracker OCR.

The tracker draws a ping (``134ms``), then the quest title, then the step
under a yellow dot (``Talk to Mobai to start the dinner party``). The step
is what Auto Quest should read.
"""
from __future__ import annotations

from dataclasses import dataclass
import re


# Title sits under the ping. The yellow-dot step line is the next row, so the
# box has to reach past the title or OCR only returns "134ms First-Day Dinner".
TRACKER_ROI = (12, 24, 560, 250)

_PING_RE = re.compile(r"\d+\s*ms", re.IGNORECASE)
_HUD_RE = re.compile(
    r"\b(?:esc|home|tab|alt|show\s+cursor|starcove|backpack|uid)\b",
    re.IGNORECASE,
)
_STEP_RE = re.compile(
    r"\b(?:talk to|speak to|speak with|find|visit|meet|go to|ask|give|deliver|bring|show|return to)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TrackerText:
    """The tracker as read top to bottom, ping and HUD words removed."""

    title: str
    steps: tuple[str, ...]
    lines: tuple[str, ...]

    @property
    def objective(self) -> str:
        return objective_from_lines(list(self.lines))


def clean_tracker_line(text: str) -> str:
    """Drop ping and HUD words. Leave the title or the step."""
    if not text:
        return ""
    cleaned = _PING_RE.sub(" ", text)
    cleaned = _HUD_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -|·")
    if re.fullmatch(r"[A-Za-z]", cleaned):
        return ""
    return cleaned


def is_step_line(text: str) -> bool:
    return bool(_STEP_RE.search(text or ""))


def objective_from_lines(lines: list[str]) -> str:
    """Prefer a step line (Talk to / Find / Give / Visit). Otherwise the line under the title."""
    cleaned = [clean_tracker_line(line) for line in lines]
    cleaned = [line for line in cleaned if line]
    for line in cleaned:
        if _STEP_RE.search(line):
            return line
    if len(cleaned) >= 2:
        return cleaned[-1]
    return cleaned[0] if cleaned else ""


def tracker_from_lines(lines: list[str]) -> TrackerText:
    """Title is the first line that is not a step; every later line is a step."""
    cleaned = tuple(line for line in (clean_tracker_line(raw) for raw in lines) if line)
    if not cleaned:
        return TrackerText("", (), ())
    first_step = next((index for index, line in enumerate(cleaned) if _STEP_RE.search(line)), None)
    if first_step is None:
        return TrackerText(cleaned[0], cleaned[1:], cleaned)
    title = cleaned[first_step - 1] if first_step > 0 else ""
    return TrackerText(title, cleaned[first_step:], cleaned)


def lines_from_hits(hits) -> list[str]:
    """Join OCR pieces that sit on one row, left to right, then order rows top to bottom."""
    pieces: list[tuple[float, float, float, str]] = []
    for hit in hits:
        text = (getattr(hit, "text", "") or "").strip()
        if not text:
            continue
        box = getattr(hit, "box", None)
        if isinstance(box, (tuple, list)) and len(box) >= 4:
            x, y, _w, h = (float(v) for v in box[:4])
        else:
            x, y, h = 0.0, 0.0, 0.0
        pieces.append((y + h / 2.0, x, max(h, 1.0), text))
    pieces.sort(key=lambda item: (item[0], item[1]))
    rows: list[list[tuple[float, float, float, str]]] = []
    for piece in pieces:
        if rows:
            last = rows[-1]
            center = sum(item[0] for item in last) / len(last)
            height = max(item[2] for item in last)
            if abs(piece[0] - center) <= 0.5 * max(height, piece[2]):
                last.append(piece)
                continue
        rows.append([piece])
    return [" ".join(item[3] for item in sorted(row, key=lambda item: item[1])) for row in rows]


def tracker_from_hits(hits) -> TrackerText:
    return tracker_from_lines(lines_from_hits(hits))


def objective_from_hits(hits) -> str:
    """Sort OCR hits top to bottom and pick the step line."""
    return objective_from_lines(lines_from_hits(hits))
