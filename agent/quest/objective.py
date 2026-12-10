"""Pick the quest step line out of the top-left tracker OCR.

The tracker draws a ping (``134ms``), then the quest title, then the step
under a yellow dot (``Talk to Mobai to start the dinner party``). The step
is what Auto Quest should read.
"""
from __future__ import annotations

import re


_PING_RE = re.compile(r"\d+\s*ms", re.IGNORECASE)
_HUD_RE = re.compile(
    r"\b(?:esc|home|tab|alt|show\s+cursor|starcove|backpack|uid)\b",
    re.IGNORECASE,
)
_STEP_RE = re.compile(
    r"\b(?:talk to|speak to|speak with|find|visit|meet|go to|ask|give|deliver|bring|show|return to)\b",
    re.IGNORECASE,
)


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


def objective_from_hits(hits) -> str:
    """Sort OCR hits top to bottom and pick the step line."""
    rows: list[tuple[int, str]] = []
    for hit in hits:
        text = getattr(hit, "text", "") or ""
        box = getattr(hit, "box", None)
        top = int(box[1]) if isinstance(box, (tuple, list)) and len(box) >= 2 else 0
        rows.append((top, text))
    rows.sort(key=lambda item: item[0])
    return objective_from_lines([text for _top, text in rows])
