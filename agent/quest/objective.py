"""Pick the quest step line out of the top-left tracker OCR.

The tracker draws a ping (``134ms``), then the quest title, then the step
under a yellow dot (``Talk to Mobai to start the dinner party``). The step
is what Auto Quest should read.

While map navigation is tracking someone, the game also draws a banner in
the same area (正在寻找 / ``Searching for Mobai``). That banner is not a quest
step; it is kept apart in ``TrackerText.tracking``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import re

import game_text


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


# The yellow step dot and the tracking icon are read as a stray "O", "o", "0" or bullet.
_ICON_PREFIX_RE = re.compile(r"^(?:[Oo0•·◎●○]\s+)+")
_TRAILING_LETTER_RE = re.compile(r"(?:\s+[A-Za-z•·◎●○])+$")
# "for-Mobai": OCR reads the gap before a capitalized name as a hyphen.
_LOWER_HYPHEN_UPPER_RE = re.compile(r"(?<![A-Za-z])([a-z]+)\s*-\s*(?=[A-Z])")
_KEY_DROP_RE = re.compile(r"[^\w\u3040-\u30ff\u3400-\u9fff]+")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_COMPLETE_RE = re.compile(r"task\s*complete|任务完成|任務完成", re.IGNORECASE)
# OCR drops the space between words: "Searching forMobai", "Talk toNoelle".
_GLUED_WORD_RE = re.compile(r"(?<=[a-z])(?=[A-Z][a-z])")


@lru_cache(maxsize=1)
def _tracking_re() -> re.Pattern[str]:
    phrases = sorted(set(game_text.variants("正在寻找")) | {"Searching for"}, key=len, reverse=True)
    words = "|".join(r"\s*".join(re.escape(part) for part in phrase.split()) for phrase in phrases)
    return re.compile(rf"^\s*(?:{words})(?:[\s\-:：]+|(?=[^\x00-\x7f]))(?P<name>.+)$", re.IGNORECASE)


@dataclass(frozen=True)
class TrackerText:
    """The tracker as read top to bottom, ping and HUD words removed."""

    title: str
    steps: tuple[str, ...]
    lines: tuple[str, ...]
    tracking: str = field(default="")

    @property
    def objective(self) -> str:
        return objective_from_lines(list(self.lines))


def tracking_target(text: str) -> str:
    """The name in a map-tracking banner (``Searching for Mobai`` -> ``Mobai``), else ``""``."""
    match = _tracking_re().match(clean_tracker_line(text) if text else "")
    return match.group("name").strip(" -:：") if match else ""


def split_glued_words(text: str) -> str:
    """Put back a space OCR dropped before a capitalized word (``forMobai`` -> ``for Mobai``)."""
    return _GLUED_WORD_RE.sub(" ", text) if text else ""


def clean_tracker_line(text: str) -> str:
    """Drop ping and HUD words and OCR icon noise. Leave the title or the step."""
    if not text:
        return ""
    cleaned = _PING_RE.sub(" ", text)
    cleaned = _HUD_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -|·")
    cleaned = _LOWER_HYPHEN_UPPER_RE.sub(r"\1 ", cleaned)
    cleaned = split_glued_words(cleaned)
    cleaned = _ICON_PREFIX_RE.sub("", cleaned)
    if len(cleaned.split()) > 2:
        cleaned = _TRAILING_LETTER_RE.sub("", cleaned)
    cleaned = cleaned.strip(" -|·")
    if re.fullmatch(r"[A-Za-z]", cleaned):
        return ""
    return cleaned


def objective_key(text: str) -> str:
    """Compare objectives across OCR reads: case, punctuation, hyphens and icon noise ignored."""
    cleaned = clean_tracker_line(text)
    return " ".join(_KEY_DROP_RE.sub(" ", cleaned.replace("_", " ")).casefold().split())


def plausible_objective(text: str) -> bool:
    """Enough text to act on: three Latin letters or two CJK characters, and not the completion banner.

    Between dialogue lines the tracker is hidden and OCR returns scraps such as
    ``1`` or ``中``; while a step completes, ``Task complete!`` and two
    crossfading lines are on screen.
    """
    cleaned = clean_tracker_line(text)
    if not cleaned or _COMPLETE_RE.search(cleaned):
        return False
    return len(_LATIN_LETTER_RE.findall(cleaned)) >= 3 or len(_CJK_CHAR_RE.findall(cleaned)) >= 2


def is_step_line(text: str) -> bool:
    return bool(_STEP_RE.search(text or ""))


def objective_from_lines(lines: list[str]) -> str:
    """Prefer a step line (Talk to / Find / Give / Visit). Otherwise the line under the title.

    A tracking banner is never the objective.
    """
    cleaned = [clean_tracker_line(line) for line in lines]
    cleaned = [line for line in cleaned if line and not tracking_target(line)]
    for line in cleaned:
        if _STEP_RE.search(line):
            return line
    if len(cleaned) >= 2:
        return cleaned[-1]
    return cleaned[0] if cleaned else ""


def tracker_from_lines(lines: list[str]) -> TrackerText:
    """Title is the first line that is not a step; every later line is a step.

    A tracking banner goes to ``tracking`` and is left out of the other fields.
    """
    tracking = ""
    kept: list[str] = []
    for raw in lines:
        line = clean_tracker_line(raw)
        if not line:
            continue
        name = tracking_target(line)
        if name:
            tracking = tracking or name
            continue
        kept.append(line)
    cleaned = tuple(kept)
    if not cleaned:
        return TrackerText("", (), (), tracking)
    first_step = next((index for index, line in enumerate(cleaned) if _STEP_RE.search(line)), None)
    if first_step is None:
        return TrackerText(cleaned[0], cleaned[1:], cleaned, tracking)
    title = cleaned[first_step - 1] if first_step > 0 else ""
    return TrackerText(title, cleaned[first_step:], cleaned, tracking)


def lines_from_hits(hits) -> list[str]:
    """Join OCR pieces that sit on one row, left to right, then order rows top to bottom.

    Two boxes over the same stretch of a row (a re-read of the same words) keep
    only the better-scored one, so the text is not doubled.
    """
    pieces: list[tuple[float, float, float, str, float, float]] = []
    for hit in hits:
        text = (getattr(hit, "text", "") or "").strip()
        if not text:
            continue
        box = getattr(hit, "box", None)
        if isinstance(box, (tuple, list)) and len(box) >= 4:
            x, y, w, h = (float(v) for v in box[:4])
        else:
            x, y, w, h = 0.0, 0.0, 0.0, 0.0
        score = float(getattr(hit, "score", 0.0) or 0.0)
        pieces.append((y + h / 2.0, x, max(h, 1.0), text, w, score))
    pieces.sort(key=lambda item: (item[0], item[1]))
    rows: list[list[tuple[float, float, float, str, float, float]]] = []
    for piece in pieces:
        if rows:
            last = rows[-1]
            center = sum(item[0] for item in last) / len(last)
            height = max(item[2] for item in last)
            if abs(piece[0] - center) <= 0.5 * max(height, piece[2]):
                last.append(piece)
                continue
        rows.append([piece])
    return [" ".join(item[3] for item in _drop_overlaps(row)) for row in rows]


def _drop_overlaps(row):
    kept: list = []
    for piece in sorted(row, key=lambda item: item[1]):
        if kept:
            prev = kept[-1]
            overlap = min(prev[1] + prev[4], piece[1] + piece[4]) - max(prev[1], piece[1])
            narrower = min(prev[4], piece[4])
            if narrower > 0 and overlap > 0.5 * narrower:
                if (piece[5], len(piece[3])) > (prev[5], len(prev[3])):
                    kept[-1] = piece
                continue
        kept.append(piece)
    return kept


def tracker_from_hits(hits) -> TrackerText:
    return tracker_from_lines(lines_from_hits(hits))


def objective_from_hits(hits) -> str:
    """Sort OCR hits top to bottom and pick the step line."""
    return objective_from_lines(lines_from_hits(hits))
