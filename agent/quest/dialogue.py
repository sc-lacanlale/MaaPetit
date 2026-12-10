"""Auto Quest: read a conversation through, advancing text and picking choices.

Auto Quest never stops on a dialogue. Plain lines are advanced with the skip
key; choice menus are answered automatically. A menu only counts as a choice
after several reads in a row, so the ``[F] <name>`` interact pill that lingers
for a frame while the bubble opens is not mistaken for one.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import time as wall_time
from typing import Any

from log_i18n import say

Box = tuple[int, int, int, int]

POLL_S = 0.15
CONFIRM_READS = 3
CONFIRM_S = 0.45
QUIET_S = 1.2
ADVANCE_GAP_S = 0.35
PICK_SETTLE_S = 0.5
# Picks on the same menu before moving to the next option.
PICKS_PER_OPTION = 2
_ADVANCING = frozenset({"teardrop", "typing", "bubble"})


@dataclass
class DialogueIO:
    """What :func:`read_through` needs from the game. Frames are 1280x720 BGR."""

    kind: Callable[[Any], str]
    choices: Callable[[Any], tuple[Box, ...]]
    interact_prompt: Callable[[Any], bool]
    choice_texts: Callable[[Any, tuple[Box, ...]], tuple[str, ...]]
    advance: Callable[[], None]
    pick: Callable[[Box], None]
    is_menu_item: Callable[[str], bool] = lambda _text: False


@dataclass(frozen=True)
class DialogueResult:
    status: str  # "closed" | "stopped" | "timeout"
    advances: int
    picks: int


def choice_order(texts: tuple[str, ...], count: int, is_menu_item: Callable[[str], bool]) -> list[int]:
    """Story answers first, in screen order; neighbor and shop menu items (Chat, Gift, Shop…) last."""
    padded = list(texts) + [""] * max(0, count - len(texts))
    story = [i for i in range(count) if not is_menu_item(padded[i])]
    menu = [i for i in range(count) if is_menu_item(padded[i])]
    return story + menu


def _menu_key(texts: tuple[str, ...], boxes: tuple[Box, ...]) -> tuple:
    readable = tuple(" ".join(text.split()).casefold() for text in texts)
    if any(readable):
        return readable
    return tuple((x // 8, y // 8) for x, y, _w, _h in boxes)


def read_through(runtime, io: DialogueIO, *, deadline: float, label: str = "") -> DialogueResult:
    """Advance and answer the open conversation until it has been gone for ``QUIET_S``."""
    advances = picks = 0
    streak = 0
    first_seen: float | None = None
    quiet_since: float | None = None
    last_advance = float("-inf")
    last_menu: tuple | None = None
    menu_tries = 0
    while not runtime.stopped and wall_time.monotonic() < deadline:
        frame = runtime.capture()
        if frame is None:
            runtime.sleep(POLL_S)
            continue
        now = wall_time.monotonic()
        kind = io.kind(frame)
        if kind == "choice":
            quiet_since = None
            if io.interact_prompt(frame):
                streak, first_seen = 0, None
                runtime.sleep(POLL_S)
                continue
            streak += 1
            first_seen = now if first_seen is None else first_seen
            if streak < CONFIRM_READS or now - first_seen < CONFIRM_S:
                runtime.sleep(POLL_S)
                continue
            boxes = io.choices(frame)
            streak, first_seen = 0, None
            if not boxes:
                continue
            texts = io.choice_texts(frame, boxes)
            menu = _menu_key(texts, boxes)
            if menu == last_menu:
                menu_tries += 1
            else:
                last_menu, menu_tries = menu, 0
            order = choice_order(texts, len(boxes), io.is_menu_item)
            slot = (menu_tries // PICKS_PER_OPTION) % len(order)
            index = order[slot]
            text = texts[index] if index < len(texts) else ""
            if menu_tries and menu_tries % PICKS_PER_OPTION == 0:
                say(
                    runtime,
                    f"同一组对话选项在选择 {menu_tries} 次后仍然出现，改选第 {index + 1} 项「{text}」。",
                    f"The same dialogue choices are still showing after {menu_tries} pick(s); "
                    f"trying option {index + 1} \"{text}\".",
                )
            else:
                say(
                    runtime,
                    f"对话选项：选择第 {index + 1}/{len(boxes)} 项「{text}」。",
                    f"Dialogue choice: picking option {index + 1}/{len(boxes)} \"{text}\".",
                )
            io.pick(boxes[index])
            picks += 1
            runtime.sleep(PICK_SETTLE_S)
            continue
        streak, first_seen = 0, None
        if kind in _ADVANCING:
            quiet_since = None
            if now - last_advance >= ADVANCE_GAP_S:
                io.advance()
                advances += 1
                last_advance = now
        elif kind == "waiting":
            quiet_since = None
        elif quiet_since is None:
            quiet_since = now
        elif now - quiet_since >= QUIET_S:
            if label:
                say(
                    runtime,
                    f"和「{label}」的对话结束（推进 {advances} 次，选择 {picks} 次）。",
                    f"Conversation with {label} finished ({advances} line(s) advanced, {picks} choice(s) picked).",
                )
            return DialogueResult("closed", advances, picks)
        runtime.sleep(POLL_S)
    return DialogueResult("stopped" if runtime.stopped else "timeout", advances, picks)
