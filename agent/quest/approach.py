"""Close the last few meters to a neighbor and open the conversation.

Map navigation stops when it first sees ``[F] <name>``, often while still
moving, so the prompt can be gone (or point at a plant) by the time the
character halts. F is pressed only on a prompt that is still there on a
second read and names the target (or cannot be read at all). Otherwise the
character is turned toward the beacon and nudged with short key taps, and the
prompt is read again after each move. A talk counts only once the dialogue
box or its choices are on screen.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
import re
import time as wall_time

from log_i18n import say


_LETTER_RE = re.compile(r"[A-Za-z\u3040-\u30ff\u3400-\u9fff]")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
_FUZZY_MIN = 0.8

# Screen pixels per mouse pixel of yaw (see quest.follow.MarkerTrack).
_SCREEN_PX_PER_MOUSE_PX = 2.5
_AHEAD_PX = 60
_MAX_TURN_PX = 360

MAX_MOVES = 8
MAX_PRESSES = 3
POLL_S = 0.2
# After F the camera swings into the conversation; the main HUD going away means
# it is on its way (timings from upstream MaaPetit PR #33, maapetit.npc_chat).
DIALOGUE_WAIT_S = 3.2
DIALOGUE_TRANSITION_WAIT_S = 6.5
SETTLE_S = 0.3


@dataclass(frozen=True)
class ApproachMove:
    camera_dx: int
    key: str  # "forward" | "back" | "left" | "right"
    hold_s: float
    note: str


# Without a bearing, look and step around the arrival spot: the neighbor is
# usually within a step or two, often just off to one side.
SEARCH_MOVES = (
    ApproachMove(0, "forward", 0.18, "step forward"),
    ApproachMove(-360, "forward", 0.15, "turn left 45 degrees and step"),
    ApproachMove(720, "forward", 0.15, "turn right 90 degrees and step"),
    ApproachMove(-360, "back", 0.30, "face ahead and back up"),
    ApproachMove(0, "left", 0.35, "strafe left"),
    ApproachMove(0, "right", 0.70, "strafe right"),
    ApproachMove(-720, "forward", 0.20, "turn left 90 degrees and step"),
    ApproachMove(1440, "forward", 0.20, "turn around and step"),
)


@dataclass(frozen=True)
class TalkAttempt:
    status: str  # "talking" | "choice" | "wrong_dialogue" | "no_prompt" | "no_dialogue" | "stopped"
    moves: int = 0
    presses: int = 0
    prompt: str = ""
    speaker: str = ""

    @property
    def talked(self) -> bool:
        return self.status in {"talking", "choice"}


def _no_speaker(_frame) -> tuple[str, str]:
    return ("unknown", "")


def _no_hud(_frame) -> bool:
    return False


@dataclass
class ApproachIO:
    """What the approach loop can see and do; the action wires these to the game."""

    read_prompt: Callable[[object], str | None]  # None: no [F] key cap. "": key cap, unreadable text.
    dialogue_kind: Callable[[object], str]  # "" when no dialogue is open
    bearing: Callable[[object], int | None]  # target's screen x minus the center, if known
    turn: Callable[[int], None]
    tap: Callable[[str, float], None]
    press_interact: Callable[[], None]
    # ("match" | "other" | "unknown", name read) for the open dialogue's speaker plate.
    speaker: Callable[[object], tuple[str, str]] = _no_speaker
    main_hud: Callable[[object], bool] = _no_hud


def _fold(text: str) -> str:
    return " ".join((text or "").casefold().split())


def prompt_names_target(text: str | None, target: str) -> str:
    """``target``, ``other``, or ``unreadable`` for the text beside the ``[F]`` key cap."""
    if text is None or len(_LETTER_RE.findall(text)) < 2:
        return "unreadable"
    if not target:
        return "target"
    if _CJK_RE.search(target):
        keys = [target]
        if len(target) >= 3:
            keys += [target[:2], target[-2:]]
        return "target" if any(key in text for key in keys) else "other"
    name = _fold(target)
    folded = _fold(text)
    if re.search(rf"(?<![a-z]){re.escape(name)}(?![a-z])", folded):
        return "target"
    compact_name = name.replace(" ", "")
    if len(compact_name) >= 4 and compact_name in folded.replace(" ", ""):
        return "target"
    if len(name) >= 4:
        for word in _WORD_RE.findall(folded):
            if abs(len(word) - len(name)) <= 1 and SequenceMatcher(None, word, name).ratio() >= _FUZZY_MIN:
                return "target"
    return "other"


def approach_move(search_index: int, bearing_px: int | None) -> ApproachMove:
    """Next nudge: toward a known bearing, else the next step of the search pattern."""
    if bearing_px is not None:
        if abs(bearing_px) <= _AHEAD_PX:
            return ApproachMove(0, "forward", 0.20, "target ahead; step toward it")
        dx = int(bearing_px / _SCREEN_PX_PER_MOUSE_PX)
        dx = max(-_MAX_TURN_PX, min(_MAX_TURN_PX, dx))
        if abs(dx) < 40:
            dx = 40 if dx >= 0 else -40
        return ApproachMove(dx, "forward", 0.12, "turn toward the target and step")
    return SEARCH_MOVES[search_index % len(SEARCH_MOVES)]


def _talk_prompt(io: ApproachIO, frame, target: str) -> tuple[bool, str, str]:
    """(present, match, text) for the ``[F]`` prompt on this frame."""
    text = io.read_prompt(frame)
    if text is None:
        return False, "", ""
    return True, prompt_names_target(text, target), text


def _wait_for_dialogue(runtime, io: ApproachIO, deadline: float, *, hud_before: bool) -> tuple[str, object]:
    """Poll for the dialogue after F. Waits longer once the main HUD has gone (camera transition)."""
    polls = int(DIALOGUE_WAIT_S / POLL_S)
    poll = 0
    while poll <= polls and not runtime.stopped:
        frame = runtime.capture()
        if frame is not None:
            kind = io.dialogue_kind(frame)
            if kind:
                return kind, frame
            if hud_before and not io.main_hud(frame):
                polls = int(DIALOGUE_TRANSITION_WAIT_S / POLL_S)
        if wall_time.monotonic() >= deadline:
            break
        runtime.sleep(POLL_S)
        poll += 1
    return "", None


def _opened(io: ApproachIO, kind: str, frame, moves: int, presses: int, prompt: str) -> TalkAttempt:
    status, speaker = io.speaker(frame) if frame is not None else ("unknown", "")
    if status == "other":
        return TalkAttempt("wrong_dialogue", moves, presses, prompt, speaker)
    return TalkAttempt("choice" if kind == "choice" else "talking", moves, presses, prompt, speaker)


def approach_and_talk(
    runtime,
    target: str,
    io: ApproachIO,
    *,
    deadline: float,
    max_moves: int = MAX_MOVES,
    max_presses: int = MAX_PRESSES,
) -> TalkAttempt:
    """Face the target and press F until its dialogue opens, within the move and press caps."""
    label = target or "the quest target"
    moves = 0
    presses = 0
    search_index = 0
    last_prompt = ""
    while not runtime.stopped and wall_time.monotonic() < deadline:
        frame = runtime.capture()
        if frame is None:
            runtime.sleep(0.2)
            continue
        kind = io.dialogue_kind(frame)
        if kind:
            return _opened(io, kind, frame, moves, presses, last_prompt)
        present, match, text = _talk_prompt(io, frame, target)
        if present:
            last_prompt = text
        if present and match in {"target", "unreadable"} and presses < max_presses:
            runtime.sleep(0.15)
            again = runtime.capture()
            still, match_again, text_again = _talk_prompt(io, again, target) if again is not None else (False, "", "")
            if still and match_again in {"target", "unreadable"}:
                hud_before = io.main_hud(again)
                io.press_interact()
                presses += 1
                kind, shown = _wait_for_dialogue(runtime, io, deadline, hud_before=hud_before)
                if kind:
                    return _opened(io, kind, shown, moves, presses, text_again)
                say(
                    runtime,
                    f"按了交互键，但「{label}」的对话没有打开（提示「{text_again}」）；调整位置后重试。",
                    f"Pressed interact at the \"{text_again}\" prompt but no dialogue with {label} opened; adjusting.",
                )
        if moves >= max_moves:
            break
        bearing = io.bearing(frame)
        move = approach_move(search_index, bearing)
        if bearing is None:
            search_index += 1
        moves += 1
        if present and match == "other":
            why_zh = f"交互提示是「{text}」，不是「{label}」"
            why_en = f"the interact prompt is \"{text}\", not {label}"
        elif present and presses >= max_presses:
            why_zh, why_en = "交互键已按到上限", "interact presses are used up"
        elif present:
            why_zh, why_en = "提示一闪就没了", "the prompt did not hold for a second read"
        else:
            why_zh, why_en = "没有交互提示", "no interact prompt"
        say(
            runtime,
            f"已到达但{why_zh}；调整位置（第 {moves}/{max_moves} 次：{move.note}）。",
            f"Arrived but {why_en}; adjusting (move {moves}/{max_moves}: {move.note}).",
        )
        if move.camera_dx:
            io.turn(move.camera_dx)
            runtime.sleep(0.1)
        io.tap(move.key, move.hold_s)
        runtime.sleep(SETTLE_S)
    if runtime.stopped:
        return TalkAttempt("stopped", moves, presses, last_prompt)
    return TalkAttempt("no_dialogue" if presses else "no_prompt", moves, presses, last_prompt)
