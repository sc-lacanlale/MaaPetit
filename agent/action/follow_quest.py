"""Experimental task: walk toward the yellow quest marker and talk.

Adapted from BetterGI by babalae, GPL-3.0, for the control loop only
(https://github.com/babalae/better-genshin-impact/blob/main/BetterGenshinImpact/GameTask/AutoSkip/AutoTrackTask.cs).
The marker itself is Petit Planet's yellow ring, found by color. Dialogue
advance reuses MaaPetit's own detector and the F interact/skip binding;
Genshin's skip-button clicker is not ported.
"""
from __future__ import annotations

import re
import time as wall_time

from maa.custom_action import CustomAction

from client_config import parse_custom_param
from daily.exploration import DEFAULT_DIALOGUE_CHOICE_BLACKLIST, DialogueDetector, match_dialogue_choice_blacklist
from daily.runtime import RESOURCE, Runtime
from game_keys import GameKeys
from log_i18n import say
from mouse_guard import task_movement
from navigation.beacon_nav import (
    BEACON_BEHIND_Y,
    VK_LSHIFT,
    BeaconNavigator,
    _is_dialogue_open,
    auto_sprint_enabled,
    follow_active_quest_beacon,
    navigate_to_named_neighbor,
    sprint_button_state,
)
from navigation.controller import relative_camera
from quest.approach import ApproachIO, TalkAttempt, approach_and_talk, prompt_names_target
from quest.dialogue import DialogueIO, read_through
from quest.follow import SEARCH_STEPS, MarkerTrack, ObjectiveLedger, PromptWatch, StuckWatch, decide_follow, sweep_index
from quest.npc_names import (
    format_candidates,
    match_neighbor,
    match_neighbor_lines,
    name_source,
    neighbor_names,
    rank_neighbors,
)
from quest.objective import TRACKER_ROI, TrackerText, objective_key, plausible_objective, tracker_from_hits
from quest.sprint import RingSprint
from quest.marker_vision import (
    analyze_quest_marker,
    format_marker_log,
    parse_distance_meters,
    save_quest_debug,
)
from registration import agent_action
from task_control import TaskStopped


_INTERACT_ROI = (830, 340, 50, 180)
# The prompt pill holds the target's name to the right of the [F] key cap.
_PROMPT_TEXT_DX = 32
_PROMPT_TEXT_W = 250
_PROMPT_TEXT_H = 48
_LETTERS_RE = re.compile(r"[A-Za-z\u3040-\u30ff\u4e00-\u9fff]{2,}")
# Dark [F] capsule column and the dialogue name plate (upstream PR #33, 1280x720).
_PILL_X_RANGE = (840, 930)
_PILL_Y_RANGE = (330, 530)
_SPEAKER_ROI = (330, 488, 250, 52)
# World view for a neighbor's name label: below the tracker, above the hotbar.
_WORLD_ROI = (0, 90, 1280, 520)
_SCREEN_CENTER_X = 640
_BEHIND_BEARING_PX = 900
# Seconds for the tracker to show the next step after a conversation ends.
_TRACKER_SETTLE_S = 1.2
# A new objective is acted on only when the next read agrees (the tracker crossfades on change).
_REREAD_S = 0.35
_HUD_WAIT_S = 0.4
# Neighbor this close (beacon label), or talked to this recently, is approached without the map.
_NEAR_APPROACH_M = 3.0
_RECENT_TALK_S = 60.0
_MAX_DIRECT_APPROACHES = 2
# Map navigation counts a beacon label this close as arrival.
_NEAR_ARRIVAL_M = 2.0
_NAV_TIMEOUT_S = 70.0
# A talk that has started may finish past the task deadline.
_TALK_GRACE_S = 25.0


def _release(runtime: Runtime, code: int, held: bool) -> None:
    if held:
        runtime.controller.post_key_up(code).wait()


def _tap_sprint(runtime: Runtime) -> None:
    runtime.controller.post_key_down(VK_LSHIFT).wait()
    try:
        wall_time.sleep(0.04)
    finally:
        runtime.controller.post_key_up(VK_LSHIFT).wait()


def _read_tracker(runtime: Runtime, frame) -> TrackerText:
    return tracker_from_hits(runtime.ocr(roi=TRACKER_ROI, frame=frame))


def _ocr_text(runtime: Runtime, roi, frame) -> str:
    hits = runtime.ocr(roi=roi, frame=frame)
    return " ".join((hit.text or "").strip() for hit in hits if (hit.text or "").strip())


def _dark_prompt_pill_text(runtime: Runtime, dialogue: DialogueDetector | None, frame) -> str | None:
    """OCR the dark ``[F] <name>`` capsule when the key-cap template misses (shade, custom key).

    From upstream MaaPetit PR #33 (``_match_nearby_interact``): only outside a
    dialogue, only in the interact column, only capsule-sized boxes.
    """
    if dialogue is None or not hasattr(dialogue, "_find_choice_pills"):
        return None
    if dialogue._has_cream_bubble_body(frame):
        return None
    for raw in dialogue._find_choice_pills(frame):
        px, py, pw, ph = (int(v) for v in raw[:4])
        if not (_PILL_X_RANGE[0] <= px <= _PILL_X_RANGE[1] and _PILL_Y_RANGE[0] <= py <= _PILL_Y_RANGE[1]):
            continue
        if pw < 85 or not 28 <= ph <= 72:
            continue
        roi = (max(0, px - 6), max(0, py - 4), pw + 12, ph + 8)
        text = _ocr_text(runtime, roi, frame)
        if text:
            return text
    return None


def read_interact_prompt(runtime: Runtime, frame, dialogue: DialogueDetector | None = None) -> str | None:
    """Text beside the ``[F]`` key cap; ``None`` when there is no prompt, ``""`` when OCR read nothing."""
    icon = RESOURCE / "image" / "exploration" / "interact_f.png"
    box = None
    if icon.is_file():
        box = runtime.find_template("exploration/interact_f.png", roi=_INTERACT_ROI, threshold=0.84, frame=frame)
    if box is None:
        return _dark_prompt_pill_text(runtime, dialogue, frame)
    x, y, w, h = box
    top = max(0, y + h // 2 - _PROMPT_TEXT_H // 2)
    return _ocr_text(runtime, (x + _PROMPT_TEXT_DX, top, _PROMPT_TEXT_W, _PROMPT_TEXT_H), frame)


def interact_prompt_visible(runtime: Runtime, frame, dialogue: DialogueDetector | None = None) -> bool:
    """``[F]`` key cap plus a readable name beside it. The key cap alone is not enough."""
    text = read_interact_prompt(runtime, frame, dialogue)
    return bool(text and _LETTERS_RE.search(text))


def dialogue_speaker(runtime: Runtime, frame, target: str) -> tuple[str, str]:
    """``match``, ``other`` or ``unknown`` for the speaker plate of an open dialogue.

    ``other`` only when the plate clearly names a different neighbor, as in
    upstream PR #33; an empty or unreadable plate is ``unknown``.
    """
    if not target:
        return ("unknown", "")
    text = _ocr_text(runtime, _SPEAKER_ROI, frame)
    if not text:
        return ("unknown", "")
    if prompt_names_target(text, target) == "target":
        return ("match", text)
    other = match_neighbor(text, navigable_only=False)
    if other is not None and prompt_names_target(other.name, target) != "target":
        return ("other", other.name)
    return ("unknown", text)


def _dialogue_kind(dialogue: DialogueDetector, frame) -> str:
    if frame is None:
        return ""
    if dialogue.ready:
        hit = dialogue.detect(frame, include_waiting=True)
        return hit.kind if hit is not None else ""
    return "bubble" if _is_dialogue_open(frame) else ""


def _in_prompt_pill(x: float, y: float) -> bool:
    px, py, _pw, ph = _INTERACT_ROI
    return x >= px and py - _PROMPT_TEXT_H <= y <= py + ph + _PROMPT_TEXT_H


def _target_bearing(runtime: Runtime, nav: BeaconNavigator, frame, target: str) -> int | None:
    """Screen x offset of the cyan beacon, else of the target's name label, else ``None``."""
    beacon = nav.detect_beacon(frame)
    if beacon is not None:
        bx, by, _score = beacon
        if by > BEACON_BEHIND_Y:
            return _BEHIND_BEARING_PX if bx >= _SCREEN_CENTER_X else -_BEHIND_BEARING_PX
        return int(bx - _SCREEN_CENTER_X)
    if not target:
        return None
    for hit in runtime.ocr(roi=_WORLD_ROI, frame=frame):
        box = getattr(hit, "box", None)
        if not box or len(box) < 4 or prompt_names_target(hit.text, target) != "target":
            continue
        cx = box[0] + box[2] / 2.0
        cy = box[1] + box[3] / 2.0
        if _in_prompt_pill(cx, cy):
            continue
        return int(cx - _SCREEN_CENTER_X)
    return None


def _main_hud(runtime: Runtime, frame) -> bool:
    """False only when the HUD check runs and misses (cutscene, menu). No check counts as visible."""
    ui = getattr(runtime, "ui", None)
    if ui is None or not hasattr(ui, "is_main_hud"):
        return True
    return bool(ui.is_main_hud(frame=frame))


def _nearby(
    runtime: Runtime, nav: BeaconNavigator, frame, dialogue: DialogueDetector, name: str,
) -> tuple[str, str]:
    """Why ``name`` can be approached without the map: (``prompt``, text), (``beacon``, meters) or ("", "")."""
    prompt = read_interact_prompt(runtime, frame, dialogue)
    if prompt and prompt_names_target(prompt, name) == "target":
        return ("prompt", prompt)
    meters = nav.beacon_meters(frame)
    if meters is not None and meters <= _NEAR_APPROACH_M:
        return ("beacon", f"{meters:g}")
    return ("", "")


def _approach_io(runtime: Runtime, dialogue: DialogueDetector, keys: GameKeys, interact_code: int, target: str) -> ApproachIO:
    nav = BeaconNavigator(runtime)
    codes = {name: keys.get(action) for name, action in (
        ("forward", "forward"), ("back", "backward"), ("left", "left"), ("right", "right"),
    )}

    def tap(key: str, seconds: float) -> None:
        binding = codes[key]
        if binding.kind != "key":
            return
        runtime.controller.post_key_down(binding.code).wait()
        try:
            runtime.sleep(seconds)
        finally:
            runtime.controller.post_key_up(binding.code).wait()

    def main_hud(frame) -> bool:
        ui = getattr(runtime, "ui", None)
        return bool(ui is not None and hasattr(ui, "is_main_hud") and ui.is_main_hud(frame=frame))

    return ApproachIO(
        read_prompt=lambda frame: read_interact_prompt(runtime, frame, dialogue),
        dialogue_kind=lambda frame: _dialogue_kind(dialogue, frame),
        bearing=lambda frame: _target_bearing(runtime, nav, frame, target),
        turn=lambda dx: relative_camera(runtime.controller, int(dx), 0),
        tap=tap,
        press_interact=lambda: runtime.controller.post_click_key(interact_code).wait(),
        speaker=lambda frame: dialogue_speaker(runtime, frame, target),
        main_hud=main_hud,
    )


def _is_menu_item(text: str) -> bool:
    return bool(text) and match_dialogue_choice_blacklist((text,), DEFAULT_DIALOGUE_CHOICE_BLACKLIST) is not None


def _dialogue_io(runtime: Runtime, dialogue: DialogueDetector, keys: GameKeys) -> DialogueIO:
    """Auto Quest always advances with the skip key and always answers choices, whatever the assist settings."""
    last_hit = {"hit": None}
    skip = keys.get("skip")

    def kind(frame) -> str:
        if frame is None:
            return ""
        if dialogue.ready:
            hit = dialogue.detect(frame, include_waiting=True)
            last_hit["hit"] = hit
            return hit.kind if hit is not None else ""
        last_hit["hit"] = None
        return "bubble" if _is_dialogue_open(frame) else ""

    def choices(_frame) -> tuple:
        hit = last_hit["hit"]
        if hit is None or hit.kind != "choice":
            return ()
        boxes = tuple(hit.choice_boxes or ((hit.box,) if hit.box is not None else ()))
        return tuple(tuple(int(v) for v in box[:4]) for box in boxes)

    def interact_prompt(frame) -> bool:
        if not (RESOURCE / "image" / "exploration" / "interact_f.png").is_file():
            return False
        box = runtime.find_template("exploration/interact_f.png", roi=_INTERACT_ROI, threshold=0.84, frame=frame)
        return box is not None

    def choice_texts(frame, boxes) -> tuple[str, ...]:
        return tuple(_ocr_text(runtime, box, frame) for box in boxes)

    def advance() -> None:
        if skip.kind == "key":
            runtime.controller.post_click_key(skip.code).wait()
        else:
            runtime.click(640, 620, post_delay=0.0)

    def pick(box) -> None:
        x, y, w, h = box
        runtime.click(x + w // 2, y + h // 2, post_delay=0.0)

    return DialogueIO(
        kind=kind,
        choices=choices,
        interact_prompt=interact_prompt,
        choice_texts=choice_texts,
        advance=advance,
        pick=pick,
        is_menu_item=_is_menu_item,
    )


def _debug_enabled(options: dict) -> bool:
    value = options.get("debug_frames", options.get("debug", False))
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return False


def _log_name_match(runtime: Runtime, tracker: TrackerText, objective: str) -> None:
    """Show which names were compared and how close each came."""
    source = name_source()
    if source == "missing":
        say(
            runtime,
            "没有友邻名单（resource/data/neighbor_names.json 缺失），无法从目标里认出友邻。",
            "No neighbor name table (resource/data/neighbor_names.json is missing), so no neighbor can be matched.",
        )
        return
    pool = len(neighbor_names(navigable_only=True))
    text = " / ".join(tracker.lines) or objective
    candidates = format_candidates(rank_neighbors(objective or text))
    say(
        runtime,
        f"友邻名字匹配：目标「{objective}」，追踪栏「{text}」，候选 {candidates}（名单 {source}，可寻路 {pool} 人）。",
        f"Neighbor match: objective \"{objective}\", tracker \"{text}\", candidates {candidates} (names from {source}, {pool} navigable).",
    )


def _log_failed_talk(runtime: Runtime, label: str, result: TalkAttempt) -> None:
    say(
        runtime,
        f"已到达但没能和「{label}」开始对话（{result.status}，调整 {result.moves} 次，按交互 {result.presses} 次）。",
        f"Arrived but could not start a conversation with {label} ({result.status}; "
        f"{result.moves} move(s), {result.presses} interact press(es)).",
    )


@agent_action("maapetit.follow_quest_marker")
class FollowQuestMarkerAction(CustomAction):
    def run(self, context, argv) -> bool:
        with task_movement():
            return self._follow(context, argv)

    def _follow(self, context, argv) -> bool:
        options = parse_custom_param(getattr(argv, "custom_action_param", None))
        timeout = max(20.0, min(1800.0, float(options.get("timeout", 600))))
        stop_meters = max(0.5, min(8.0, float(options.get("stop_meters", 2.0))))
        max_objectives = max(1, min(12, int(options.get("max_objectives", 6))))
        max_attempts = max(1, min(8, int(options.get("max_attempts_per_objective", 4))))
        debug_frames = _debug_enabled(options)
        runtime = Runtime(context, allow_background=False)
        keys = GameKeys(context)
        forward = keys.get("forward")
        left = keys.get("left")
        right = keys.get("right")
        jump = keys.get("jump")
        interact = keys.get("interact")
        if forward.kind != "key" or interact.kind != "key":
            say(runtime, "自动任务需要键盘上的前进键和交互键。", "Auto Quest needs keyboard binds for move-forward and interact.")
            return False
        dialogue = DialogueDetector()
        sprint = RingSprint(
            auto_sprint_enabled(context),
            running=lambda shot: sprint_button_state(shot, vertical_scale=runtime.capture_vertical_scale),
            toggle=lambda: _tap_sprint(runtime),
        )
        conversation = _dialogue_io(runtime, dialogue, keys)
        stuck = StuckWatch()
        track = MarkerTrack()
        prompt = PromptWatch()
        ledger = ObjectiveLedger(max_attempts=max_attempts)
        holding = False
        sidestep_code = 0
        deadline = wall_time.monotonic() + timeout
        previous_nudge = 0
        last_camera_dx = 0
        search_steps = 0
        stuck_attempts = 0
        objectives = 0
        current_objective = ""
        logged_key = ""
        logged_tracking = ""
        ring_key = None
        found_once = False
        last_frame = None
        last_mask = None
        saved_debug = False
        pending_key = ""
        logged_noise = ""
        waiting_for_hud = False
        last_talk: tuple[str, float] = ("", 0.0)
        direct_tries: dict[str, int] = {}
        nav = BeaconNavigator(runtime)

        def save_debug(reason: str) -> None:
            nonlocal saved_debug
            if not debug_frames or saved_debug or last_frame is None:
                return
            note = save_quest_debug(last_frame, last_mask, reason)
            saved_debug = True
            if note:
                say(runtime, f"已保存任务标记调试图：{note}", f"Saved quest-marker debug frames: {note}")

        def talk(target: str, key: str) -> str:
            """Face ``target``, open the conversation, and read it through. ``talked``, ``failed``, ``wrong`` or ``stopped``."""
            nonlocal objectives, last_talk
            label = target or "the quest target"
            talk_deadline = max(deadline, wall_time.monotonic() + _TALK_GRACE_S)
            if sprint.enabled:
                sprint.leave(runtime.capture(), wall_time.monotonic())
            io = _approach_io(runtime, dialogue, keys, interact.code, target)
            result = approach_and_talk(runtime, target, io, deadline=talk_deadline)
            if result.status == "stopped":
                return "stopped"
            if result.status == "wrong_dialogue":
                say(
                    runtime,
                    f"自动任务停止：打开的是「{result.speaker}」的对话，不是「{label}」。",
                    f"Auto Quest stopped: the dialogue that opened is with {result.speaker}, not {label}.",
                )
                return "wrong"
            if not result.talked:
                _log_failed_talk(runtime, label, result)
                return "failed"
            ledger.get(key).talks += 1
            objectives += 1
            if target:
                last_talk = (target, wall_time.monotonic())
            say(
                runtime,
                f"已和「{label}」对话（对话框已打开；第 {objectives} 个目标）。",
                f"Talked to {label} (dialogue opened; {objectives} objective(s)).",
            )
            if read_through(runtime, conversation, deadline=talk_deadline, label=label).status == "stopped":
                return "stopped"
            runtime.sleep(_TRACKER_SETTLE_S)
            return "talked"

        try:
            say(
                runtime,
                "实验性自动任务已开始：目标里有友邻名字就用地图寻路，否则跟随黄色圆环。",
                "Experimental Auto Quest started. A neighbor named in the objective uses map navigation; otherwise the yellow ring is followed.",
            )
            if sprint.enabled:
                say(
                    runtime,
                    "自动疾跑已开启：地图寻路和远处的黄色圆环会疾跑，靠近目标和对话前改为步行。",
                    "Auto-Sprint is on: map navigation and far yellow rings sprint; walking resumes near the target and before talking.",
                )
            while wall_time.monotonic() < deadline and not runtime.stopped and objectives < max_objectives:
                frame = runtime.capture()
                if frame is None:
                    runtime.sleep(0.3)
                    continue
                if _dialogue_kind(dialogue, frame):
                    _release(runtime, forward.code, holding)
                    holding = False
                    if read_through(runtime, conversation, deadline=deadline, label="").status == "stopped":
                        break
                    runtime.sleep(_TRACKER_SETTLE_S)
                    continue
                tracker = _read_tracker(runtime, frame)
                if tracker.tracking and tracker.tracking != logged_tracking:
                    logged_tracking = tracker.tracking
                    say(
                        runtime,
                        f"追踪栏显示地图追踪「正在寻找 {tracker.tracking}」，这不是任务目标。",
                        f"The tracker shows the map-tracking banner \"Searching for {tracker.tracking}\"; it is not a quest step.",
                    )
                objective = tracker.objective
                if tracker.tracking and not tracker.steps and current_objective:
                    objective = current_objective
                readable = bool(objective) and plausible_objective(objective)
                if not readable and not _main_hud(runtime, frame):
                    _release(runtime, forward.code, holding)
                    holding = False
                    if not waiting_for_hud:
                        waiting_for_hud = True
                        say(runtime, "主界面没有显示（过场或菜单），等待它回来。", "The main HUD is hidden (cutscene or menu); waiting for it.")
                    runtime.sleep(_HUD_WAIT_S)
                    continue
                waiting_for_hud = False
                if objective and not readable:
                    if objective != logged_noise:
                        logged_noise = objective
                        say(
                            runtime,
                            f"追踪栏文字「{objective}」读不出任务目标，重新读取。",
                            f"Tracker text \"{objective}\" is not a readable objective; reading it again.",
                        )
                    runtime.sleep(_REREAD_S)
                    continue
                key = objective_key(objective)
                if key and key != logged_key and key != pending_key:
                    pending_key = key
                    runtime.sleep(_REREAD_S)
                    continue
                if objective:
                    current_objective = objective
                if key and key != logged_key:
                    logged_key = key
                    say(runtime, f"任务目标：{objective}", f"Quest objective: {objective}")
                    _log_name_match(runtime, tracker, objective)
                neighbor = match_neighbor_lines([objective, *tracker.lines]) if objective else None
                if key and key != ring_key:
                    route = ledger.route(key, names_neighbor=neighbor is not None)
                    if route.reason:
                        say(
                            runtime,
                            f"目标没有变化（{route.reason}）；下一步：{route.kind}。",
                            f"Objective unchanged ({route.reason}); next: {route.kind}.",
                        )
                    if route.kind == "give_up":
                        _release(runtime, forward.code, holding)
                        holding = False
                        say(
                            runtime,
                            f"自动任务停止：目标「{objective}」已达重试上限（{route.reason}）。",
                            f"Auto Quest stopped: objective \"{objective}\" hit its retry limit ({route.reason}).",
                        )
                        return False
                    if route.kind == "neighbor":
                        _release(runtime, forward.code, holding)
                        holding = False
                        why, detail = _nearby(runtime, nav, frame, dialogue, neighbor.name)
                        recent_name, recent_at = last_talk
                        if not why and recent_name.casefold() == neighbor.name.casefold() and wall_time.monotonic() - recent_at <= _RECENT_TALK_S:
                            why = "recent"
                        direct_limit = 1 if why == "recent" else _MAX_DIRECT_APPROACHES
                        if why and direct_tries.get(key, 0) < direct_limit:
                            direct_tries[key] = direct_tries.get(key, 0) + 1
                            if why == "prompt":
                                say(
                                    runtime,
                                    f"「{neighbor.name}」就在面前（提示「{detail}」），不开地图。",
                                    f"{neighbor.name} is right here (prompt \"{detail}\"); skipping the map.",
                                )
                            elif why == "beacon":
                                say(
                                    runtime,
                                    f"「{neighbor.name}」的信标显示 {detail} 米，不开地图，直接靠近对话。",
                                    f"{neighbor.name}'s beacon reads {detail} m; skipping the map and approaching.",
                                )
                            else:
                                say(
                                    runtime,
                                    f"刚和「{neighbor.name}」对话过，应该还在附近，不开地图，直接靠近对话。",
                                    f"Just talked to {neighbor.name}, who should still be close; skipping the map and approaching.",
                                )
                            outcome = talk(neighbor.name, key)
                            if outcome == "wrong":
                                return False
                            if outcome == "stopped":
                                break
                            continue
                        ledger.get(key).neighbor_navs += 1
                        say(
                            runtime,
                            f"目标写的是「{neighbor.name}」，走地图寻路（青色信标，和「寻路找指定友邻」同一条路径）。黄色圆环是另一套标记，这里不用它。",
                            f"Objective names {neighbor.name}. Using map navigation (cyan beacon), the same path as Navigate to a custom neighbor. The yellow quest ring is a different marker and is not used for this step.",
                        )
                        remaining = max(15.0, deadline - wall_time.monotonic())
                        status = navigate_to_named_neighbor(
                            runtime, neighbor.name,
                            timeout_s=min(_NAV_TIMEOUT_S, remaining), near_arrival_m=_NEAR_ARRIVAL_M,
                        )
                        if runtime.stopped:
                            break
                        if status != "reached":
                            why, detail = _nearby(runtime, nav, runtime.capture(), dialogue, neighbor.name)
                            if not why:
                                say(
                                    runtime,
                                    f"地图寻路没有到达「{neighbor.name}」（{status}）。",
                                    f"Map navigation did not reach {neighbor.name} ({status}).",
                                )
                                continue
                            zh_why = f"提示「{detail}」" if why == "prompt" else f"信标 {detail} 米"
                            en_why = f"prompt \"{detail}\"" if why == "prompt" else f"beacon {detail} m"
                            say(
                                runtime,
                                f"地图寻路结束（{status}），但「{neighbor.name}」就在附近（{zh_why}），直接靠近对话。",
                                f"Map navigation ended ({status}), but {neighbor.name} is close ({en_why}); approaching.",
                            )
                        outcome = talk(neighbor.name, key)
                        if outcome == "wrong":
                            return False
                        if outcome == "stopped":
                            break
                        continue
                    if route.kind == "quest_pin":
                        _release(runtime, forward.code, holding)
                        holding = False
                        ledger.get(key).quest_pin += 1
                        say(
                            runtime,
                            "打开地图，点黄色任务标记并追踪，再跟随青色信标。",
                            "Opening the map to click the yellow quest pin, track it, and follow the cyan beacon.",
                        )
                        remaining = max(15.0, deadline - wall_time.monotonic())

                        def _arrived(shot) -> bool:
                            return bool(_dialogue_kind(dialogue, shot)) or interact_prompt_visible(runtime, shot, dialogue)

                        status = follow_active_quest_beacon(
                            runtime, timeout_s=min(70.0, remaining), arrival_check_fn=_arrived,
                        )
                        if runtime.stopped:
                            break
                        if status != "reached":
                            say(
                                runtime,
                                f"地图上的任务追踪没有走到（{status}）。",
                                f"The map's quest track did not get there ({status}).",
                            )
                            continue
                        outcome = talk(neighbor.name if neighbor is not None else "", key)
                        if outcome == "wrong":
                            return False
                        if outcome == "stopped":
                            break
                        continue
                    ledger.get(key).ring += 1
                    ring_key = key
                    track.reset()
                    stuck.reset()
                    prompt.reset()
                    search_steps = 0
                    stuck_attempts = 0
                    say(
                        runtime,
                        "跟随黄色任务圆环，找不到就转动视角环顾四周。",
                        "Following the yellow quest ring, looking around when it is out of view.",
                    )
                seen, mask = analyze_quest_marker(frame)
                marker = track.update(seen, camera_dx=last_camera_dx)
                pending = marker is None and track.hits > 0
                last_frame = frame
                last_mask = mask
                if marker is not None:
                    found_once = True
                sweep = sweep_index(search_steps, SEARCH_STEPS)
                if seen is not None and marker is None:
                    say(
                        runtime,
                        f"任务标记候选 ({seen.x}, {seen.y})，得分 {seen.score:.2f}，等下一帧确认。",
                        f"Quest marker candidate at ({seen.x}, {seen.y}), score {seen.score:.2f}; confirming on the next frame.",
                    )
                elif not pending:
                    say(runtime, *format_marker_log(marker, sweep=sweep, sweeps=SEARCH_STEPS))
                distance = None
                if marker is not None:
                    rx, ry, rw, rh = marker.distance_roi
                    rh = min(rh, frame.shape[0] - ry)
                    rw = min(rw, frame.shape[1] - rx)
                    if rw > 8 and rh > 8:
                        hits = runtime.ocr(roi=(rx, ry, rw, rh), frame=frame)
                        for hit in hits:
                            distance = parse_distance_meters(hit.text)
                            if distance is not None:
                                break
                interact_ready = prompt.update(interact_prompt_visible(runtime, frame, dialogue))
                kind = _dialogue_kind(dialogue, frame)
                if kind == "waiting":
                    kind = ""
                now = wall_time.monotonic()
                is_stuck = stuck.stuck(now, distance) if marker is not None and kind == "" else False
                decision = decide_follow(
                    frame_width=frame.shape[1],
                    frame_height=frame.shape[0],
                    marker=marker,
                    distance_m=distance,
                    interact_ready=interact_ready,
                    dialogue_kind=kind,
                    previous_nudge=previous_nudge,
                    search_steps=search_steps,
                    max_search_steps=SEARCH_STEPS,
                    stuck=is_stuck,
                    stuck_attempts=stuck_attempts,
                    max_stuck_attempts=3,
                    stop_meters=stop_meters,
                    pending=pending,
                )
                if marker is not None:
                    previous_nudge = decision.camera_dx or previous_nudge
                    search_steps = 0
                elif decision.camera_dx:
                    search_steps += 1
                last_camera_dx = int(decision.camera_dx)
                if decision.stop:
                    if decision.stop == "no_marker":
                        save_debug("not-found")
                    say(
                        runtime,
                        f"自动任务停止：{decision.note}。",
                        f"Auto Quest stopped: {decision.note}.",
                    )
                    return False
                if decision.camera_dx or decision.camera_dy:
                    relative_camera(runtime.controller, int(decision.camera_dx), int(decision.camera_dy))
                sprint.walking(holding, now)
                if decision.hold_forward and not holding:
                    runtime.controller.post_key_down(forward.code).wait()
                    holding = True
                elif not decision.hold_forward and holding:
                    _release(runtime, forward.code, True)
                    holding = False
                if holding:
                    sprint.update(frame, distance, now)
                if decision.sidestep:
                    sprint.leave(frame, now)
                    _release(runtime, forward.code, holding)
                    holding = False
                    sidestep_code = left.code if decision.sidestep == "left" else right.code
                    runtime.controller.post_key_down(sidestep_code).wait()
                    runtime.sleep(0.35)
                    _release(runtime, sidestep_code, True)
                    sidestep_code = 0
                    if decision.jump and jump.kind == "key":
                        runtime.controller.post_click_key(jump.code).wait()
                    stuck_attempts += 1
                    stuck.reset()
                    track.reset()
                    continue
                if decision.interact and interact.kind == "key":
                    _release(runtime, forward.code, holding)
                    holding = False
                    stuck.reset()
                    prompt.reset()
                    track.reset()
                    outcome = talk("", key)
                    if outcome == "wrong":
                        return False
                    if outcome == "stopped":
                        break
                    continue
                if decision.advance_dialogue:
                    _release(runtime, forward.code, holding)
                    holding = False
                    if read_through(runtime, conversation, deadline=deadline).status == "stopped":
                        break
                    continue
                runtime.sleep(0.12)
            if runtime.stopped:
                raise TaskStopped()
            if not found_once:
                save_debug("not-found")
            say(
                runtime,
                "自动任务结束（超时或已完成设定的目标次数）。",
                "Auto Quest finished (timeout or objective limit).",
            )
            return True
        except (TaskStopped, KeyboardInterrupt):
            if not found_once:
                save_debug("stopped")
            return False
        finally:
            _release(runtime, forward.code, holding)
            if sidestep_code:
                _release(runtime, sidestep_code, True)
