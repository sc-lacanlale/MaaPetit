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
from daily.exploration import DialogueDetector
from daily.runtime import RESOURCE, Runtime
from game_keys import GameKeys
from log_i18n import say
from navigation.beacon_nav import follow_active_quest_beacon, navigate_to_named_neighbor
from navigation.controller import relative_camera
from quest.follow import SEARCH_STEPS, MarkerTrack, PromptWatch, StuckWatch, decide_follow, sweep_index
from quest.npc_names import format_candidates, match_neighbor_lines, name_source, neighbor_names, rank_neighbors
from quest.objective import TrackerText, tracker_from_hits
from quest.marker_vision import (
    analyze_quest_marker,
    format_marker_log,
    parse_distance_meters,
    save_quest_debug,
)
from registration import agent_action
from task_control import TaskStopped


# Title sits under the ping. The yellow-dot step line is the next row, so the
# box has to reach past the title or OCR only returns "134ms First-Day Dinner".
_TRACKER_ROI = (12, 24, 560, 250)
_INTERACT_ROI = (830, 340, 50, 180)
# The prompt pill holds the target's name to the right of the [F] key cap.
_PROMPT_TEXT_DX = 32
_PROMPT_TEXT_W = 250
_PROMPT_TEXT_H = 48
_LETTERS_RE = re.compile(r"[A-Za-z\u3040-\u30ff\u4e00-\u9fff]{2,}")


def _release(runtime: Runtime, code: int, held: bool) -> None:
    if held:
        runtime.controller.post_key_up(code).wait()


def _read_tracker(runtime: Runtime, frame) -> TrackerText:
    return tracker_from_hits(runtime.ocr(roi=_TRACKER_ROI, frame=frame))


def interact_prompt_visible(runtime: Runtime, frame) -> bool:
    """``[F]`` key cap plus a readable name beside it. The key cap alone is not enough."""
    icon = RESOURCE / "image" / "exploration" / "interact_f.png"
    if not icon.is_file():
        return False
    box = runtime.find_template("exploration/interact_f.png", roi=_INTERACT_ROI, threshold=0.84, frame=frame)
    if box is None:
        return False
    x, y, w, h = box
    top = max(0, y + h // 2 - _PROMPT_TEXT_H // 2)
    hits = runtime.ocr(roi=(x + _PROMPT_TEXT_DX, top, _PROMPT_TEXT_W, _PROMPT_TEXT_H), frame=frame)
    return any(_LETTERS_RE.search(hit.text or "") for hit in hits)


def _talk_after_arrival(runtime: Runtime, dialogue: DialogueDetector, interact_code: int, deadline: float) -> str:
    """Press F to talk, keep advancing lines, and stop when a choice appears."""
    runtime.controller.post_click_key(interact_code).wait()
    runtime.sleep(0.45)
    quiet_since = None
    while wall_time.monotonic() < deadline and not runtime.stopped:
        frame = runtime.capture()
        if frame is None:
            runtime.sleep(0.2)
            continue
        kind = ""
        if dialogue.ready:
            hit = dialogue.detect(frame)
            if hit is not None:
                kind = hit.kind
        if kind == "choice":
            return "choice"
        if kind in {"teardrop", "typing", "waiting"}:
            quiet_since = None
            runtime.controller.post_click_key(interact_code).wait()
            runtime.sleep(0.35)
            continue
        now = wall_time.monotonic()
        if quiet_since is None:
            quiet_since = now
        elif now - quiet_since >= 1.2:
            return "done"
        runtime.sleep(0.2)
    return "stopped" if runtime.stopped else "done"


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


@agent_action("maapetit.follow_quest_marker")
class FollowQuestMarkerAction(CustomAction):
    def run(self, context, argv) -> bool:
        options = parse_custom_param(getattr(argv, "custom_action_param", None))
        timeout = max(20.0, min(600.0, float(options.get("timeout", 180))))
        stop_meters = max(0.5, min(8.0, float(options.get("stop_meters", 2.0))))
        max_objectives = max(1, min(12, int(options.get("max_objectives", 6))))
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
        stuck = StuckWatch()
        track = MarkerTrack()
        prompt = PromptWatch()
        holding = False
        sidestep_code = 0
        deadline = wall_time.monotonic() + timeout
        previous_nudge = 0
        last_camera_dx = 0
        search_steps = 0
        stuck_attempts = 0
        objectives = 0
        logged_objective = ""
        found_once = False
        last_frame = None
        last_mask = None
        saved_debug = False
        last_nav_objective = ""
        arrived_objective = ""
        last_marker_objective = ""
        last_quest_map = ""

        def save_debug(reason: str) -> None:
            nonlocal saved_debug
            if not debug_frames or saved_debug or last_frame is None:
                return
            note = save_quest_debug(last_frame, last_mask, reason)
            saved_debug = True
            if note:
                say(runtime, f"已保存任务标记调试图：{note}", f"Saved quest-marker debug frames: {note}")

        try:
            say(
                runtime,
                "实验性自动任务已开始：目标里有友邻名字就用地图寻路，否则跟随黄色圆环。",
                "Experimental Auto Quest started. A neighbor named in the objective uses map navigation; otherwise the yellow ring is followed.",
            )
            while wall_time.monotonic() < deadline and not runtime.stopped and objectives < max_objectives:
                frame = runtime.capture()
                if frame is None:
                    runtime.sleep(0.3)
                    continue
                tracker = _read_tracker(runtime, frame)
                objective = tracker.objective
                if objective and objective != logged_objective:
                    logged_objective = objective
                    say(runtime, f"任务目标：{objective}", f"Quest objective: {objective}")
                    _log_name_match(runtime, tracker, objective)
                neighbor = match_neighbor_lines([objective, *tracker.lines])
                if neighbor is not None and objective != last_nav_objective:
                    _release(runtime, forward.code, holding)
                    holding = False
                    last_nav_objective = objective
                    say(
                        runtime,
                        f"目标写的是「{neighbor.name}」，走地图寻路（青色信标，和「寻路找指定友邻」同一条路径）。黄色圆环是另一套标记，这里不用它。",
                        f"Objective names {neighbor.name}. Using map navigation (cyan beacon), the same path as Navigate to a custom neighbor. The yellow quest ring is a different marker and is not used for this step.",
                    )
                    remaining = max(15.0, deadline - wall_time.monotonic())
                    status = navigate_to_named_neighbor(
                        runtime, neighbor.name, timeout_s=min(70.0, remaining),
                    )
                    if runtime.stopped:
                        break
                    if status == "reached":
                        arrived_objective = objective
                        talked = _talk_after_arrival(runtime, dialogue, interact.code, deadline)
                        if talked == "choice":
                            say(
                                runtime,
                                "自动任务停止：出现对话选项。",
                                "Auto Quest stopped: a dialogue choice is on screen.",
                            )
                            return True
                        objectives += 1
                        say(
                            runtime,
                            f"已和「{neighbor.name}」对话（第 {objectives} 个目标）。",
                            f"Talked to {neighbor.name} ({objectives} objective(s)).",
                        )
                        continue
                    say(
                        runtime,
                        f"地图寻路没有到达「{neighbor.name}」（{status}）。改跟随黄色圆环。",
                        f"Map navigation did not reach {neighbor.name} ({status}). Falling back to the yellow quest ring.",
                    )
                elif objective and objective == arrived_objective:
                    kind = ""
                    if dialogue.ready:
                        hit = dialogue.detect(frame)
                        if hit is not None:
                            kind = hit.kind
                    if kind == "choice":
                        say(
                            runtime,
                            "自动任务停止：出现对话选项。",
                            "Auto Quest stopped: a dialogue choice is on screen.",
                        )
                        return True
                    if kind in {"teardrop", "typing", "waiting"} and interact.kind == "key":
                        runtime.controller.post_click_key(interact.code).wait()
                        runtime.sleep(0.35)
                    else:
                        runtime.sleep(0.4)
                    continue
                elif neighbor is None and objective and objective != last_marker_objective:
                    if objective != last_quest_map:
                        _release(runtime, forward.code, holding)
                        holding = False
                        last_quest_map = objective
                        say(
                            runtime,
                            "目标里没有对上的友邻名字。先打开地图，找任务标记并追踪，再跟随青色信标。",
                            "No neighbor name matched the objective. Opening the map to track the active quest, then following the cyan beacon.",
                        )
                        remaining = max(15.0, deadline - wall_time.monotonic())

                        def _arrived(shot) -> bool:
                            if dialogue.ready and dialogue.detect(shot) is not None:
                                return True
                            return interact_prompt_visible(runtime, shot)

                        status = follow_active_quest_beacon(
                            runtime, timeout_s=min(70.0, remaining), arrival_check_fn=_arrived,
                        )
                        if runtime.stopped:
                            break
                        if status == "reached":
                            arrived_objective = objective
                            talked = _talk_after_arrival(runtime, dialogue, interact.code, deadline)
                            if talked == "choice":
                                say(
                                    runtime,
                                    "自动任务停止：出现对话选项。",
                                    "Auto Quest stopped: a dialogue choice is on screen.",
                                )
                                return True
                            objectives += 1
                            say(
                                runtime,
                                f"已沿任务信标到达（第 {objectives} 个目标）。",
                                f"Reached the quest beacon ({objectives} objective(s)).",
                            )
                            continue
                        say(
                            runtime,
                            "地图上没有可追踪的任务标记。改跟随黄色圆环。",
                            "The map had no quest track. Following the yellow quest ring.",
                        )
                    last_marker_objective = objective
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
                interact_ready = prompt.update(interact_prompt_visible(runtime, frame))
                kind = ""
                if dialogue.ready:
                    hit = dialogue.detect(frame)
                    if hit is not None:
                        kind = hit.kind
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
                    return decision.stop == "choice"
                if decision.camera_dx or decision.camera_dy:
                    relative_camera(runtime.controller, int(decision.camera_dx), int(decision.camera_dy))
                if decision.hold_forward and not holding:
                    runtime.controller.post_key_down(forward.code).wait()
                    holding = True
                elif not decision.hold_forward and holding:
                    _release(runtime, forward.code, True)
                    holding = False
                if decision.sidestep:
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
                    runtime.controller.post_click_key(interact.code).wait()
                    runtime.sleep(0.45)
                    stuck.reset()
                    prompt.reset()
                    track.reset()
                    objectives += 1
                    say(
                        runtime,
                        f"已按下交互（第 {objectives} 个目标）。",
                        f"Pressed interact ({objectives} objective(s)).",
                    )
                    continue
                if decision.advance_dialogue and interact.kind == "key":
                    _release(runtime, forward.code, holding)
                    holding = False
                    runtime.controller.post_click_key(interact.code).wait()
                    runtime.sleep(0.35)
                    continue
                runtime.sleep(0.12)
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
