"""Experimental task: walk toward the yellow quest marker and talk.

Adapted from BetterGI by babalae, GPL-3.0, for the control loop only
(https://github.com/babalae/better-genshin-impact/blob/main/BetterGenshinImpact/GameTask/AutoSkip/AutoTrackTask.cs).
The marker itself is Petit Planet's yellow ring, found by color. Dialogue
advance reuses MaaPetit's own detector and the F interact/skip binding;
Genshin's skip-button clicker is not ported.
"""
from __future__ import annotations

import time as wall_time

from maa.custom_action import CustomAction

from client_config import parse_custom_param
from daily.exploration import DialogueDetector
from daily.runtime import RESOURCE, Runtime
from game_keys import GameKeys
from log_i18n import say
from navigation.controller import relative_camera
from quest.follow import StuckWatch, decide_follow
from quest.marker_vision import find_quest_marker, parse_distance_meters
from registration import agent_action
from task_control import TaskStopped


_TRACKER_ROI = (16, 36, 460, 150)
_INTERACT_ROI = (830, 340, 50, 180)


def _release(runtime: Runtime, code: int, held: bool) -> None:
    if held:
        runtime.controller.post_key_up(code).wait()


@agent_action("maapetit.follow_quest_marker")
class FollowQuestMarkerAction(CustomAction):
    def run(self, context, argv) -> bool:
        options = parse_custom_param(getattr(argv, "custom_action_param", None))
        timeout = max(20.0, min(600.0, float(options.get("timeout", 180))))
        stop_meters = max(0.5, min(8.0, float(options.get("stop_meters", 2.0))))
        max_objectives = max(1, min(12, int(options.get("max_objectives", 6))))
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
        holding = False
        sidestep_code = 0
        deadline = wall_time.monotonic() + timeout
        previous_nudge = 0
        search_steps = 0
        stuck_attempts = 0
        objectives = 0
        last_objective = ""
        try:
            say(
                runtime,
                "实验性自动任务已开始：跟随黄色任务标记。没有现成模板，靠颜色找圆环。",
                "Experimental Auto Quest started: following the yellow marker by color. No template crop is installed yet.",
            )
            while wall_time.monotonic() < deadline and not runtime.stopped and objectives < max_objectives:
                frame = runtime.capture()
                if frame is None:
                    runtime.sleep(0.3)
                    continue
                marker = find_quest_marker(frame)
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
                interact_ready = False
                f_tpl_path = RESOURCE / "image" / "exploration" / "interact_f.png"
                if f_tpl_path.is_file():
                    box = runtime.find_template(
                        "exploration/interact_f.png", roi=_INTERACT_ROI, threshold=0.82, frame=frame,
                    )
                    interact_ready = box is not None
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
                    max_search_steps=24,
                    stuck=is_stuck,
                    stuck_attempts=stuck_attempts,
                    max_stuck_attempts=3,
                    stop_meters=stop_meters,
                )
                if marker is not None:
                    previous_nudge = decision.camera_dx or previous_nudge
                    search_steps = 0
                elif decision.camera_dx:
                    search_steps += 1
                if decision.stop:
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
                    continue
                if decision.interact and interact.kind == "key":
                    _release(runtime, forward.code, holding)
                    holding = False
                    runtime.controller.post_click_key(interact.code).wait()
                    runtime.sleep(0.45)
                    stuck.reset()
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
                tracker_hits = runtime.ocr(roi=_TRACKER_ROI, frame=frame)
                objective = " ".join(hit.text.strip() for hit in tracker_hits if hit.text.strip())
                if objective and objective != last_objective and decision.note == "track":
                    last_objective = objective
                    say(runtime, f"任务目标：{objective}", f"Objective: {objective}")
                runtime.sleep(0.12)
            say(
                runtime,
                "自动任务结束（超时或已完成设定的目标次数）。",
                "Auto Quest finished (timeout or objective limit).",
            )
            return True
        except (TaskStopped, KeyboardInterrupt):
            return False
        finally:
            _release(runtime, forward.code, holding)
            if sidestep_code:
                _release(runtime, sidestep_code, True)
