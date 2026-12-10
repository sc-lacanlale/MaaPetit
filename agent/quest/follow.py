"""One tick of Follow Quest Marker: see the ring, steer, walk, then talk.

Movement keys are the official PC defaults in ``game_keys.DEFAULTS``
(W/A/S/D, Space to jump, F to interact and to advance dialogue, mouse-look
for the camera). Sprint is the right mouse button and is not held here.
"""
from __future__ import annotations

from dataclasses import dataclass

from quest.marker_vision import QuestMarker, parse_distance_meters
from quest.track_steer import camera_nudge_px, hold_forward, marker_is_aimed, pitch_nudge_px


# 8 px of mouse yaw is about 1° on this game (90° ≈ 720 px). One search step is 45°.
SEARCH_YAW_PX = 360
SEARCH_STEPS = 8


def sweep_index(search_steps: int, sweeps: int = SEARCH_STEPS) -> int:
    """1-based sweep count that never reads past the last step (no 9/8)."""
    return min(max(int(search_steps), 0) + 1, max(int(sweeps), 1))
_EDGE_FRACTION = 0.10
# Image-space "ahead" is up. 0° points right and positive angles point down.
_AHEAD_DEG = -90.0
_AHEAD_TOLERANCE_DEG = 35.0


def _wrap_deg(degrees: float) -> float:
    return (degrees + 180.0) % 360.0 - 180.0


def arrow_yaw_px(angle_deg: float | None) -> int | None:
    """Yaw one search step toward the arrow when it is not pointing ahead.

    ``None`` means the arrow is missing or already points up the screen, so the
    ring's position should steer instead.
    """
    if angle_deg is None:
        return None
    delta = _wrap_deg(angle_deg - _AHEAD_DEG)
    if abs(delta) <= _AHEAD_TOLERANCE_DEG:
        return None
    return SEARCH_YAW_PX if delta > 0 else -SEARCH_YAW_PX


def edge_yaw_px(marker: QuestMarker, frame_width: int) -> int | None:
    """Yaw toward a marker the game has clamped to the left or right edge."""
    margin = frame_width * _EDGE_FRACTION
    if marker.x <= margin:
        return -SEARCH_YAW_PX
    if marker.x >= frame_width - margin:
        return SEARCH_YAW_PX
    return None


def follow_camera_dx(marker: QuestMarker, frame_width: int, frame_height: int) -> int:
    """Steer by a clamped edge, else by the arrow, else by the ring's screen position."""
    del frame_height
    edge = edge_yaw_px(marker, frame_width)
    if edge is not None:
        return edge
    arrow = arrow_yaw_px(marker.arrow_angle_deg)
    if arrow is not None:
        return arrow
    return camera_nudge_px(marker.x, frame_width)


@dataclass(frozen=True)
class FollowDecision:
    camera_dx: int = 0
    camera_dy: int = 0
    hold_forward: bool = False
    jump: bool = False
    sidestep: str = ""  # "left" or "right"
    interact: bool = False
    advance_dialogue: bool = False
    stop: str = ""
    note: str = ""


class StuckWatch:
    """True when the distance label has not fallen over a time window."""

    def __init__(self, window_s: float = 4.0, min_drop_m: float = 0.4) -> None:
        self.window_s = window_s
        self.min_drop_m = min_drop_m
        self._samples: list[tuple[float, float]] = []

    def reset(self) -> None:
        self._samples.clear()

    def stuck(self, now: float, meters: float | None) -> bool:
        if meters is None:
            return False
        self._samples.append((now, meters))
        self._samples = [(t, value) for t, value in self._samples if now - t <= self.window_s]
        if len(self._samples) < 2 or now - self._samples[0][0] < self.window_s:
            return False
        return self._samples[-1][1] > self._samples[0][1] - self.min_drop_m


def decide_follow(
    *,
    frame_width: int,
    frame_height: int,
    marker: QuestMarker | None,
    distance_m: float | None,
    interact_ready: bool,
    dialogue_kind: str,
    previous_nudge: int,
    search_steps: int,
    max_search_steps: int,
    stuck: bool,
    stuck_attempts: int,
    max_stuck_attempts: int,
    stop_meters: float,
) -> FollowDecision:
    """Pure decision for one captured frame. The action applies the keys."""
    if dialogue_kind == "choice":
        return FollowDecision(stop="choice", note="dialogue choice is on screen")
    if dialogue_kind in {"teardrop", "typing", "waiting"}:
        return FollowDecision(advance_dialogue=True, note=dialogue_kind)
    if interact_ready or (distance_m is not None and distance_m <= stop_meters):
        return FollowDecision(interact=True, note="close enough to interact")
    if marker is None:
        if search_steps >= max_search_steps:
            return FollowDecision(stop="no_marker", note="marker never entered view")
        return FollowDecision(camera_dx=SEARCH_YAW_PX, note="searching")
    nudge = follow_camera_dx(marker, frame_width, frame_height)
    margin_y = frame_height * _EDGE_FRACTION
    if marker.y <= margin_y:
        pitch = -28
    elif marker.y >= frame_height - margin_y:
        pitch = 36
    else:
        pitch = pitch_nudge_px(marker.y, frame_height)
    if stuck:
        if stuck_attempts >= max_stuck_attempts:
            return FollowDecision(stop="stuck", note="distance stopped falling")
        side = "left" if stuck_attempts % 2 == 0 else "right"
        return FollowDecision(sidestep=side, jump=stuck_attempts >= 1, note="unstick")
    walking = hold_forward(nudge, previous_nudge) or marker_is_aimed(nudge, marker.y, frame_height)
    # Once the crosshair has crossed the marker, stop turning and walk.
    # A fresh large error still turns before walking.
    if walking and abs(nudge) <= 10:
        nudge = 0
    return FollowDecision(
        camera_dx=nudge,
        camera_dy=pitch,
        hold_forward=walking,
        note="track",
    )


def read_distance_label(text: str) -> float | None:
    return parse_distance_meters(text)
