"""Camera and movement decisions for following an on-screen quest marker.

Adapted from BetterGI by babalae, GPL-3.0
https://github.com/babalae/better-genshin-impact/blob/main/BetterGenshinImpact/GameTask/AutoSkip/AutoTrackTask.cs
Method MakeBlueTrackPointDirectlyAbove: horizontal mouse nudge is
(marker_x - screen_center) / 8, with a minimum step of 10 px, and forward
movement is held only once the nudge is zero or has changed sign.

The yellow-ring detector, distance parsing, stuck recovery, and dialogue
hand-off are original to MaaPetit. This file stays GPL-3.0 because of the
ported steering law. MaaPetit itself is AGPL-3.0-only; AGPL-3.0 section 13
allows the combination.
"""
from __future__ import annotations

from dataclasses import dataclass


# BetterGI divides the horizontal error by 8 and refuses steps smaller than 10 px,
# so a marker that is only a few pixels off center still gets a visible turn.
_ERROR_DIVISOR = 8
_MIN_NUDGE_PX = 10
# Once the computed nudge is under this, BetterGI treats the marker as aimed.
_AIMED_NUDGE_PX = 50


def camera_nudge_px(marker_x: int, frame_width: int) -> int:
    """Horizontal mouse delta that turns the camera toward the marker."""
    move = (int(marker_x) - int(frame_width) // 2) // _ERROR_DIVISOR
    if 0 < move < _MIN_NUDGE_PX:
        return _MIN_NUDGE_PX
    if -_MIN_NUDGE_PX < move < 0:
        return -_MIN_NUDGE_PX
    return int(move)


def hold_forward(nudge_px: int, previous_nudge_px: int) -> bool:
    """True when the aim has settled or just crossed the marker (BetterGI)."""
    return nudge_px == 0 or previous_nudge_px * nudge_px < 0


def marker_is_aimed(nudge_px: int, marker_y: int, frame_height: int) -> bool:
    """True when the marker sits near the horizontal center and not on the ground line."""
    center_y = int(frame_height) // 2
    return abs(int(nudge_px)) < _AIMED_NUDGE_PX and abs(int(marker_y) - center_y) < 200


def pitch_nudge_px(marker_y: int, frame_height: int) -> int:
    """Look down when the marker is low in the frame, up when it is clipped at the top.

    Petit Planet's camera matches the sign used by beacon navigation: positive dy
    pitches down. BetterGI instead slams a large positive pitch every tick to
    force a top-down view; that step is too violent for this game, so only the
    direction of the correction is kept.
    """
    y = int(marker_y)
    height = int(frame_height)
    if y > int(height * 0.62):
        return 36
    if y < int(height * 0.18):
        return -28
    return 0
