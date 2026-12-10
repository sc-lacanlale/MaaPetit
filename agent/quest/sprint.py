"""Sprint for Auto Quest's walk toward the yellow ring.

Sprint is a toggle on LShift, read back from the bottom-right running icon
(``navigation.beacon_nav.sprint_button_state``: ``True`` glowing, ``False``
normal, ``None`` hidden). It starts only after walking for a while toward a far
ring and is left again close to the ring and before the approach taps, so the
last meters and the interact attempts happen at walking pace.
"""
from __future__ import annotations

from collections.abc import Callable

from navigation.beacon_nav import SPRINT_MIN_WALK_S


SPRINT_FAR_M = 15.0
SPRINT_NEAR_M = 8.0
TOGGLE_GAP_S = 1.8
CANCEL_GAP_S = 0.45


def sprint_step(
    *,
    running: bool | None,
    walking_s: float | None,
    distance_m: float | None,
    since_toggle_s: float,
) -> str:
    """``start``, ``stop`` or ``""`` for one tick of the ring walk."""
    if running is None:
        return ""
    if running:
        near = distance_m is not None and distance_m <= SPRINT_NEAR_M
        return "stop" if near and since_toggle_s >= CANCEL_GAP_S else ""
    if (
        walking_s is not None
        and walking_s >= SPRINT_MIN_WALK_S
        and distance_m is not None
        and distance_m >= SPRINT_FAR_M
        and since_toggle_s >= TOGGLE_GAP_S
    ):
        return "start"
    return ""


class RingSprint:
    """Applies ``sprint_step`` with the running icon and an LShift tap. Does nothing when disabled."""

    def __init__(
        self,
        enabled: bool,
        *,
        running: Callable[[object], bool | None],
        toggle: Callable[[], None],
    ) -> None:
        self.enabled = bool(enabled)
        self._running = running
        self._toggle = toggle
        self._walk_started: float | None = None
        self._last_toggle = -1e9

    def walking(self, held: bool, now: float) -> None:
        if not held:
            self._walk_started = None
        elif self._walk_started is None:
            self._walk_started = now

    def update(self, frame, distance_m: float | None, now: float) -> str:
        if not self.enabled or frame is None:
            return ""
        walking_s = None if self._walk_started is None else now - self._walk_started
        step = sprint_step(
            running=self._running(frame),
            walking_s=walking_s,
            distance_m=distance_m,
            since_toggle_s=now - self._last_toggle,
        )
        if step:
            self._toggle()
            self._last_toggle = now
        return step

    def leave(self, frame, now: float) -> bool:
        """Leave sprint before stopping to talk or sidestep. True when Shift was tapped."""
        self._walk_started = None
        if not self.enabled or frame is None or self._running(frame) is not True:
            return False
        self._toggle()
        self._last_toggle = now
        return True
