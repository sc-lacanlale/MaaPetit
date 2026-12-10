"""Game window access through MaaFramework: screen capture and normal input only.

Nothing here reads game memory, captures packets, or injects into the game
process. The Win32 backend opens the same kind of controller MaaPetit uses
(interface.json ``petit_windows``: screencap methods, Seize mouse/keyboard).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import threading
import time

import cv2
import numpy as np

from maa.controller import Win32Controller
from maa.define import MaaWin32InputMethodEnum, MaaWin32ScreencapMethodEnum
from maa.toolkit import Toolkit
from navigation.controller import MAX_CAMERA_PIXELS, relative_camera
from navigation.models import NavigationError
from start_game import focus_window

PIXELS_PER_DEGREE = 8.0
MAX_PITCH_STEP_PX = 300
MAX_HOLD_MS = 10_000
FRAME_SHAPE = (720, 1280)


class BackendError(RuntimeError):
    pass


@dataclass(frozen=True)
class ControllerSpec:
    name: str
    class_regex: str
    window_regex: str
    screencap: int
    mouse: int
    keyboard: int
    short_side: int
    raw: dict = field(compare=False, default_factory=dict)

    def describe(self) -> dict:
        return {
            "name": self.name,
            "class_regex": self.class_regex,
            "window_regex": self.window_regex,
            "screencap": self.raw.get("win32", {}).get("screencap"),
            "screencap_fallbacks": self.raw.get("win32", {}).get("screencap_fallbacks", []),
            "mouse": self.raw.get("win32", {}).get("mouse"),
            "keyboard": self.raw.get("win32", {}).get("keyboard"),
            "display_short_side": self.short_side,
        }


def _method(enum, name: str) -> int:
    try:
        return int(getattr(enum, name))
    except AttributeError as error:
        raise BackendError(f"Unknown Win32 method {name!r} in interface.json.") from error


def controller_spec(interface: dict, name: str = "petit_windows") -> ControllerSpec:
    """Read the Win32 controller exactly as interface.json declares it."""
    controller = next((item for item in interface.get("controller", []) if item.get("name") == name), None)
    if controller is None or controller.get("type") != "Win32":
        raise BackendError(f"interface.json has no Win32 controller named {name!r}.")
    win32 = controller.get("win32") or {}
    screencap = _method(MaaWin32ScreencapMethodEnum, win32.get("screencap", "FramePool"))
    for fallback in win32.get("screencap_fallbacks", []) or []:
        screencap |= _method(MaaWin32ScreencapMethodEnum, fallback)
    return ControllerSpec(
        name=name,
        class_regex=win32.get("class_regex", ""),
        window_regex=win32.get("window_regex", ""),
        screencap=screencap,
        mouse=_method(MaaWin32InputMethodEnum, win32.get("mouse", "Seize")),
        keyboard=_method(MaaWin32InputMethodEnum, win32.get("keyboard", "Seize")),
        short_side=int(controller.get("display_short_side", 720) or 720),
        raw=controller,
    )


def load_interface(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


@dataclass(frozen=True)
class InputEvent:
    t: float
    kind: str
    detail: dict
    ok: bool

    def as_dict(self) -> dict:
        return {"t": round(self.t, 3), "kind": self.kind, "ok": self.ok, **self.detail}


class InputLog:
    """Ring buffer of the inputs this server sent, for snapshots and debugging."""

    def __init__(self, size: int = 200) -> None:
        self._events: deque[InputEvent] = deque(maxlen=size)
        self._lock = threading.Lock()

    def add(self, kind: str, ok: bool, **detail) -> InputEvent:
        event = InputEvent(time.time(), kind, detail, bool(ok))
        with self._lock:
            self._events.append(event)
        return event

    def recent(self, n: int = 20, since: float | None = None) -> list[dict]:
        with self._lock:
            events = list(self._events)
        if since is not None:
            events = [event for event in events if event.t > since]
        return [event.as_dict() for event in events[-n:]] if n > 0 else []


def window_matches(window, spec: ControllerSpec) -> bool:
    class_name = getattr(window, "class_name", "") or ""
    title = getattr(window, "window_name", "") or ""
    if spec.class_regex and not re.search(spec.class_regex, class_name):
        return False
    return bool(spec.window_regex) and re.search(spec.window_regex, title) is not None


def find_game_window(spec: ControllerSpec):
    for window in Toolkit.find_desktop_windows():
        if window_matches(window, spec):
            return window
    return None


class GameBackend(ABC):
    """Capture plus input. Every input is recorded in ``inputs``."""

    kind = "abstract"

    def __init__(self) -> None:
        self.inputs = InputLog()
        self._lock = threading.RLock()
        self.last_capture_at: float | None = None

    @abstractmethod
    def _capture(self) -> np.ndarray | None: ...

    @abstractmethod
    def _click(self, x: int, y: int) -> bool: ...

    @abstractmethod
    def _swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int) -> bool: ...

    @abstractmethod
    def _key(self, code: int, action: str) -> bool: ...

    @abstractmethod
    def _relative_move(self, dx: int, dy: int) -> bool: ...

    @abstractmethod
    def _move_to(self, x: int, y: int) -> bool: ...

    @abstractmethod
    def _scroll(self, dx: int, dy: int) -> bool: ...

    @abstractmethod
    def focus(self) -> dict: ...

    def bring_to_front(self) -> dict:
        return self.focus()

    def maa_controller(self):
        return None

    def describe(self) -> dict:
        return {"kind": self.kind}

    def close(self) -> None:
        return None

    def capture(self) -> np.ndarray | None:
        with self._lock:
            frame = self._capture()
        if frame is not None:
            self.last_capture_at = time.time()
        return frame

    def click(self, x: int, y: int) -> bool:
        with self._lock:
            ok = self._click(int(x), int(y))
        self.inputs.add("click", ok, x=int(x), y=int(y))
        return ok

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> bool:
        duration_ms = max(16, min(MAX_HOLD_MS, int(duration_ms)))
        with self._lock:
            ok = self._swipe(int(x1), int(y1), int(x2), int(y2), duration_ms)
        self.inputs.add("swipe", ok, x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2), duration_ms=duration_ms)
        return ok

    def press_key(self, code: int, *, action: str = "tap", hold_ms: int = 0, label: str = "") -> bool:
        if action not in ("tap", "down", "up", "hold"):
            raise ValueError("action must be tap, down, up, or hold.")
        hold_ms = max(0, min(MAX_HOLD_MS, int(hold_ms)))
        with self._lock:
            if action == "hold":
                ok = self._key(code, "down")
                if ok:
                    time.sleep(hold_ms / 1000.0)
                ok = self._key(code, "up") and ok
            else:
                ok = self._key(code, action)
        detail = {"key": label or str(code), "code": int(code), "action": action}
        if action == "hold":
            detail["hold_ms"] = hold_ms
        self.inputs.add("key", ok, **detail)
        return ok

    def mouse_move(self, *, dx: int | None = None, dy: int | None = None, x: int | None = None, y: int | None = None) -> bool:
        if x is not None and y is not None:
            with self._lock:
                ok = self._move_to(int(x), int(y))
            self.inputs.add("mouse_move", ok, x=int(x), y=int(y))
            return ok
        dx, dy = int(dx or 0), int(dy or 0)
        with self._lock:
            ok = self._relative_move(dx, dy)
        self.inputs.add("mouse_move", ok, dx=dx, dy=dy)
        return ok

    def scroll(self, dx: int = 0, dy: int = 0) -> bool:
        with self._lock:
            ok = self._scroll(int(dx), int(dy))
        self.inputs.add("scroll", ok, dx=int(dx), dy=int(dy))
        return ok

    def turn_camera_px(self, dx: int, dy: int = 0) -> bool:
        """Relative mouse motion as the agent turns the camera; pitch is split into bounded steps."""
        dx = max(-MAX_CAMERA_PIXELS, min(MAX_CAMERA_PIXELS, int(dx)))
        dy = int(dy)
        ok = True
        with self._lock:
            first_dy = max(-MAX_PITCH_STEP_PX, min(MAX_PITCH_STEP_PX, dy))
            ok = self._relative_move(dx, first_dy)
            remaining = dy - first_dy
            while ok and remaining:
                step = max(-MAX_PITCH_STEP_PX, min(MAX_PITCH_STEP_PX, remaining))
                ok = self._relative_move(0, step)
                remaining -= step
        self.inputs.add("camera", ok, dx=dx, dy=dy)
        return ok


class Win32Backend(GameBackend):
    """The live game window, opened like interface.json's ``petit_windows``."""

    kind = "win32"

    def __init__(self, spec: ControllerSpec) -> None:
        super().__init__()
        self.spec = spec
        window = find_game_window(spec)
        if window is None:
            raise BackendError(
                "Petit Planet window not found (class "
                f"{spec.class_regex}, title {spec.window_regex}). Start the game, then call connect_game."
            )
        self.window = window
        handle = window.hwnd
        self.hwnd = int(getattr(handle, "value", handle) or 0)
        self.controller = Win32Controller(window.hwnd, spec.screencap, spec.mouse, spec.keyboard)
        self.controller.set_screenshot_target_short_side(spec.short_side)
        if not self.controller.post_connection().wait().succeeded:
            raise BackendError("MaaFramework could not connect to the game window.")

    def describe(self) -> dict:
        return {
            "kind": self.kind,
            "hwnd": self.hwnd,
            "window": getattr(self.window, "window_name", ""),
            "class": getattr(self.window, "class_name", ""),
            "controller": self.spec.describe(),
        }

    def maa_controller(self):
        return self.controller

    def _capture(self) -> np.ndarray | None:
        job = self.controller.post_screencap().wait()
        if not job.succeeded:
            return None
        image = job.get()
        return image if isinstance(image, np.ndarray) and image.size else None

    def _click(self, x: int, y: int) -> bool:
        return self.controller.post_click(x, y).wait().succeeded

    def _swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int) -> bool:
        return self.controller.post_swipe(x1, y1, x2, y2, duration_ms).wait().succeeded

    def _key(self, code: int, action: str) -> bool:
        if action == "down":
            return self.controller.post_key_down(code).wait().succeeded
        if action == "up":
            return self.controller.post_key_up(code).wait().succeeded
        return self.controller.post_click_key(code).wait().succeeded

    def _relative_move(self, dx: int, dy: int) -> bool:
        try:
            return relative_camera(self.controller, dx, dy)
        except (NavigationError, OSError):
            return False

    def _move_to(self, x: int, y: int) -> bool:
        return self.controller.post_touch_move(x, y).wait().succeeded

    def _scroll(self, dx: int, dy: int) -> bool:
        return self.controller.post_scroll(dx, dy).wait().succeeded

    def focus(self) -> dict:
        if os.name != "nt":
            return {"exists": True, "foreground": None, "minimized": None}
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsIconic.argtypes = [wintypes.HWND]
        user32.GetForegroundWindow.restype = wintypes.HWND
        exists = bool(user32.IsWindow(self.hwnd))
        foreground = exists and (user32.GetForegroundWindow() or 0) == self.hwnd
        return {"exists": exists, "foreground": bool(foreground), "minimized": exists and bool(user32.IsIconic(self.hwnd))}

    def bring_to_front(self) -> dict:
        ok = bool(os.name == "nt" and focus_window(self.hwnd))
        self.inputs.add("focus", ok)
        return {**self.focus(), "activated": ok}


class ReplayBackend(GameBackend):
    """Serves saved frames and records inputs without sending them anywhere.

    Used by the tests and by ``--backend replay`` to debug vision on saved
    screenshots (a file or a folder of PNG/JPEG frames).
    """

    kind = "replay"

    def __init__(self, frames: list[np.ndarray] | None = None, source: str = "") -> None:
        super().__init__()
        self.frames = list(frames or [])
        self.index = 0
        self.source = source
        self.sent: list[tuple] = []
        self.foreground = True

    @classmethod
    def from_path(cls, path: Path) -> ReplayBackend:
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")) if path.is_dir() else [path]
        frames = [image for image in (cv2.imread(str(file), cv2.IMREAD_COLOR) for file in files) if image is not None]
        if not frames:
            raise BackendError(f"No readable frames at {path}.")
        return cls(frames, source=str(path))

    def advance(self, step: int = 1) -> int:
        if self.frames:
            self.index = (self.index + step) % len(self.frames)
        return self.index

    def describe(self) -> dict:
        return {"kind": self.kind, "source": self.source, "frames": len(self.frames), "index": self.index}

    def _capture(self) -> np.ndarray | None:
        if not self.frames:
            return None
        image = self.frames[self.index]
        if image.shape[:2] != FRAME_SHAPE:
            return cv2.resize(image, (FRAME_SHAPE[1], FRAME_SHAPE[0]), interpolation=cv2.INTER_AREA)
        return image.copy()

    def _click(self, x: int, y: int) -> bool:
        self.sent.append(("click", x, y))
        return True

    def _swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int) -> bool:
        self.sent.append(("swipe", x1, y1, x2, y2, duration_ms))
        return True

    def _key(self, code: int, action: str) -> bool:
        self.sent.append(("key", code, action))
        return True

    def _relative_move(self, dx: int, dy: int) -> bool:
        self.sent.append(("relative", dx, dy))
        return True

    def _move_to(self, x: int, y: int) -> bool:
        self.sent.append(("move", x, y))
        return True

    def _scroll(self, dx: int, dy: int) -> bool:
        self.sent.append(("scroll", dx, dy))
        return True

    def focus(self) -> dict:
        return {"exists": True, "foreground": self.foreground, "minimized": False, "replay": True}


class BackendManager:
    """Opens the backend on first use so the server starts even before the game does."""

    def __init__(self, factory) -> None:
        self._factory = factory
        self._backend: GameBackend | None = None
        self._error = ""
        self._lock = threading.Lock()

    def get(self) -> GameBackend:
        with self._lock:
            if self._backend is None:
                try:
                    self._backend = self._factory()
                    self._error = ""
                except BackendError as error:
                    self._error = str(error)
                    raise
            return self._backend

    def peek(self) -> GameBackend | None:
        return self._backend

    def reconnect(self) -> GameBackend:
        with self._lock:
            if self._backend is not None:
                self._backend.close()
            self._backend = None
        return self.get()

    def status(self) -> dict:
        backend = self._backend
        if backend is None:
            return {"connected": False, "error": self._error or "not connected yet"}
        return {"connected": True, **backend.describe(), "focus": backend.focus()}
