"""Live state snapshots and the background recorder.

A snapshot is one captured frame turned into: screen class, tracker text,
dialogue text, quest ring, window focus, what MaaPetit is running (from its
logs), the datamine match for the tracker, and the inputs this server sent.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime
import json
from pathlib import Path
import re
import threading
import time

import cv2

from .backend import BackendError
from .logs import safe_child

SESSION_RE = re.compile(r"^\d{8}-\d{6}(?:-[\w-]+)?$")
JPEG_WIDTH = 640


class StateBuilder:
    def __init__(self, backends, vision, activity, datamine, position) -> None:
        self.backends = backends
        self.vision = vision
        self.activity = activity
        self.datamine = datamine
        self.position = position
        self._last_inputs_at = 0.0

    def snapshot(self, *, keep_frame: bool = False) -> tuple[dict, object]:
        now = time.time()
        state: dict = {"ts": datetime.now().astimezone().isoformat(timespec="milliseconds"), "t": round(now, 3)}
        frame = None
        try:
            backend = self.backends.get()
        except BackendError as error:
            backend = None
            state["backend_error"] = str(error)
        if backend is not None:
            frame = backend.capture()
            state["focus"] = backend.focus()
            state["inputs"] = backend.inputs.recent(20, since=self._last_inputs_at or None)
            self._last_inputs_at = now
        if frame is None:
            state["screen"] = "no_frame"
        else:
            state.update(self.vision.analyze(frame))
            tracker = state.get("tracker") or {}
            if self.datamine is not None and (tracker.get("objective") or tracker.get("title")):
                try:
                    state["quest"] = self.datamine.enrich(tracker.get("objective", ""), tracker.get("title", ""))
                except (OSError, ValueError) as error:
                    state["quest_error"] = str(error)
            state["position"] = self.position.locate(frame, screen=state.get("screen"))
        state["maapetit"] = self.activity.poll()
        return state, (frame if keep_frame else None)


class Recorder:
    def __init__(self, builder: StateBuilder, sessions_dir: Path, *, hz: float = 1.0, jpeg_every_s: float = 5.0,
                 keep: int = 600) -> None:
        self.builder = builder
        self.sessions_dir = sessions_dir
        self.hz = hz
        self.jpeg_every_s = jpeg_every_s
        self._recent: deque[dict] = deque(maxlen=keep)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.session_dir: Path | None = None
        self._count = 0
        self._frames = 0
        self._errors = 0
        self._started_at: float | None = None

    @property
    def recording(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def status(self) -> dict:
        return {
            "recording": self.recording,
            "session": self.session_dir.name if self.session_dir else None,
            "dir": str(self.session_dir) if self.session_dir else None,
            "hz": self.hz,
            "jpeg_every_s": self.jpeg_every_s,
            "snapshots": self._count,
            "frames": self._frames,
            "errors": self._errors,
        }

    def start(self, *, hz: float | None = None, jpeg_every_s: float | None = None, label: str = "") -> dict:
        with self._lock:
            if self.recording:
                return {**self.status(), "note": "already recording"}
            if hz is not None:
                self.hz = max(0.1, min(5.0, float(hz)))
            if jpeg_every_s is not None:
                self.jpeg_every_s = max(0.0, float(jpeg_every_s))
            name = datetime.now().strftime("%Y%m%d-%H%M%S")
            slug = re.sub(r"[^\w-]+", "-", label).strip("-")[:40]
            if slug:
                name = f"{name}-{slug}"
            self.session_dir = self.sessions_dir / name
            (self.session_dir / "frames").mkdir(parents=True, exist_ok=True)
            self._count = self._frames = self._errors = 0
            self._started_at = time.time()
            self._write_meta(stopped=None)
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="maapetit-mcp-recorder", daemon=True)
            self._thread.start()
            return self.status()

    def stop(self) -> dict:
        thread = self._thread
        if thread is None:
            return {**self.status(), "note": "not recording"}
        self._stop.set()
        thread.join(timeout=10)
        self._thread = None
        self._write_meta(stopped=time.time())
        return self.status()

    def _write_meta(self, stopped: float | None) -> None:
        if self.session_dir is None:
            return
        meta = {"started": self._started_at, "stopped": stopped, "hz": self.hz, "jpeg_every_s": self.jpeg_every_s,
                "snapshots": self._count, "frames": self._frames, "errors": self._errors}
        (self.session_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    def _loop(self) -> None:
        last_jpeg = 0.0
        assert self.session_dir is not None
        state_path = self.session_dir / "state.jsonl"
        while not self._stop.is_set():
            started = time.monotonic()
            want_jpeg = self.jpeg_every_s > 0 and time.time() - last_jpeg >= self.jpeg_every_s
            try:
                state, frame = self.builder.snapshot(keep_frame=want_jpeg)
                state["seq"] = self._count
                if want_jpeg and frame is not None:
                    name = f"{self._count:06d}.jpg"
                    scale = JPEG_WIDTH / frame.shape[1]
                    small = cv2.resize(frame, (JPEG_WIDTH, round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(self.session_dir / "frames" / name), small, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    state["frame"] = name
                    self._frames += 1
                    last_jpeg = time.time()
            except Exception as error:  # noqa: BLE001 - one bad tick must not end the recording
                self._errors += 1
                state = {"ts": datetime.now().astimezone().isoformat(timespec="milliseconds"), "seq": self._count,
                         "error": f"{type(error).__name__}: {error}"}
            with open(state_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(state, ensure_ascii=False, default=str) + "\n")
            self._recent.append(state)
            self._count += 1
            if self._count % 30 == 0:
                self._write_meta(stopped=None)
            elapsed = time.monotonic() - started
            self._stop.wait(max(0.0, 1.0 / self.hz - elapsed))

    def latest(self) -> dict | None:
        return self._recent[-1] if self._recent else None

    def recent(self, n: int = 10) -> list[dict]:
        items = list(self._recent)
        return items[-max(1, min(len(items) or 1, int(n))):] if items else []

    def remember(self, state: dict) -> None:
        self._recent.append(state)

    # Saved sessions ----------------------------------------------------------

    def list_sessions(self, limit: int = 20) -> list[dict]:
        if not self.sessions_dir.is_dir():
            return []
        sessions = sorted((path for path in self.sessions_dir.iterdir() if path.is_dir()), reverse=True)
        found = []
        for path in sessions[:max(1, int(limit))]:
            meta = {}
            try:
                meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
            state = path / "state.jsonl"
            found.append({
                "session": path.name,
                "snapshots": _count_lines(state),
                "frames": len(list((path / "frames").glob("*.jpg"))) if (path / "frames").is_dir() else 0,
                "bytes": state.stat().st_size if state.is_file() else 0,
                "recording": self.recording and self.session_dir == path,
                **{key: meta.get(key) for key in ("started", "stopped", "hz", "jpeg_every_s")},
            })
        return found

    def session_path(self, session: str) -> Path:
        if not SESSION_RE.match(session or ""):
            raise ValueError("Unknown session name; see list_sessions.")
        path = safe_child(self.sessions_dir, session)
        if not path.is_dir():
            raise ValueError(f"No session {session!r}.")
        return path

    def read_session(self, session: str, offset: int = 0, limit: int = 100, fields: list[str] | None = None) -> dict:
        path = self.session_path(session) / "state.jsonl"
        offset = max(0, int(offset))
        limit = max(1, min(1000, int(limit)))
        rows = []
        total = 0
        if path.is_file():
            with open(path, encoding="utf-8") as handle:
                for index, line in enumerate(handle):
                    total = index + 1
                    if index < offset or len(rows) >= limit:
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if fields:
                        row = {key: row.get(key) for key in ["seq", "ts", *fields]}
                    rows.append(row)
        return {"session": session, "offset": offset, "total": total, "rows": rows}

    def frame_path(self, session: str, frame: str | int) -> Path:
        frames = self.session_path(session) / "frames"
        if isinstance(frame, int) or str(frame).isdigit():
            name = f"{int(frame):06d}.jpg"
            if not (frames / name).is_file():
                candidates = sorted(frames.glob("*.jpg"))
                before = [path for path in candidates if int(path.stem) <= int(frame)]
                if not before:
                    raise ValueError("No saved frame at or before that sequence number.")
                return before[-1]
            return frames / name
        path = safe_child(frames, str(frame))
        if not path.is_file():
            raise ValueError(f"No frame {frame!r} in {session}.")
        return path


def _count_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    with open(path, "rb") as handle:
        return sum(chunk.count(b"\n") for chunk in iter(lambda: handle.read(1 << 16), b""))
