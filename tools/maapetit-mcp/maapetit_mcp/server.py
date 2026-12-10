"""Tool definitions and wiring for the MaaPetit MCP server."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from game_keys import DEFAULTS as GAME_ACTIONS, GameKeys, parse_key
from maa.tasker import Tasker

from . import __version__
from .auth import BearerAuthMiddleware
from .backend import (
    PIXELS_PER_DEGREE,
    BackendError,
    BackendManager,
    GameBackend,
    ReplayBackend,
    Win32Backend,
    controller_spec,
    load_interface,
)
from .datamine import Datamine
from .gamefiles import GameFiles
from .logs import MaaPetitActivity, list_images, list_logs, safe_child
from .logs import tail_log as read_log_tail
from .position import MaaPetitPosition, PositionProvider
from .recorder import Recorder, StateBuilder
from .settings import Paths, Settings
from .tasks import InterfaceCatalog, TaskRunner
from .vision import FULL_ROI, MaaOcr, Vision, clamp_roi, encode_image

MCP_PATH = "/mcp"

INSTRUCTIONS = """\
Observe and drive Petit Planet (HoYoverse, English client) through MaaPetit on the owner's PC.
All coordinates are in the 1280x720 game frame (MaaFramework scales the window to a 720p short side).
Only screen capture and normal mouse/keyboard input reach the game.

A typical debug loop:
1. get_state (or start_recording, then get_recent_states) to see screen class, quest tracker, ring, and what MaaPetit runs.
2. screenshot / ocr / detect_quest_marker / read_quest_tracker to look closer.
3. press_key / click / turn_camera to act, or run_task to run a MaaPetit task (stop_task to stop).
4. tail_log (maapetit, maafw, agent, messages) and list_debug_frames to see why automation did what it did.
get_position gives x, y in the cached island panorama (not the frame) and heading_deg: open the M map or run a task that tracks the pose.
lookup_npc / lookup_quest join tracker text with the datamine. game_log_tail reads the game's own Player.log (read-only).
Inputs need the game window in the foreground; input tools bring it forward first and refuse if Windows will not allow it.
"""


@dataclass
class App:
    settings: Settings
    paths: Paths
    backends: BackendManager
    vision: Vision
    catalog: InterfaceCatalog
    runner: TaskRunner
    activity: MaaPetitActivity
    datamine: Datamine
    gamefiles: GameFiles
    position: PositionProvider
    builder: StateBuilder
    recorder: Recorder

    def close(self) -> None:
        self.recorder.stop()
        self.runner.close()
        backend = self.backends.peek()
        if backend is not None:
            backend.close()


def default_backend_factory(settings: Settings):
    paths = settings.paths

    def factory() -> GameBackend:
        if settings.backend == "replay":
            if settings.replay is None:
                raise BackendError("--backend replay needs --replay <image or folder>.")
            return ReplayBackend.from_path(settings.replay)
        return Win32Backend(controller_spec(load_interface(paths.interface), settings.controller))

    return factory


def create_app(settings: Settings, *, backend_factory=None, ocr=None, environ=None) -> App:
    paths = settings.paths
    paths.mcp.mkdir(parents=True, exist_ok=True)
    if ocr is None:
        paths.maafw_log_dir.mkdir(parents=True, exist_ok=True)
        Tasker.set_log_dir(str(paths.maafw_log_dir))
        ocr = MaaOcr(paths.resource)
    backends = BackendManager(backend_factory or default_backend_factory(settings))
    vision = Vision(ocr, paths.resource)
    catalog = InterfaceCatalog(paths.root, settings.language)
    runner = TaskRunner(paths.root, catalog, backends, controller_name=settings.controller,
                        language=settings.language, log_dir=paths.mcp)
    activity = MaaPetitActivity(paths.debug)
    datamine = Datamine(paths.datamine, paths.resource / "data" / "neighbor_names.json", paths.datamine_candidates)
    gamefiles = GameFiles(paths.root, settings.game_dirs, environ)
    position = MaaPetitPosition(paths.root, ocr=lambda image, roi=None: vision.ocr(image, roi))
    builder = StateBuilder(backends, vision, activity, datamine, position)
    recorder = Recorder(builder, paths.sessions, hz=settings.record_hz, jpeg_every_s=settings.jpeg_every_s)
    return App(settings, paths, backends, vision, catalog, runner, activity, datamine, gamefiles, position,
               builder, recorder)


def _json(data) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


def build_server(app: App) -> MCPServer:
    server = MCPServer("maapetit", instructions=INSTRUCTIONS, version=__version__)

    def backend() -> GameBackend:
        try:
            return app.backends.get()
        except BackendError as error:
            raise ToolError(str(error)) from error

    def frame() -> np.ndarray:
        image = backend().capture()
        if image is None:
            raise ToolError("Screen capture returned no image (window minimized or capture blocked).")
        return image

    def foreground(target: GameBackend) -> dict:
        focus = target.focus()
        if focus.get("foreground") is False:
            focus = target.bring_to_front()
            if not focus.get("foreground"):
                raise ToolError(
                    "The game window is not in the foreground and Windows refused to bring it forward. "
                    "Seize input goes to the foreground window, so nothing was sent."
                )
        return focus

    def resolve_key(key: str) -> tuple[int, str]:
        name = (key or "").strip()
        if not name:
            raise ToolError("key is required.")
        try:
            if name.lower() in GAME_ACTIONS:
                binding = GameKeys(values=app.catalog.game_key_values()).get(name.lower())
                label = f"{name.lower()}={binding.code}"
            else:
                binding = parse_key(name)
                label = name
        except ValueError as error:
            if name.lower() in GAME_ACTIONS:
                raise ToolError(f"The saved key for {name.lower()} is not usable ({error}).") from error
            raise ToolError(
                f"Unknown key {name!r}. Use one key name (A-Z, 0-9, F1-F24, Esc, Space, Enter, Tab, Shift, Ctrl, Alt, "
                f"Up/Down/Left/Right, Numpad0-9) or a game action: {', '.join(sorted(GAME_ACTIONS))}. "
                "Key combinations are not supported."
            ) from error
        if binding.kind != "key":
            raise ToolError(f"{name} is bound to a mouse button; use click instead.")
        return binding.code, label

    def check_xy(x: int, y: int) -> None:
        if not (0 <= x < FULL_ROI[2] and 0 <= y < FULL_ROI[3]):
            raise ToolError("Coordinates must be inside the 1280x720 game frame.")

    # --- Connection -------------------------------------------------------

    @server.tool()
    def game_status() -> dict:
        """Connection, window focus, controller settings, recorder and task state."""
        return {
            "version": __version__,
            "root": str(app.paths.root),
            "backend": app.backends.status(),
            "recorder": app.recorder.status(),
            "task": app.runner.status(),
            "datamine": app.datamine.info(),
        }

    @server.tool()
    def connect_game() -> dict:
        """(Re)find the game window and open the MaaFramework controller, e.g. after the game restarted."""
        try:
            app.backends.reconnect()
        except BackendError as error:
            raise ToolError(str(error)) from error
        return app.backends.status()

    @server.tool()
    def focus_game() -> dict:
        """Bring the game window to the foreground (needed for Seize input)."""
        return backend().bring_to_front()

    # --- Vision -----------------------------------------------------------

    @server.tool(structured_output=False)
    def screenshot(roi: list[int] | None = None, scale: float = 1.0, format: str = "png", quality: int = 85) -> list:
        """Capture the game. roi=[x,y,w,h] in the 1280x720 frame; scale 0.05-2; format png or jpeg."""
        image = frame()
        fmt = format.lower()
        if fmt not in ("png", "jpeg", "jpg"):
            raise ToolError("format must be png or jpeg.")
        box = clamp_roi(roi, image.shape[1], image.shape[0]) if roi else None
        data = encode_image(image, roi=box, scale=scale, fmt="png" if fmt == "png" else "jpeg", quality=quality)
        meta = {"frame": [image.shape[1], image.shape[0]], "roi": list(box) if box else None, "scale": scale,
                "bytes": len(data), "captured_at": time.time()}
        return [Image(data=data, format="png" if fmt == "png" else "jpeg"), _json(meta)]

    @server.tool()
    def ocr(roi: list[int] | None = None, min_score: float = 0.0) -> dict:
        """Read text with MaaPetit's OCR model. roi=[x,y,w,h] (default: full frame). Boxes are frame coordinates."""
        image = frame()
        box = clamp_roi(roi, image.shape[1], image.shape[0])
        started = time.perf_counter()
        hits = [hit for hit in app.vision.ocr(image, box) if hit.score >= min_score]
        return {"roi": list(box), "hits": [hit.as_dict() for hit in hits], "text": " ".join(hit.text for hit in hits),
                "elapsed_ms": round((time.perf_counter() - started) * 1000)}

    @server.tool(structured_output=False)
    def detect_quest_marker(min_score: float = 0.6, include_mask: bool = True, include_overlay: bool = False) -> list:
        """Run Auto Quest's yellow-ring detector. Returns the best marker, candidates with scores, and the ring mask PNG."""
        image = frame()
        result, mask = app.vision.marker(image, min_score=min_score)
        content: list = [_json(result)]
        if include_mask:
            content.append(Image(data=encode_image(mask, fmt="png"), format="png"))
        if include_overlay:
            overlay = image.copy()
            for item in result["candidates"]:
                color = (0, 255, 0) if result["marker"] and item["x"] == result["marker"]["x"] and item["y"] == result["marker"]["y"] else (0, 0, 255)
                cv2.circle(overlay, (item["x"], item["y"]), int(item["radius"]), color, 2)
                cv2.putText(overlay, f"{item['score']:.2f}", (item["x"] + 6, item["y"] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            content.append(Image(data=encode_image(overlay, fmt="jpeg", quality=80), format="jpeg"))
        return content

    @server.tool()
    def read_quest_tracker() -> dict:
        """OCR the top-left quest tracker: title and step lines (ping removed), the matched neighbor, and the datamine match."""
        image = frame()
        tracker = app.vision.tracker(image)
        if app.datamine.available and (tracker["objective"] or tracker["title"]):
            tracker["quest"] = app.datamine.enrich(tracker["objective"], tracker["title"])
        return tracker

    @server.tool()
    def classify_screen() -> dict:
        """world, map, dialogue, menu, loading, or unknown, plus the evidence (OCR words, dialogue detector hit)."""
        return app.vision.classify(frame())

    @server.tool()
    def get_position() -> dict:
        """Player x, y (cached island panorama px, +x east, +y south) and heading_deg (clockwise from north).
        Uses the pose a running MaaPetit task publishes, else the orange arrow on the open M map matched
        against the panorama Island Map Init cached. The world view alone gives available=false with a reason."""
        live = app.position.live()
        if live is not None:
            return live
        image = backend().capture()
        screen = app.vision.classify(image)["screen"] if image is not None else None
        return app.position.locate(image, screen=screen)

    # --- Input ------------------------------------------------------------

    @server.tool()
    def press_key(key: str, action: str = "tap", hold_ms: int = 0) -> dict:
        """Press a key. key: a key name (F, M, Esc, Space, W, F2...) or a MaaPetit game action
        (interact, map, forward, jump, phone, backpack...) resolved through the owner's key settings.
        action: tap, down, up, or hold (hold_ms up to 10000)."""
        code, label = resolve_key(key)
        target = backend()
        focus = foreground(target)
        ok = target.press_key(code, action=action, hold_ms=hold_ms, label=label)
        return {"ok": ok, "key": label, "code": code, "action": action, "focus": focus}

    @server.tool()
    def click(x: int, y: int) -> dict:
        """Left click at (x, y) in the 1280x720 frame."""
        check_xy(x, y)
        target = backend()
        foreground(target)
        return {"ok": target.click(x, y), "x": x, "y": y}

    @server.tool()
    def swipe(x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> dict:
        """Press at (x1,y1), drag to (x2,y2) over duration_ms, release."""
        check_xy(x1, y1)
        check_xy(x2, y2)
        target = backend()
        foreground(target)
        return {"ok": target.swipe(x1, y1, x2, y2, duration_ms)}

    @server.tool()
    def mouse_move(dx: int | None = None, dy: int | None = None, x: int | None = None, y: int | None = None) -> dict:
        """Move the mouse: relative (dx, dy) raw mouse motion, which turns the camera in world view,
        or absolute (x, y) in the frame to hover a UI element."""
        if x is not None and y is not None:
            check_xy(x, y)
        elif dx is None and dy is None:
            raise ToolError("Give dx/dy or x/y.")
        target = backend()
        foreground(target)
        return {"ok": target.mouse_move(dx=dx, dy=dy, x=x, y=y)}

    @server.tool()
    def scroll(dy: int, dx: int = 0) -> dict:
        """Mouse wheel; 120 is one notch (positive scrolls up)."""
        target = backend()
        foreground(target)
        return {"ok": target.scroll(dx, dy)}

    @server.tool()
    def turn_camera(yaw_deg: float = 0.0, pitch_deg: float = 0.0) -> dict:
        """Turn the camera like the agent does (relative mouse motion, about 8 mouse px per degree).
        Positive yaw turns right, positive pitch looks down."""
        dx = int(round(yaw_deg * PIXELS_PER_DEGREE))
        dy = int(round(pitch_deg * PIXELS_PER_DEGREE))
        target = backend()
        foreground(target)
        return {"ok": target.turn_camera_px(dx, dy), "dx": dx, "dy": dy}

    @server.tool()
    def turn_camera_px(dx: int = 0, dy: int = 0) -> dict:
        """Turn the camera by raw mouse pixels (same units as Auto Quest's camera_dx; 360 px is one search step)."""
        target = backend()
        foreground(target)
        return {"ok": target.turn_camera_px(dx, dy), "dx": dx, "dy": dy}

    @server.tool(structured_output=False)
    def look_around(steps: int = 8, step_deg: float = 45.0, settle_ms: int = 350, scale: float = 0.4) -> list:
        """Turn in steps and return a small screenshot after each, e.g. to find the quest ring."""
        steps = max(1, min(12, int(steps)))
        target = backend()
        foreground(target)
        content: list = []
        for index in range(steps):
            if index:
                target.turn_camera_px(int(round(step_deg * PIXELS_PER_DEGREE)), 0)
                time.sleep(max(0, settle_ms) / 1000)
            image = target.capture()
            if image is None:
                continue
            marker, _ = app.vision.marker(image)
            content.append(_json({"step": index, "yaw_deg": index * step_deg, "marker": marker["marker"]}))
            content.append(Image(data=encode_image(image, scale=scale, fmt="jpeg", quality=70), format="jpeg"))
        return content

    # --- Tasks ------------------------------------------------------------

    @server.tool()
    def list_tasks(group: str = "", include_options: bool = False) -> dict:
        """MaaPetit tasks from interface.json (name, English label, entry, groups, options)."""
        tasks = []
        for task in app.catalog.tasks.values():
            if group and group not in task.groups:
                continue
            row = task.as_dict()
            if include_options:
                row["option_details"] = [app.catalog.option_summary(key) for key in task.options]
            tasks.append(row)
        return {"tasks": tasks, "global_options": [app.catalog.option_summary(key) for key in app.catalog.global_options]
                if include_options else app.catalog.global_options}

    @server.tool()
    def run_task(name: str, options: dict | None = None, global_options: dict | None = None,
                 pipeline_override: dict | None = None, wait_s: float = 0.0) -> dict:
        """Run a MaaPetit task by name (e.g. follow_quest, auto_navigate), label, or raw pipeline entry,
        through the resource bundle and the Python agent. options: {option: case | bool | [cases] | {input: value}};
        unset options use the owner's saved MXU settings, then defaults. wait_s: block up to that long."""
        try:
            return app.runner.run(name, options, global_options, pipeline_override, wait_s)
        except (RuntimeError, BackendError) as error:
            raise ToolError(str(error)) from error

    @server.tool()
    def stop_task() -> dict:
        """Stop the task this server started."""
        return app.runner.stop()

    @server.tool()
    def task_status() -> dict:
        """State of the task this server started, plus what the MaaPetit app itself is running (from its logs)."""
        return {"mcp_task": app.runner.status(), "maapetit": app.activity.poll()}

    # --- Live state -------------------------------------------------------

    @server.tool()
    def get_state(fresh: bool = True) -> dict:
        """One snapshot: screen class, tracker, dialogue text, ring, focus, MaaPetit task/node, recent inputs, quest match.
        fresh=false returns the recorder's latest snapshot instead of capturing."""
        if not fresh and app.recorder.latest() is not None:
            return app.recorder.latest()
        state, _ = app.builder.snapshot()
        if not app.recorder.recording:
            app.recorder.remember(state)
        return state

    @server.tool()
    def get_recent_states(n: int = 10) -> dict:
        """The last n snapshots in memory (recorder or get_state)."""
        return {"recording": app.recorder.recording, "states": app.recorder.recent(n)}

    @server.tool()
    def start_recording(hz: float | None = None, jpeg_every_s: float | None = None, label: str = "") -> dict:
        """Start the background recorder: JSONL snapshots in debug/mcp/sessions/<ts>/state.jsonl and a 640 px JPEG every jpeg_every_s."""
        return app.recorder.start(hz=hz, jpeg_every_s=jpeg_every_s, label=label)

    @server.tool()
    def stop_recording() -> dict:
        """Stop the background recorder."""
        return app.recorder.stop()

    @server.tool()
    def list_sessions(limit: int = 20) -> dict:
        """Recorded sessions, newest first."""
        return {"sessions": app.recorder.list_sessions(limit)}

    @server.tool()
    def read_session(session: str, offset: int = 0, limit: int = 100, fields: list[str] | None = None) -> dict:
        """Rows from a session's state.jsonl. fields limits each row to those keys (plus seq, ts)."""
        try:
            return app.recorder.read_session(session, offset, limit, fields)
        except ValueError as error:
            raise ToolError(str(error)) from error

    @server.tool(structured_output=False)
    def get_session_frame(session: str, frame: str, scale: float = 1.0) -> list:
        """A saved session JPEG by file name (000012.jpg) or sequence number (nearest saved frame at or before it)."""
        try:
            path = app.recorder.frame_path(session, int(frame) if frame.isdigit() else frame)
        except ValueError as error:
            raise ToolError(str(error)) from error
        return [_json({"frame": path.name}), _image_file(path, scale)]

    # --- Logs and debug frames -------------------------------------------

    @server.tool()
    def list_log_sources() -> dict:
        """Which logs exist (MaaPetit, maafw, mxu-tauri, agent, messages, this server's own)."""
        return {"sources": list_logs(app.paths.debug)}

    @server.tool()
    def tail_log(source: str = "maapetit", lines: int = 100, contains: str = "", regex: str = "",
                 min_level: str = "") -> dict:
        """Last lines of a log. source: maapetit (MXU frontend), maafw, mxu-tauri, agent (MXU agent stdout),
        messages (agent log JSONL), mcp-agent, mcp-maafw. Filters: contains (case-insensitive), regex,
        min_level (debug, info, warn, error)."""
        try:
            return read_log_tail(app.paths.debug, source, lines=lines, contains=contains, regex=regex, min_level=min_level)
        except ValueError as error:
            raise ToolError(str(error)) from error

    @server.tool()
    def list_debug_frames(limit: int = 30) -> dict:
        """Auto Quest debug frames in debug/quest (newest first)."""
        return {"folder": str(app.paths.quest_frames), "frames": list_images(app.paths.quest_frames, limit)}

    @server.tool(structured_output=False)
    def get_debug_frame(name: str, scale: float = 1.0) -> list:
        """One debug/quest image by the path list_debug_frames returned."""
        try:
            path = safe_child(app.paths.quest_frames, name)
        except ValueError as error:
            raise ToolError(str(error)) from error
        if not path.is_file():
            raise ToolError(f"No debug frame {name!r}.")
        return [_json({"frame": name}), _image_file(path, scale)]

    # --- Datamine ---------------------------------------------------------

    @server.tool()
    def lookup_npc(name: str, limit: int = 5) -> dict:
        """Fuzzy English/Chinese/Japanese neighbor name (or id) -> NPC id, names, identity, and whether map navigation can reach them."""
        return app.datamine.lookup_npc(name, limit)

    @server.tool()
    def lookup_quest(text: str, limit: int = 3) -> dict:
        """Quest title or step text -> task, step order, chapter, next steps and next tasks (CozyGameData)."""
        return app.datamine.lookup_quest(text, limit)

    # --- Passive game files ----------------------------------------------

    @server.tool()
    def game_files_info() -> dict:
        """Where the game's own logs were looked for and found (paths, sizes, mtimes). Read-only."""
        return app.gamefiles.discover()

    @server.tool()
    def game_log_tail(name: str = "", lines: int = 200, contains: str = "", regex: str = "") -> dict:
        """Tail the game's Unity Player.log (default) or another found log by name. Read-only."""
        try:
            return app.gamefiles.tail(name, lines, contains, regex)
        except ValueError as error:
            raise ToolError(str(error)) from error

    return server


def http_app(server: MCPServer, settings: Settings, token: str) -> BearerAuthMiddleware:
    """Streamable HTTP at /mcp behind the bearer-token and Host checks.

    Without ``settings.sse`` every response is plain JSON, because Cloudflare quick tunnels
    buffer text/event-stream until the stream closes."""
    starlette_app = server.streamable_http_app(
        streamable_http_path=MCP_PATH,
        json_response=not settings.sse,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        host=settings.host,
    )
    return BearerAuthMiddleware(starlette_app, token, public_hosts=tuple(settings.public_hosts),
                                allow_query_token=settings.allow_query_token,
                                no_get_stream_path=None if settings.sse else MCP_PATH)


def _image_file(path: Path, scale: float) -> Image:
    data = path.read_bytes()
    fmt = "png" if path.suffix.lower() == ".png" else "jpeg"
    if not math.isclose(scale, 1.0):
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is not None:
            data = encode_image(image, scale=scale, fmt=fmt)
    return Image(data=data, format=fmt)
