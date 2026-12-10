"""MaaPetit / MaaFramework / MXU log access and Auto Quest debug frames."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import re
import threading

LEVELS = {"trace": 0, "debug": 1, "info": 2, "warn": 3, "error": 4}
_LEVEL_TOKENS = {
    "TRC": "trace", "TRACE": "trace", "DBG": "debug", "DEBUG": "debug", "INF": "info", "INFO": "info",
    "WRN": "warn", "WARN": "warn", "WARNING": "warn", "ERR": "error", "ERROR": "error", "FTL": "error", "FATAL": "error",
}
_LEVEL_RE = re.compile(r"(?:^|\]\[|\s|\[)(TRC|DBG|INF|WRN|ERR|FTL|TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL)(?:\]|\s)")
_MAAFW_EVENT_RE = re.compile(r"\[msg=([\w.]+)\]\s*\[details=(\{.*\})\]")
_MAAFW_TIME_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?)\]")
_FRONTEND_LOG_RE = re.compile(r"^\d{4}-\d{2}-\d{2}-\d+\.log$")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")

SOURCES = {
    "maapetit": "MXU frontend log, debug/YYYY-MM-DD-N.log (newest)",
    "maafw": "MaaFramework log of the MaaPetit app, debug/maafw.log",
    "mxu-tauri": "MXU Tauri backend log, debug/mxu-tauri*.log (newest)",
    "agent": "MaaPetit agent stdout from MXU, debug/mxu-agent-*.log (newest)",
    "messages": "Agent log messages as JSONL, debug/messages/*.log (newest)",
    "mcp-agent": "Agent stdout for tasks started by this server, debug/mcp/agent-*.log (newest)",
    "mcp-maafw": "MaaFramework log of this server, debug/mcp/maafw/maafw.log",
}


def _newest(paths) -> Path | None:
    files = [path for path in paths if path.is_file()]
    return max(files, key=lambda path: path.stat().st_mtime) if files else None


def resolve_log(debug_dir: Path, source: str) -> Path | None:
    if source == "maapetit":
        return _newest(path for path in debug_dir.glob("*.log") if _FRONTEND_LOG_RE.match(path.name))
    if source == "maafw":
        return debug_dir / "maafw.log" if (debug_dir / "maafw.log").is_file() else None
    if source == "mxu-tauri":
        return _newest(debug_dir.glob("mxu-tauri*.log"))
    if source == "agent":
        return _newest(debug_dir.glob("mxu-agent-*.log"))
    if source == "messages":
        return _newest((debug_dir / "messages").glob("*.log"))
    if source == "mcp-agent":
        return _newest((debug_dir / "mcp").glob("agent-*.log"))
    if source == "mcp-maafw":
        path = debug_dir / "mcp" / "maafw" / "maafw.log"
        return path if path.is_file() else None
    raise ValueError(f"Unknown log source {source!r}; use one of {', '.join(SOURCES)}.")


def file_info(path: Path, base: Path | None = None) -> dict:
    stat = path.stat()
    name = str(path.relative_to(base)) if base is not None and path.is_relative_to(base) else str(path)
    return {
        "path": name.replace(os.sep, "/"),
        "size": stat.st_size,
        "mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
    }


def list_logs(debug_dir: Path) -> list[dict]:
    found = []
    for source, description in SOURCES.items():
        path = resolve_log(debug_dir, source)
        entry = {"source": source, "description": description, "exists": path is not None}
        if path is not None:
            entry.update(file_info(path, debug_dir))
        found.append(entry)
    return found


def tail_lines(path: Path, n: int = 200, max_bytes: int = 4 * 1024 * 1024) -> list[str]:
    """Last ``n`` lines, reading at most ``max_bytes`` from the end. Opened read-only."""
    n = max(1, int(n))
    if not path.is_file():
        return []
    with open(path, "rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        block = 64 * 1024
        data = b""
        position = size
        while position > 0 and data.count(b"\n") <= n and size - position < max_bytes:
            step = min(block, position)
            position -= step
            handle.seek(position)
            data = handle.read(step) + data
    lines = data.decode("utf-8", errors="replace").splitlines()
    if position > 0 and lines:
        lines = lines[1:]
    return lines[-n:]


def line_level(line: str) -> str | None:
    match = _LEVEL_RE.search(line[:80])
    return _LEVEL_TOKENS.get(match.group(1)) if match else None


def filter_lines(lines: list[str], *, contains: str = "", regex: str = "", min_level: str = "") -> list[str]:
    try:
        pattern = re.compile(regex, re.IGNORECASE) if regex else None
    except re.error as error:
        raise ValueError(f"Invalid regex: {error}") from error
    floor = LEVELS.get(min_level.lower(), 0) if min_level else 0
    needle = contains.lower()
    kept = []
    for line in lines:
        if needle and needle not in line.lower():
            continue
        if pattern is not None and not pattern.search(line):
            continue
        if floor:
            level = line_level(line)
            if level is None or LEVELS[level] < floor:
                continue
        kept.append(line)
    return kept


def tail_log(debug_dir: Path, source: str, *, lines: int = 100, contains: str = "", regex: str = "",
             min_level: str = "", scan_lines: int = 5000) -> dict:
    path = resolve_log(debug_dir, source)
    if path is None:
        return {"source": source, "exists": False, "lines": []}
    lines = max(1, min(2000, int(lines)))
    filtering = bool(contains or regex or min_level)
    raw = tail_lines(path, max(lines, scan_lines) if filtering else lines)
    kept = filter_lines(raw, contains=contains, regex=regex, min_level=min_level)[-lines:]
    return {"source": source, "exists": True, **file_info(path, debug_dir), "scanned": len(raw), "lines": kept}


class FileFollower:
    """Reads only what was appended since the last poll; restarts when the file is replaced or truncated."""

    def __init__(self, path_fn, start_at_end: bool = True, max_bytes: int = 2 * 1024 * 1024) -> None:
        self._path_fn = path_fn
        self._path: Path | None = None
        self._offset = 0
        self._start_at_end = start_at_end
        self._max_bytes = max_bytes
        self._partial = b""

    def poll(self) -> list[str]:
        path = self._path_fn()
        if path is None or not path.is_file():
            return []
        size = path.stat().st_size
        if path != self._path or size < self._offset:
            self._path = path
            self._partial = b""
            self._offset = max(0, size - self._max_bytes) if self._start_at_end else 0
        if size == self._offset:
            return []
        with open(path, "rb") as handle:
            start = max(self._offset, size - self._max_bytes)
            handle.seek(start)
            data = self._partial + handle.read(size - start)
        self._offset = size
        *complete, self._partial = data.split(b"\n")
        return [line.decode("utf-8", errors="replace").rstrip("\r") for line in complete]


def parse_maafw_event(line: str) -> tuple[str, dict, str] | None:
    match = _MAAFW_EVENT_RE.search(line)
    if not match:
        return None
    try:
        details = json.loads(match.group(2))
    except ValueError:
        return None
    stamp = _MAAFW_TIME_RE.match(line)
    return match.group(1), details if isinstance(details, dict) else {}, stamp.group(1) if stamp else ""


class MaaPetitActivity:
    """Current MaaPetit task and pipeline node, from the app's maafw.log and agent messages."""

    def __init__(self, debug_dir: Path) -> None:
        self.debug_dir = debug_dir
        self._maafw = FileFollower(lambda: resolve_log(debug_dir, "maafw"))
        self._messages = FileFollower(lambda: resolve_log(debug_dir, "messages"))
        self._lock = threading.Lock()
        self.state: dict = {"task": None, "task_id": None, "task_status": None, "task_time": None,
                            "node": None, "node_time": None, "last_error": None, "agent_message": None}
        self._primed = False

    def poll(self) -> dict:
        with self._lock:
            if not self._primed:
                self._prime()
            for line in self._maafw.poll():
                self._apply(line)
            for line in self._messages.poll():
                self._apply_message(line)
            return dict(self.state)

    def _prime(self) -> None:
        """Replay the recent tail once so a task that is already running is reported."""
        self._primed = True
        path = resolve_log(self.debug_dir, "maafw")
        if path is not None:
            for line in tail_lines(path, 3000):
                self._apply(line)
        self._maafw.poll()
        path = resolve_log(self.debug_dir, "messages")
        if path is not None:
            for line in tail_lines(path, 5):
                self._apply_message(line)
        self._messages.poll()

    def _apply(self, line: str) -> None:
        event = parse_maafw_event(line)
        if event is None:
            if "[ERR]" in line[:60]:
                self.state["last_error"] = line[-400:]
            return
        message, details, stamp = event
        if message == "Tasker.Task.Starting":
            if str(details.get("entry", "")).startswith("recognition/"):
                return
            self.state.update(task=details.get("entry"), task_id=details.get("task_id"), task_status="running",
                              task_time=stamp, node=None, node_time=None)
        elif message in ("Tasker.Task.Succeeded", "Tasker.Task.Failed"):
            if details.get("task_id") == self.state.get("task_id"):
                self.state.update(task_status="succeeded" if message.endswith("Succeeded") else "failed", task_time=stamp)
        elif message == "Node.PipelineNode.Starting":
            if details.get("task_id") == self.state.get("task_id"):
                self.state.update(node=details.get("name"), node_time=stamp)

    def _apply_message(self, line: str) -> None:
        try:
            record = json.loads(line)
        except ValueError:
            return
        if isinstance(record, dict) and record.get("message"):
            self.state["agent_message"] = {
                "time": record.get("timestamp"),
                "node": record.get("action"),
                "text": str(record.get("message"))[:400],
            }


def safe_child(base: Path, name: str) -> Path:
    """Resolve ``name`` inside ``base``; refuse anything that escapes it."""
    target = (base / name).resolve()
    if not target.is_relative_to(base.resolve()):
        raise ValueError("Path escapes the allowed folder.")
    return target


def list_images(folder: Path, limit: int = 50) -> list[dict]:
    if not folder.is_dir():
        return []
    files = [path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
    files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return [file_info(path, folder) for path in files[:max(1, int(limit))]]
