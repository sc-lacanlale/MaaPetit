"""Passive, read-only access to the game's own log files.

Unity writes ``Player.log`` to ``%USERPROFILE%\\AppData\\LocalLow\\<company>\\<product>``.
The company/product names are not documented for Petit Planet, so LocalLow is
scanned for HoYoverse / miHoYo / Cognosphere / Petit Planet folders. The game
install folder (from ``--game-dir`` or MaaPetit's saved connection) is checked
for ``*.log`` too. Files are only ever opened for reading.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re

from .logs import file_info, filter_lines, tail_lines

PUBLISHER_RE = re.compile(r"(hoyo|mihoyo|cognosphere)", re.IGNORECASE)
PRODUCT_RE = re.compile(r"(petit|planet|cozy|hyg|星布谷地|星布)", re.IGNORECASE)
GAME_EXECUTABLES = ("PetitPlanet.exe",)
MAX_INSTALL_DEPTH = 2
MAX_INSTALL_LOGS = 40


def local_low(environ: dict[str, str] | None = None) -> Path | None:
    env = os.environ if environ is None else environ
    profile = env.get("USERPROFILE")
    if profile:
        return Path(profile) / "AppData" / "LocalLow"
    appdata = env.get("LOCALAPPDATA")
    if appdata:
        return Path(appdata).parent / "LocalLow"
    return None


def scan_local_low(low: Path | None) -> tuple[list[Path], list[Path]]:
    """``(petit_planet_dirs, other_publisher_dirs)``.

    A product folder counts when its name or its company's name looks like
    Petit Planet. Other HoYoverse/miHoYo products (Genshin keeps a Player.log
    there too) are listed but never read.
    """
    if low is None or not low.is_dir():
        return [], []
    matched, others = [], []
    for company in sorted(low.iterdir()):
        if not company.is_dir():
            continue
        company_is_game = bool(PRODUCT_RE.search(company.name))
        publisher = bool(PUBLISHER_RE.search(company.name))
        if not (company_is_game or publisher):
            continue
        for product in sorted(company.iterdir()):
            if not product.is_dir():
                continue
            if company_is_game or PRODUCT_RE.search(product.name):
                matched.append(product)
            else:
                others.append(product)
    return matched, others


def saved_game_dirs(root: Path) -> list[Path]:
    """Game folders MaaPetit already knows: the connected program path and the Start Game option."""
    config_path = root / "config" / "mxu-MaaPetit.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return []
    found: list[Path] = []

    def visit(node) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("connectedProgramPath", "path") and isinstance(value, str) and value.lower().endswith(".exe"):
                    found.append(Path(value).parent)
                else:
                    visit(value)
        elif isinstance(node, list):
            for item in node:
                visit(item)

    visit(config)
    unique = []
    for path in found:
        if path not in unique:
            unique.append(path)
    return unique


def install_logs(game_dir: Path) -> list[Path]:
    if not game_dir.is_dir():
        return []
    logs: list[Path] = []
    stack = [(game_dir, 0)]
    while stack and len(logs) < MAX_INSTALL_LOGS:
        folder, depth = stack.pop()
        try:
            entries = sorted(folder.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.is_file() and entry.suffix.lower() == ".log":
                logs.append(entry)
            elif entry.is_dir() and depth < MAX_INSTALL_DEPTH:
                stack.append((entry, depth + 1))
    return logs[:MAX_INSTALL_LOGS]


class GameFiles:
    def __init__(self, root: Path, game_dirs: list[Path] | None = None, environ: dict[str, str] | None = None) -> None:
        self.root = root
        self.extra_dirs = list(game_dirs or [])
        self.environ = environ

    def discover(self) -> dict:
        low = local_low(self.environ)
        unity_dirs, other_dirs = scan_local_low(low)
        unity_logs = [path for folder in unity_dirs for path in sorted(folder.glob("*.log"))]
        game_dirs = []
        for path in self.extra_dirs + saved_game_dirs(self.root):
            if path not in game_dirs:
                game_dirs.append(path)
        installed = [path for folder in game_dirs for path in install_logs(folder)]
        return {
            "local_low": str(low) if low else None,
            "unity_dirs": [str(path) for path in unity_dirs],
            "other_publisher_dirs": [str(path) for path in other_dirs],
            "game_dirs": [{"path": str(path), "exists": path.is_dir(),
                           "executable": next((name for name in GAME_EXECUTABLES if (path / name).is_file()), None)}
                          for path in game_dirs],
            "logs": [{"kind": "unity", **file_info(path)} for path in unity_logs]
            + [{"kind": "install", **file_info(path)} for path in installed],
        }

    def log_paths(self) -> list[Path]:
        return [Path(item["path"]) for item in self.discover()["logs"]]

    def pick(self, name: str = "") -> Path | None:
        paths = self.log_paths()
        if not paths:
            return None
        if name:
            lowered = name.lower()
            exact = [path for path in paths if path.name.lower() == lowered or str(path).lower() == lowered]
            partial = [path for path in paths if lowered in str(path).lower()]
            chosen = exact or partial
            return chosen[0] if chosen else None
        players = [path for path in paths if path.name.lower() == "player.log"]
        pool = players or paths
        return max(pool, key=lambda path: path.stat().st_mtime)

    def tail(self, name: str = "", lines: int = 200, contains: str = "", regex: str = "") -> dict:
        path = self.pick(name)
        if path is None:
            return {"found": False, "hint": "No game log found. Run game_files_info to see where we looked.", "lines": []}
        lines = max(1, min(2000, int(lines)))
        raw = tail_lines(path, max(lines, 5000) if contains or regex else lines)
        kept = filter_lines(raw, contains=contains, regex=regex)[-lines:]
        return {"found": True, **file_info(path), "lines": kept}
