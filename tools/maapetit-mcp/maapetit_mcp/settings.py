"""Paths, command-line settings, and the bearer token."""
from __future__ import annotations

from dataclasses import dataclass, field
import ipaddress
import os
from pathlib import Path
import secrets

from . import DEFAULT_ROOT

TOKEN_ENV = "MAAPETIT_MCP_TOKEN"
DATAMINE_ENV = "MAAPETIT_DATAMINE"
TOOL_DIR = Path(__file__).resolve().parents[1]
MIN_TOKEN_LENGTH = 16
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


@dataclass(frozen=True)
class Paths:
    root: Path
    data_override: Path | None = None

    @property
    def debug(self) -> Path:
        return self.root / "debug"

    @property
    def mcp(self) -> Path:
        return self.debug / "mcp"

    @property
    def sessions(self) -> Path:
        return self.mcp / "sessions"

    @property
    def quest_frames(self) -> Path:
        return self.debug / "quest"

    @property
    def maafw_log_dir(self) -> Path:
        return self.mcp / "maafw"

    @property
    def token_file(self) -> Path:
        return self.mcp / "token.txt"

    @property
    def resource(self) -> Path:
        return self.root / "resource"

    @property
    def interface(self) -> Path:
        return self.root / "interface.json"

    @property
    def config(self) -> Path:
        return self.root / "config"

    @property
    def datamine_candidates(self) -> list[Path]:
        return datamine_candidates(self.root, self.data_override)

    @property
    def datamine(self) -> Path:
        return find_datamine(self.datamine_candidates)


def datamine_candidates(root: Path, override: Path | None = None, environ: dict[str, str] | None = None) -> list[Path]:
    """Where the CozyGameData folder is looked for, in order. Release packages do not ship it."""
    env = os.environ if environ is None else environ
    found: list[Path] = []
    for path in (
        override,
        Path(env[DATAMINE_ENV]) if env.get(DATAMINE_ENV) else None,
        root / "data" / "CozyGameData",
        root / "CozyGameData",
        TOOL_DIR / "data" / "CozyGameData",
    ):
        if path is not None and path not in found:
            found.append(path)
    return found


def find_datamine(candidates: list[Path]) -> Path:
    """The first folder holding ``TextMap/TextMapEN.json``; otherwise the first candidate."""
    for path in candidates:
        if (path / "TextMap" / "TextMapEN.json").is_file():
            return path
    return candidates[0]


@dataclass
class Settings:
    root: Path = DEFAULT_ROOT
    transport: str = "http"
    host: str = "127.0.0.1"
    port: int = 8765
    backend: str = "win32"
    replay: Path | None = None
    data: Path | None = None
    game_dirs: list[Path] = field(default_factory=list)
    controller: str = "petit_windows"
    record: bool = False
    record_hz: float = 1.0
    jpeg_every_s: float = 5.0
    public_hosts: list[str] = field(default_factory=list)
    allow_query_token: bool = False
    sse: bool = False
    language: str = "en_us"

    @property
    def paths(self) -> Paths:
        return Paths(self.root, self.data)


def is_loopback(host: str) -> bool:
    if host in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def load_or_create_token(token_file: Path, environ: dict[str, str] | None = None) -> tuple[str, str]:
    """Return ``(token, source)``. Env wins; otherwise the file, created on first run."""
    env = os.environ if environ is None else environ
    value = (env.get(TOKEN_ENV) or "").strip()
    if value:
        if len(value) < MIN_TOKEN_LENGTH:
            raise ValueError(f"{TOKEN_ENV} must be at least {MIN_TOKEN_LENGTH} characters.")
        return value, "env"
    if token_file.is_file():
        stored = token_file.read_text(encoding="utf-8-sig").strip()
        if len(stored) >= MIN_TOKEN_LENGTH:
            return stored, "file"
    token = secrets.token_urlsafe(32)
    token_file.parent.mkdir(parents=True, exist_ok=True)
    token_file.write_text(token + "\n", encoding="utf-8")
    try:
        os.chmod(token_file, 0o600)
    except OSError:
        pass
    return token, "created"
