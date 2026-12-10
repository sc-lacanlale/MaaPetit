"""``python -m maapetit_mcp``: streamable HTTP on 127.0.0.1 (bearer token) or stdio."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

import uvicorn

from . import DEFAULT_ROOT, __version__
from .server import MCP_PATH, build_server, create_app, http_app
from .settings import TOKEN_ENV, Settings, is_loopback, load_or_create_token


def parse_args(argv: list[str] | None = None) -> tuple[Settings, argparse.Namespace]:
    parser = argparse.ArgumentParser(prog="maapetit_mcp", description="MaaPetit MCP server")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="MaaPetit folder (interface.json, resource, debug)")
    parser.add_argument("--transport", choices=("http", "stdio"), default="http")
    parser.add_argument("--host", default="127.0.0.1", help="loopback address to bind (127.0.0.1 or ::1)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--backend", choices=("win32", "replay"), default="win32")
    parser.add_argument("--replay", type=Path, help="image or folder of frames for --backend replay")
    parser.add_argument("--data", type=Path, help="CozyGameData folder (default <root>/data/CozyGameData)")
    parser.add_argument("--game-dir", type=Path, action="append", default=[], help="game install folder to scan for *.log")
    parser.add_argument("--controller", default="petit_windows", help="interface.json controller name")
    parser.add_argument("--record", action="store_true", help="start the state recorder at launch")
    parser.add_argument("--record-hz", type=float, default=1.0)
    parser.add_argument("--jpeg-every", type=float, default=5.0, help="seconds between saved JPEG frames (0 = none)")
    parser.add_argument("--public-host", action="append", default=[],
                        help="extra Host header to accept (e.g. a named tunnel); *.trycloudflare.com is always accepted")
    parser.add_argument("--allow-query-token", action="store_true",
                        help="also accept ?token=... for clients that cannot set headers (off by default)")
    parser.add_argument("--sse", action="store_true",
                        help="stream responses as SSE (direct or named-tunnel use; quick tunnels buffer SSE, so JSON is the default)")
    parser.add_argument("--language", default="en_us", help="label language for list_tasks and the agent (PI_CLIENT_LANGUAGE)")
    parser.add_argument("--print-token", action="store_true", help="print the bearer token and exit")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
    settings = Settings(
        root=args.root.resolve(), transport=args.transport, host=args.host, port=args.port, backend=args.backend,
        replay=args.replay, data=args.data, game_dirs=list(args.game_dir), controller=args.controller,
        record=args.record, record_hz=args.record_hz, jpeg_every_s=args.jpeg_every, public_hosts=list(args.public_host),
        allow_query_token=args.allow_query_token, sse=args.sse, language=args.language,
    )
    return settings, args


def main(argv: list[str] | None = None) -> int:
    settings, args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("maapetit_mcp")
    if not (settings.root / "interface.json").is_file():
        log.error("No interface.json in %s; pass --root <MaaPetit folder>.", settings.root)
        return 2
    paths = settings.paths
    if args.print_token:
        token, _source = load_or_create_token(paths.token_file)
        print(token)
        return 0
    if settings.transport == "http" and not is_loopback(settings.host):
        log.error("Refusing to bind %s: the server only listens on loopback. Use a tunnel for remote access.", settings.host)
        return 2

    app = create_app(settings)
    server = build_server(app)
    if settings.record:
        app.recorder.start()
    try:
        if settings.transport == "stdio":
            server.run("stdio")
            return 0
        token, source = load_or_create_token(paths.token_file)
        asgi = http_app(server, settings, token)
        where = paths.token_file if source != "env" else f"${TOKEN_ENV}"
        log.info("MaaPetit MCP %s on http://%s:%d%s (bearer token from %s)", __version__, settings.host, settings.port,
                 MCP_PATH, where)
        uvicorn.run(asgi, host=settings.host, port=settings.port, log_level="info")
        return 0
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
