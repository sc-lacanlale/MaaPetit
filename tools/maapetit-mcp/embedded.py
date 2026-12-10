"""Run pip, an import check, or the MCP server on MaaPetit's embedded Python.

MaaPetit ships the embeddable CPython build (python\\python.exe). It has no venv
or pip, and its python3XY._pth file makes it ignore PYTHONPATH. This launcher
adds the tool's own folders to sys.path at run time instead, so MaaPetit's
Python and packages are never modified:

    .pip      pip itself (bootstrapped with get-pip.py --target .pip)
    .deps     the server's packages (pip install --target .deps)
    .pycache  bytecode caches, including those for MaaPetit's packages

MaaPetit's own site-packages (maa, numpy, opencv, scipy) stay importable through
the interpreter's ._pth file and are used as they are. scripts/start-mcp.ps1
also passes -X pycache_prefix=... so nothing is cached before this file runs.

    python embedded.py pip install --target .deps -r requirements-server.txt
    python embedded.py check
    python embedded.py serve --root D:\\Apps\\MaaPetit [server options]
"""
from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import sys

TOOL_DIR = Path(__file__).resolve().parent
PIP_DIR = TOOL_DIR / ".pip"
DEPS_DIR = TOOL_DIR / ".deps"
PYCACHE_DIR = TOOL_DIR / ".pycache"

if sys.pycache_prefix is None:
    sys.pycache_prefix = str(PYCACHE_DIR)

# Exit codes for "check", read by scripts/start-mcp.ps1.
OK = 0
RUNTIME_MISSING = 3
SERVER_MISSING = 4

RUNTIME_MODULES = ("numpy", "cv2", "scipy", "strenum")
SERVER_DISTRIBUTIONS = ("mcp", "uvicorn")
USAGE = "usage: python embedded.py pip <args> | check | serve <server args>"


def prepend(*folders: Path) -> None:
    for folder in reversed(folders):
        text = str(folder)
        if text in sys.path:
            sys.path.remove(text)
        sys.path.insert(0, text)


def run_module(name: str, args: list[str]) -> int:
    sys.argv = [name, *args]
    try:
        runpy.run_module(name, run_name="__main__", alter_sys=True)
    except SystemExit as exit_:
        if exit_.code is None or isinstance(exit_.code, int):
            return exit_.code or 0
        print(exit_.code, file=sys.stderr)
        return 1
    return 0


def run_pip(args: list[str]) -> int:
    prepend(PIP_DIR)
    return run_module("pip", args)


def check() -> int:
    """Report what the server would import; the exit code says what is missing."""
    prepend(DEPS_DIR, TOOL_DIR)
    report: dict = {"python": sys.version.split()[0], "executable": sys.executable, "missing": []}
    code = OK
    try:
        importlib.import_module("maapetit_mcp")
        library = importlib.import_module("maa.library")
        report["maa"] = library.Library.version()
        report["maa_from"] = str(Path(sys.modules["maa"].__file__).parent)
        report["maafw_binary_path"] = os.environ.get("MAAFW_BINARY_PATH", "")
    except (ImportError, OSError, RuntimeError) as error:
        report["missing"].append(f"maa: {error}")
        code = RUNTIME_MISSING
    for name in RUNTIME_MODULES:
        try:
            module = importlib.import_module(name)
            report[name] = getattr(module, "__version__", "ok")
        except ImportError as error:
            report["missing"].append(f"{name}: {error}")
            code = RUNTIME_MISSING
    for name in SERVER_DISTRIBUTIONS:
        try:
            importlib.import_module(name)
            report[name] = importlib.metadata.version(name)
        except (ImportError, importlib.metadata.PackageNotFoundError) as error:
            report["missing"].append(f"{name}: {error}")
            if code == OK:
                code = SERVER_MISSING
    print(json.dumps(report, indent=2))
    return code


def serve(args: list[str]) -> int:
    prepend(DEPS_DIR, TOOL_DIR)
    return run_module("maapetit_mcp", args)


def main(argv: list[str]) -> int:
    if not argv:
        print(USAGE, file=sys.stderr)
        return 2
    command, rest = argv[0], argv[1:]
    if command == "pip":
        return run_pip(rest)
    if command == "check":
        return check()
    if command == "serve":
        return serve(rest)
    print(USAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
