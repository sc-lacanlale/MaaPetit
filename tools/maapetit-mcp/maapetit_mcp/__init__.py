"""MCP server that lets a remote assistant observe and drive Petit Planet through MaaPetit.

Only screen capture and normal mouse/keyboard input reach the game, the same
way MaaFramework already works. Game files are read, never written.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

__version__ = "0.1.0"

PACKAGE_DIR = Path(__file__).resolve().parent
# <MaaPetit root>/tools/maapetit-mcp/maapetit_mcp
DEFAULT_ROOT = PACKAGE_DIR.parents[2]
AGENT_DIR = DEFAULT_ROOT / "agent"


def use_app_maafw(root: Path, environ=None) -> bool:
    """Point the ``maa`` binding at ``<root>/maafw`` when the installed package has no DLLs.

    Release packages strip ``maa/bin`` from the wheel and ship MaaFramework's DLLs in
    ``<root>/maafw``; ``agent/main.py`` sets MAAFW_BINARY_PATH the same way. Must run
    before anything imports ``maa``, because importing it loads the library.
    """
    env = os.environ if environ is None else environ
    folder = root / "maafw"
    if env.get("MAAFW_BINARY_PATH") or not folder.is_dir():
        return False
    spec = importlib.util.find_spec("maa")
    if spec is not None and spec.origin and (Path(spec.origin).parent / "bin").is_dir():
        return False
    env["MAAFW_BINARY_PATH"] = str(folder)
    return True


use_app_maafw(DEFAULT_ROOT)

# The vision helpers (quest ring, tracker text, neighbor names, dialogue) live
# in the MaaPetit agent package next to this tool; make them importable as the
# agent itself imports them.
if AGENT_DIR.is_dir() and str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))
