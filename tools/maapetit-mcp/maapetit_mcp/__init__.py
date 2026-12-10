"""MCP server that lets a remote assistant observe and drive Petit Planet through MaaPetit.

Only screen capture and normal mouse/keyboard input reach the game, the same
way MaaFramework already works. Game files are read, never written.
"""
from __future__ import annotations

from pathlib import Path
import sys

__version__ = "0.1.0"

PACKAGE_DIR = Path(__file__).resolve().parent
# <MaaPetit root>/tools/maapetit-mcp/maapetit_mcp
DEFAULT_ROOT = PACKAGE_DIR.parents[2]
AGENT_DIR = DEFAULT_ROOT / "agent"

# The vision helpers (quest ring, tracker text, neighbor names, dialogue) live
# in the MaaPetit agent package next to this tool; make them importable as the
# agent itself imports them.
if AGENT_DIR.is_dir() and str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))
